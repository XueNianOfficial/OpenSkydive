"""Offline reconstruction of task scores and evidence provenance, before comparison."""

import argparse
import json
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np

from ..fastdecode.live import (
    LIVE_ARMS,
    LIVE_MODES,
    LIVE_PAIRS,
    PREFIX_ARMS,
    PREFIX_PAIRS,
    arm_stats,
    compare,
    live_arms,
    release_tail,
    verify_live,
)
from ..relay import APPS, HEIGHT, STRIDE, WIDTH
from ..relay.evaluate import percentiles, score, summarize
from ..relay.model import RESULTS
from ..relay.streams import instruction
from .bridge import ARMS
from .cases import design, spec
from .evidence import load, require, run_path, write
from .protocol import PROTOCOLS, route_stats, validate_route, verify_language_spans
from .record import verify_rgb


def stale_reads(row):
    predictions = {obs["seq"]: obs for obs in row["readings"]}
    count = 0
    for read in row["reads"]:
        obs = predictions[read["seq"]]
        if not (
            read["min_seq"] < obs["source"] == read["source"] <= read["seq"]
            and read["after"] <= read["boundary"] <= obs["source_start"]
            and read["generation"] == obs["generation"]
        ):
            count += 1
    return count


def verify_observations(row, *, cpu=False):
    frames = {f["seq"]: f for f in row["captures"]}
    readings = {r["seq"]: r for r in row["readings"]}
    require(len(frames) == len(row["captures"]), "duplicate capture")
    require(len(readings) == len(row["readings"]), "duplicate observation")
    prior = float("-inf")
    for i, f in enumerate(frames.values(), 1):
        require(
            f["seq"] == i and prior <= f["start"] <= f["end"], "capture sequence/time"
        )
        prior = f["end"]
    prior = 0
    counts = Counter()
    for seq, obs in readings.items():
        key, reason = obs["source"], obs["reason"]
        require(
            reason in ("cache", "normal", "target_roi", "watchdog"),
            "unknown visual trigger",
        )
        require(
            prior < seq and key in readings and seq in frames and key <= seq,
            "encoding source",
        )
        require(frames[key]["start"] == obs["source_start"], "source start mismatch")
        require(frames[seq]["end"] <= obs["start"] <= obs["end"], "encoding chronology")
        require(readings[key]["generation"] == obs["generation"], "source generation")
        if reason == "cache":
            require(
                key < seq and readings[key]["reason"] != "cache", "invalid cache source"
            )
        else:
            require(
                key == seq and len(obs["scores"]) == len(obs["cells"]) == 29,
                "reader evidence",
            )
            require(
                all(0 <= p <= 1 for p in obs["scores"])
                and all(
                    type(cell) is int and 0 <= cell < WIDTH * HEIGHT // STRIDE**2
                    for cell in obs["cells"]
                ),
                "invalid Reader prediction",
            )
        counts[reason] += 1
        prior = seq
    for key in ("target_roi", "watchdog"):
        require(row["producer"][key] == counts[key], "priority accounting")
        require(row["mode"] == "priority" or counts[key] == 0, "priority in control")
    events = row["timings"]["cpu_reader" if cpu else "reader"]
    require(
        len(events) == len(readings) - counts["cache"],
        "CPU reader count" if cpu else "CUDA reader count",
    )
    encoded = [o for o in readings.values() if o["reason"] != "cache"]
    for obs, event in zip(encoded, events, strict=True):
        if cpu:
            require(
                obs["start"] <= event["start"] <= event["end"] <= obs["end"],
                "CPU reader outside observation",
            )
            continue
        require(
            obs["start"] - 0.001
            <= event["start"]
            <= event["submitted"]
            <= obs["end"] + 0.001
            and event["cuda_ms"] >= 0,
            "reader submission outside observation",
        )
    for rejected in row["rejects"]:
        obs = readings[rejected["seq"]]
        require(
            obs["reason"] == "cache"
            and obs["source"] == rejected["source"] <= rejected["min_seq"] < obs["seq"]
            and rejected["generation"] == obs["generation"]
            and obs["end"] <= rejected["end"],
            "unexplained source rejection",
        )
    for read in row["reads"]:
        seq = read["seq"]
        require(seq in readings, "consumed missing frame")
        obs = readings[seq]
        require(
            obs["end"] <= read["end"] and read["start"] <= read["end"],
            "future evidence",
        )
    require(not stale_reads(row), "stale encoder sequence, time or generation")
    return readings


def verify_time(row):
    """Rebuild latency fields from the high precision journal and rounded Relay times."""
    reqs, actions = row["requests"], row["actions"]
    require(
        reqs[0]["submitted_at"] == 0 and row["e2e_ms"] == reqs[-1]["end"],
        "task duration",
    )
    require(
        row["first_action_ms"] == (actions[0]["issue"] if actions else None),
        "first action time",
    )
    for req in reqs:
        require(
            abs(req["start"] - req["submitted_at"]) <= 0.000501
            and req["start"] <= req["end"] <= row["e2e_ms"],
            "request chronology",
        )
    last = reqs[-1]
    revised = len(reqs) > 1
    next_issue = next(
        (
            b["at"]
            for b in row["boundaries"]
            if b["version"] == last["version"] and b["phase"] == "issue"
        ),
        None,
    )
    for field, t in (
        ("revision_to_end_ms", last["end"] if revised else None),
        ("revision_to_new_action_ms", next_issue if revised else None),
        ("invalidation_ms", reqs[0]["invalidated_at"]),
    ):
        require(
            row[field] is None
            if t is None
            else row[field] is not None
            and abs(row[field] + last["submitted_at"] - t) <= 0.001001,
            f"latency mismatch: {field}",
        )
    require(len(row["vision_spans"]) == row["vision_frames"], "visual span count")
    encoded = [o for o in row["readings"] if o["reason"] != "cache"]
    require(len(encoded) - row["vision_frames"] in (0, 1), "undrained reader")
    for span, obs in zip(
        row["vision_spans"], encoded[: row["vision_frames"]], strict=True
    ):
        require(
            abs(span[0] - obs["start"]) <= 0.000501
            and abs(span[1] - obs["end"]) <= 0.000501,
            "visual span time",
        )


def verify_input(action, before, request):
    """Check that dispatch used the predicted button or the original note literal."""
    goal, kind, value = action["goal"], action["kind"], action["input"]
    if kind == "save":
        require(
            value == instruction(request["text"])[1] and bool(value), "unbound note"
        )
        return
    idx = APPS.index(goal)
    if before["scores"][idx] < 0.5:
        idx = len(APPS)
    y, x = divmod(before["cells"][idx], WIDTH // STRIDE)
    require(
        before["scores"][idx] >= 0.5
        and kind == ("page" if idx == len(APPS) else "open")
        and value == [STRIDE * x + STRIDE // 2, STRIDE * y + STRIDE // 2],
        "dispatch inconsistent with predicted launcher",
    )


def verify_demands(row):
    """Bind issue to the current consumed goal, even across flips and retries."""
    events = row["demands"]
    previous = 0
    version = 0
    for at, owner, goal in events:
        require(
            previous <= at and version <= owner <= len(row["requests"]) and owner > 0,
            "demand order",
        )
        request = row["requests"][owner - 1]
        require(
            request["submitted_at"] <= at <= request["end"] + 0.001, "demand chronology"
        )
        require(goal is None or goal in set(APPS), "unknown demand")
        if owner != version:
            require(owner == version + 1 and goal is None, "missing request boundary")
        previous, version = at, owner
    require(version == len(row["requests"]), "missing demand version")
    position = 0
    for index, action in enumerate(row["actions"]):
        issued = row["boundaries"][2 * index]["at"]
        while position < len(events) and events[position][0] <= issued:
            position += 1
        require(
            position > 0
            and tuple(events[position - 1][1:]) == (action["version"], action["goal"]),
            "dispatch without current demand",
        )


def verify_trial(row):
    """Fail closed on missing, stale, mixed or inconsistent evidence."""
    case = spec(row["case"])[0]
    readings = verify_observations(row)
    requests = row["requests"]
    require(requests[0]["text"] == case.prompt, "case mismatch")
    require(
        [r["version"] for r in requests] == list(range(1, len(requests) + 1)),
        "versions",
    )
    require(
        row["revision"] == case.revision
        and row["faults"] == list(map(list, case.fault)),
        "task configuration",
    )
    verify_time(row)
    verify_language_spans(row)
    require(
        len(requests) in (1, 2)
        and (len(requests) == 1 or requests[-1]["text"] == case.revision),
        "revision",
    )
    require(len(row["boundaries"]) == 2 * len(row["actions"]), "missing boundaries")
    require(len(row["received"]) == len(row["actions"]), "received event count")
    verify_demands(row)
    require(
        len(row["effects"]) == sum(len(a["checks"]) for a in row["actions"]),
        "effect count",
    )
    for trace in row["decoding"]:
        require(1 <= trace["version"] <= len(requests), "unknown decoder request")
        req = requests[trace["version"] - 1]
        require(
            req["submitted_at"] <= trace["start"] <= trace["end"] <= req["end"] + 0.001,
            "decode chronology",
        )
        if not req["error"]:
            require(
                trace.get("raw") == req["raw"] and trace["tokens"] == req["tokens"],
                "decode mismatch",
            )
    effect_stream = iter(row["effects"])
    receipt_stream = iter(row["receipts"])
    obsolete = 0
    prev = float("-inf")
    latest_dispatch = float("-inf")
    last_generation = 0
    scheduled = row["mode"] not in ("serial", "parallel")
    for i, act in enumerate(row["actions"]):
        require(
            1 <= act["version"] <= len(requests) and act["goal"] in set(APPS),
            "invalid action",
        )
        request = requests[act["version"] - 1]
        issue, sent = row["boundaries"][2 * i : 2 * i + 2]
        for phase, event in (("issue", issue), ("sent", sent)):
            require(
                event["version"] == act["version"] and event["phase"] == phase,
                "boundary version",
            )
            require(abs(event["at"] - act[phase]) < 0.001, "boundary timestamp")
        require(
            request["submitted_at"] <= issue["at"] <= sent["at"]
            and prev <= act["issue"],
            "dispatch order",
        )
        require(
            issue["generation"] >= last_generation + int(scheduled)
            and sent["generation"] >= issue["generation"] + int(scheduled),
            "missing generation boundary",
        )
        last_generation = sent["generation"]
        obsolete += int(
            any(
                req["version"] > act["version"] and issue["at"] >= req["submitted_at"]
                for req in requests
            )
        )
        if request["invalidated_at"] is not None:
            require(
                issue["at"] < request["invalidated_at"], "dispatch after invalidation"
            )
        seq = act["seq"]
        before = readings[seq]
        require(before["source_start"] >= latest_dispatch, "stale action input")
        verify_input(act, readings[before["source"]], request)
        # The desktop logs the clicked button before applying any injected
        # refusal, redirection or truncation. A missed click is still an event.
        event = row["received"][i]
        button = {"page": ">", "open": act["goal"], "save": "save"}[act["kind"]]
        require(
            event["event"] == button
            or (
                act["kind"] != "save"
                and event["event"] == "miss"
                and event["outcome"] in ("refused", "busy_drop")
            ),
            "received event does not match dispatch",
        )
        require(
            any(
                read["seq"] == seq
                and read["min_seq"] == 0
                and latest_dispatch <= read["after"]
                and read["end"] <= issue["at"]
                for read in row["reads"]
            ),
            "missing input read",
        )
        require(before["end"] <= issue["at"], "future action input")
        latest_dispatch = sent["at"]
        prev = act["sent"]
        if "draft_seq" in act:
            seq = act["draft_seq"]
            draft = readings[seq]
            require(
                act["kind"] == "save"
                and issue["at"] <= draft["source_start"] <= draft["end"] <= sent["at"]
                and draft["end"] <= act["draft_at"] + 0.001 <= sent["at"] + 0.0015
                and any(
                    read["seq"] == seq
                    and issue["at"] <= read["after"]
                    and read["end"] <= act["draft_at"] + 0.001
                    for read in row["reads"]
                ),
                "draft chronology",
            )
        for check in act["checks"]:
            effect = next(effect_stream)
            require(check["raw"] == effect["raw"], "effect probabilities")
            verdict = effect["verdict"]
            require(
                len(effect["raw"]) == len(RESULTS)
                and all(0 <= p <= 1 for p in effect["raw"])
                and abs(sum(effect["raw"]) - 1) < 1e-5
                and verdict == RESULTS[np.argmax(effect["raw"])],
                "effect class",
            )
            require(
                readings[check["seq"]]["end"]
                <= effect["start"]
                <= effect["end"]
                <= check["at"] + 0.001,
                "effect chronology",
            )
            require(
                ("mismatch" in check)
                == (act["kind"] == "save" and verdict == "accept"),
                "content verification missing or extraneous",
            )
            if "mismatch" in check:
                receipt = next(receipt_stream, None)
                require(
                    receipt is not None
                    and 0 <= receipt["mismatch"] == check["mismatch"] <= 1
                    and effect["end"]
                    <= receipt["start"]
                    <= receipt["end"]
                    <= check["at"] + 0.001,
                    "receipt mismatch",
                )
                if check["mismatch"] >= 0.5:
                    verdict = "retry"
            require(verdict == check["verdict"], "unexplained verdict")
            after = readings[check["seq"]]
            require(
                seq < after["source"] and sent["at"] <= after["source_start"],
                "stale action check",
            )
            require(sent["generation"] <= after["generation"], "pre-action generation")
            require(
                prev <= check["at"] and after["end"] <= check["at"] + 0.001,
                "check chronology",
            )
            matches = [
                read
                for read in row["reads"]
                if read["seq"] == check["seq"]
                and read["min_seq"] == seq
                and read["after"] == sent["at"]
            ]
            require(len(matches) == 1, "unbound action check")
            read = matches[0]
            # The producer can run ahead, but the consumer must wait for the
            # previous verdict (rounded to 0.001 ms) and finish before judging.
            require(
                max(sent["at"], prev - 0.000501) <= read["start"]
                and read["end"] <= effect["start"],
                "check read chronology",
            )
            if act["kind"] == "save" and check["verdict"] == "accept":
                require(
                    "draft_seq" in act and 0 <= check["mismatch"] < 0.5,
                    "missing content validation",
                )
            prev, seq = check["at"], check["seq"]
    require(next(receipt_stream, None) is None, "unbound receipt")
    require(row["obsolete_inputs"] == obsolete, "obsolete count mismatch")
    mock = SimpleNamespace(
        log=row["received"],
        opens=row["opened"],
        notes=row["notes"],
        saves=list(map(tuple, row["saved"])),
        scene=SimpleNamespace(window=row["last_window"]),
    )
    completed = row["settled_at_end"] and requests[-1]["status"] in (
        "complete",
        "stopped",
    )
    expected = score(mock, case, obsolete, completed, len(requests) == 2)
    require(expected == (row["success"], row["strict"]), "task score mismatch")
    if row["mode"] in PROTOCOLS:
        validate_route(row)
    elif row["mode"] in LIVE_MODES:
        verify_live(row)


def verify_design(doc):
    order = doc["order"]
    rounds = max(item["round"] for item in order)
    expected = json.loads(json.dumps(design(doc["suite"], rounds)))
    require(order == expected, "unbalanced, reordered or mixed suite")
    return order


def read_suite(folder, images=True):
    order = verify_design(load(folder / "manifest.json"))
    paths = {item["run"] + ".json" for item in order}
    require(
        paths == {p.name for p in folder.glob("r*-c*.json")}, "partial or mixed run"
    )
    rows, keys = [], set()
    for item in order:
        row = load(folder / (item["run"] + ".json"))
        require(all(row[k] == v for k, v in item.items()), "trial identity mismatch")
        verify_trial(row)
        keys.add(row["final_rgb"])
        keys.update(f["rgb"] for f in row["captures"])
        rows.append(row)
    if images:
        for key in sorted(keys):
            require(re.fullmatch("[a-f0-9]{64}", key), "invalid image identifier")
            verify_rgb(folder / "images" / (key + ".png"), key)
    return rows


def latency(items):
    values = [x for x in items if x is not None]
    return {
        "n": len(values),
        "p50_p95": percentiles(values),
        "under_30_ms": sum(t < 30 for t in values),
    }


def details(rows):
    base = summarize(rows)
    closed = [r for r in rows if r["revision"] in ("停", "取消")]
    calls = [(r, o) for r in rows for o in r["readings"] if o["reason"] != "cache"]
    triggers = Counter(o["reason"] for r in rows for o in r["readings"])
    checks = [c for r in rows for a in r["actions"] for c in a["checks"]]
    return {
        **base,
        "stop_ms": latency(r["revision_to_end_ms"] for r in closed),
        "revision_action_all_ms": latency(r["revision_to_new_action_ms"] for r in rows),
        "reader_calls": len(calls),
        "calls_before_finish": sum(r["vision_frames"] for r in rows),
        "observations_consumed": sum(len(r["reads"]) for r in rows),
        "blocked_source_reuse": sum(len(r["rejects"]) for r in rows),
        "stale_accepted": sum(stale_reads(r) for r in rows),
        "captures": sum(len(r["captures"]) for r in rows),
        "checks": len(checks),
        "waits": sum(c["verdict"] == "wait" for c in checks),
        "triggers": dict(triggers),
        "paced_waits": sum(r["producer"]["paced_waits"] for r in rows),
        "priority_feed_wakes": sum(r["producer"]["priority_feed_wakes"] for r in rows),
        "capture": latency(f["end"] - f["start"] for r in rows for f in r["captures"]),
        "vision_host": latency(o["end"] - o["start"] for _, o in calls),
        "capture_to_prediction": latency(
            o["end"] - o["source_start"] for _, o in calls
        ),
        "reader_cuda": latency(
            t["cuda_ms"] for r in rows for t in r["timings"]["reader"]
        ),
        "language_host": latency(
            q["end"] - q["start"] for r in rows for q in r["decoding"]
        ),
        "lm_forward_cuda": latency(
            t["cuda_ms"] for r in rows for t in r["timings"]["qwen"]
        ),
        "action_dispatch": latency(
            a["sent"] - a["issue"] for r in rows for a in r["actions"]
        ),
        "effect": latency(e["end"] - e["start"] for r in rows for e in r["effects"]),
        "receipt": latency(e["end"] - e["start"] for r in rows for e in r["receipts"]),
        "failures": [r["run"] for r in rows if not r["success"]],
        "recovered": [r["run"] for r in rows if r["success"] and not r["strict"]],
    }


def paired(rows, left, right, field, *, both_succeeded=False):
    """Resample whole tasks, keeping all repeat measurements together."""
    pairs = {(r["case"], r["round"], r["mode"]): r for r in rows}
    samples = {}
    for (case, repeat, arm), a in pairs.items():
        if arm != left:
            continue
        b = pairs[case, repeat, right]
        if both_succeeded and not (a["success"] and b["success"]):
            continue
        if a[field] is not None and b[field] is not None:
            samples.setdefault(case, []).append(a[field] - b[field])
    groups = list(samples.values())
    if not groups:
        return {"n": 0}
    values = np.concatenate(groups)
    ids = np.random.default_rng(8405).integers(len(groups), size=(2000, len(groups)))
    if len({len(g) for g in groups}) == 1:
        medians = np.median(np.array(groups)[ids], axis=(1, 2))
    else:
        medians = [np.median(np.concatenate([groups[i] for i in row])) for row in ids]
    return {
        "n": len(values),
        "tasks": len(groups),
        "lower": int((values < 0).sum()),
        "median": round(float(np.median(values)), 3),
        "task_bootstrap_95": np.percentile(medians, [2.5, 97.5]).round(3).tolist(),
    }


def report(rows):
    arms = PROTOCOLS if rows[0]["mode"] in PROTOCOLS else ARMS
    if rows[0]["mode"] in LIVE_MODES:
        arms = live_arms(rows)
    modes = {m: [r for r in rows if r["mode"] == m] for m in arms}
    contrasts = (
        ("priority", "paced"),
        ("paced", "parallel"),
        ("parallel", "serial"),
        ("paced", "serial"),
    )
    if arms == PROTOCOLS:
        contrasts = (
            ("buffered", "prefix"),
            ("symbolic", "buffered"),
            ("complete", "symbolic"),
            ("complete", "prefix"),
        )
    elif arms == LIVE_ARMS:
        contrasts = LIVE_PAIRS
    elif arms == PREFIX_ARMS:
        contrasts = PREFIX_PAIRS
    result = {
        "n": len(rows),
        "scope": "live Qwen3.5-4B + CUDA Reader; isolated virtual Relay desktop only",
        "arms": {k: details(v) for k, v in modes.items()},
        "rounds": {
            str(i): {
                k: summarize([r for r in v if r["round"] == i])
                for k, v in modes.items()
            }
            for i in sorted({r["round"] for r in rows})
        },
        "paired_all": {
            a + "_minus_" + b: {
                field: paired(rows, a, b, field)
                for field in (
                    "e2e_ms",
                    "first_action_ms",
                    "revision_to_new_action_ms",
                    "vision_frames",
                )
            }
            for a, b in contrasts
        },
    }
    if arms in (LIVE_ARMS, PREFIX_ARMS):
        result["decode"] = {arm: arm_stats(group) for arm, group in modes.items()}
        result["matching"] = compare(rows)
        interrupted = [
            detail
            for r in rows
            for t in r["decoding"]
            if (detail := release_tail(r, t)) is not None
        ]
        if interrupted:
            result["partial_releases_after_eos"] = interrupted
    if arms == PROTOCOLS:
        result["protocol"] = {arm: route_stats(group) for arm, group in modes.items()}
    if arms in (PROTOCOLS, LIVE_ARMS, PREFIX_ARMS):
        result["paired_completed"] = {
            a + "_minus_" + b: {
                field: paired(rows, a, b, field, both_succeeded=True)
                for field in ("e2e_ms", "first_action_ms", "revision_to_new_action_ms")
            }
            for a, b in contrasts
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    args = p.parse_args()
    directory = run_path(args.id)
    result = report(read_suite(directory))
    path = directory / "summary.json"
    if path.exists():
        require(result == load(path), "summary changed; preserve the old report")
    else:
        write(path, result)
    print(result["n"], "verified trials", path)
    for mode, arm in result["arms"].items():
        print(
            mode,
            arm["passed"],
            arm["strict_passed"],
            arm["all_wall_ms"],
            arm["triggers"],
        )
