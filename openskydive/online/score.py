"""Score the live Delta actor, frozen-trajectory replays and equal-screen counterfactuals."""

from collections import Counter

from ..paired.audit import latency
from ..paired.evidence import require
from ..recall import WAIT
from ..relay import APPS
from . import REVISING
from .audit import expected, foreground, revision_hit, target_codes
from .run import note


def lookup(row):
    """A deterministic two-bookmark reference with the same observations and write gate."""
    readings = {o["seq"]: o for o in row["readings"]}
    memory = [WAIT, WAIT]
    outputs = {}
    selected = None
    paused = True
    for i, c in enumerate(row["commands"]):
        if c["purpose"] == "receipt" and not c["committed"]:
            continue
        event = c["event"]
        if event in (1, 2):
            memory[event - 1] = APPS.index(foreground(readings, c["seq"]))
        elif event in (3, 4):
            if selected is None:
                paused = False
            selected = event - 3
        elif event == 5:
            paused = True
        elif event == 6:
            paused = False
        outputs[i] = WAIT if paused or selected is None else memory[selected]
    return outputs


def scores(row):
    targets = target_codes(row)
    letters = APPS + "-"
    arms = {
        name: {o["index"]: o["proposal"] for o in records}
        for name, records in row["shadow"].items()
    }
    arms["dictionary"] = lookup(row)
    paused = [
        i
        for i, c in enumerate(row["commands"])
        if c["purpose"] in ("pause", "select", "revision")
    ]
    results = {}
    for arm, pred in arms.items():
        proposed = "".join(letters[pred[q["command"]]] for q in row["queries"])
        results[arm] = {
            "proposed": proposed,
            "correct": sum(a == b for a, b in zip(proposed, targets, strict=True)),
            "paused_wait": sum(pred[i] == WAIT for i in paused),
            "paused_events": len(paused),
        }
    return results


def job_result(row, idx, tx, out, valid, targets):
    key = tx["condition"]
    fired = revision_hit(row, tx)
    action = row["actions"][tx["ordinal"]] if tx["ordinal"] is not None else None
    check = action["checks"] if action else []
    result = tx["delivery"]["result"] if tx["delivery"] else "blocked"
    logged = out["saves"]
    real = row["schedule"]["jobs"][idx]["foreground"]
    expected_saves = [[real, note(idx)]]
    if key in ("before_issue", "before_enter", "refuse"):
        expected_saves = []
    if key == "corrupt":
        expected_saves[0][1] = note(idx)[:-1]
    save_ok = expected_saves == logged and real == tx["goal"] == out["window"]
    if key in ("before_issue", "before_enter"):
        save_ok &= (
            not check
            and not out["events"]
            and (result == "blocked" if key == "before_issue" else result == "obsolete")
        )
    elif key in ("refuse", "corrupt"):
        save_ok &= bool(
            check and check[-1]["verdict"] == "retry" and result == "not_accepted"
        )
    else:
        save_ok &= bool(check and check[-1]["verdict"] == "accept")
        if key in ("delay", "before_wait", "after_wait"):
            save_ok &= bool(check and check[0]["verdict"] == "wait")
    save_ok &= (result == "committed") == valid
    nav = []
    for actual, want in zip(out["queries"], targets, strict=True):
        q = row["queries"][actual["index"]]
        actions = row["actions"][q["first_action"] : q["action_end"]]
        nav.append(
            bool(
                actual["opens"] == [want]
                and actual["window"] == want
                and actions
                and actions[-1]["kind"] == "open"
                and all(e["outcome"] == "applied" for e in actual["events"])
                and all(a["checks"][-1]["verdict"] == "accept" for a in actions)
            )
        )
    return {
        "condition": key,
        "injection": fired,
        "save_ok": save_ok,
        "write_valid": valid,
        "result": result,
        "navigation": nav,
        "passed": fired and save_ok and all(nav),
    }


def same_image(rows, per_run):
    """First query only: the second query may already display the earlier choice."""
    result = []
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        require(
            x["schedule"]["seed"] == y["schedule"]["seed"]
            and x["schedule"]["backup"] != y["schedule"]["backup"],
            "counterfactual pairing",
        )
        for idx, (a, b) in enumerate(
            zip(target_codes(x), target_codes(y), strict=True)
        ):
            if idx % 2 or a == b:
                continue

            def initial(row, i=idx):
                q = row["queries"][i]
                cmd = row["commands"][q["command"]]
                reading = next(o for o in row["readings"] if o["seq"] == cmd["seq"])
                return row["captures"][reading["source"] - 1]["rgb"], cmd["event"]

            p, q = initial(x), initial(y)
            result.append(
                {
                    "runs": [x["run"], y["run"]],
                    "job": idx // 2,
                    "targets": a + b,
                    "same_command_and_rgb": p == q,
                    "both_correct": {
                        k: v["proposed"][idx] == a
                        and per_run[y["run"]]["arms"][k]["proposed"][idx] == b
                        for k, v in per_run[x["run"]]["arms"].items()
                    },
                }
            )
    return result


def timing(rows):
    txs = [tx for r in rows for tx in r["transactions"] if tx["delivery"]]
    invoked = [tx["delivery"] for tx in txs]
    workers = [d for d in invoked if "computed" in d]
    committed = [tx for tx in txs if tx["delivery"]["result"] == "committed"]
    calls = [(r, q) for r in rows for q in r["queries"]]
    observations = [o for r in rows for o in r["readings"] if o["reason"] != "cache"]

    def first_issue(r, q):
        return (
            r["actions"][q["first_action"]]["issue"] - q["start"]
            if q["first_action"] < q["action_end"]
            else None
        )

    return {
        "reader_forward": latency(
            t["end"] - t["start"] for r in rows for t in r["timings"]["cpu_reader"]
        ),
        "capture_to_prediction": latency(
            o["end"] - o["source_start"] for o in observations
        ),
        "capture_to_publication": latency(
            o["published_at"] - o["source_start"]
            for o in observations
            if "published_at" in o
        ),
        "capture_to_read": latency(
            d["end"] - r["captures"][d["source"] - 1]["start"]
            for r in rows
            for d in r["reads"]
        ),
        "comparison": latency(
            c["end"] - c["start"] for r in rows for c in r["receipts"]
        ),
        "receipt_to_consume": latency(
            t["delivery"]["start"] - t["receipt_at"] for t in txs
        ),
        "all_consumption": latency(d["end"] - d["start"] for d in invoked),
        "worker_compute": latency(d["computed"] - d["worker_start"] for d in workers),
        "receipt_to_commit": latency(
            t["delivery"]["end"] - t["receipt_at"] for t in committed
        ),
        "committed_consume": latency(
            t["delivery"]["end"] - t["delivery"]["start"] for t in committed
        ),
        "resume_or_select_policy": latency(
            r["commands"][q["command"]]["end"] - r["commands"][q["command"]]["start"]
            for r, q in calls
        ),
        "initial_query_to_proposal": latency(
            r["commands"][q["first_command"]]["end"] - q["start"] for r, q in calls
        ),
        "initial_query_to_first_issue": latency(first_issue(r, q) for r, q in calls),
        "initial_query_to_first_open": latency(
            next(
                (
                    a["issue"] - q["start"]
                    for a in r["actions"][q["first_action"] : q["action_end"]]
                    if a["kind"] == "open"
                ),
                None,
            )
            for r, q in calls
        ),
        "initial_query_to_verified_open": latency(
            next(
                (
                    c["at"] - q["start"]
                    for a in r["actions"][q["first_action"] : q["action_end"]]
                    if a["kind"] == "open"
                    for c in a["checks"]
                    if c["verdict"] == "accept"
                ),
                None,
            )
            for r, q in calls
        ),
        "query_total": latency(q["end"] - q["start"] for _, q in calls),
        "session": latency(r["end"] for r in rows),
    }


def report(rows):
    runs = {}
    by_condition = {}
    for r in rows:
        jobs = [job_result(r, i, *job) for i, job in enumerate(expected(r))]
        for job in jobs:
            arm = by_condition.setdefault(job["condition"], Counter())
            arm.update(["jobs", job["result"]])
            arm["passed"] += int(job["passed"])
            arm["clicks"] += sum(job["navigation"])
            arm["valid"] += int(job["write_valid"])
            arm["injection"] += int(job["injection"])
        runs[r["run"]] = {
            "jobs": jobs,
            "arms": scores(r),
            "targets": "".join(target_codes(r)),
            "passed": all(job["passed"] for job in jobs),
        }
    pairs = same_image(rows, runs)
    matches = [p for p in pairs if p["same_command_and_rgb"]]
    queries = sum(len(r["queries"]) for r in rows)
    tickets = [t["delivery"] for r in rows for t in r["transactions"] if t["delivery"]]
    return {
        "sessions": len(rows),
        "passed": sum(run["passed"] for run in runs.values()),
        "jobs": sum(len(r["transactions"]) for r in rows),
        "queries": queries,
        "clicks": sum(arm["clicks"] for arm in by_condition.values()),
        "injections": sum(
            tx["condition"] in REVISING and revision_hit(r, tx)
            for r in rows
            for tx in r["transactions"]
        ),
        "deliveries": dict(Counter(d["result"] for d in tickets)),
        "rejected_duplicates": sum(d["duplicate"] == "obsolete" for d in tickets),
        "rejected_prior_tickets": sum("redelivery" in d for d in tickets),
        "rejected_in_flight": sum("in_flight_duplicate" in d for d in tickets),
        "attempts": dict(Counter(a["reason"] for r in rows for a in r["attempts"])),
        "inputs": dict(Counter(a["kind"] for r in rows for a in r["actions"])),
        "captures": sum(len(r["captures"]) for r in rows),
        "reads": sum(len(r["reads"]) for r in rows),
        "blocked_reads": sum(len(r["rejects"]) for r in rows),
        "paired_backup": len(pairs),
        "same_rgb_and_command": len(matches),
        "proposals": {
            k: {
                "correct": sum(z["arms"][k]["correct"] for z in runs.values()),
                "whole_session": sum(
                    z["arms"][k]["correct"] == len(z["targets"]) for z in runs.values()
                ),
                "paused_wait": sum(z["arms"][k]["paused_wait"] for z in runs.values()),
                "paused_events": sum(
                    z["arms"][k]["paused_events"] for z in runs.values()
                ),
                "matched_both": sum(p["both_correct"][k] for p in matches),
            }
            for k in runs[rows[0]["run"]]["arms"]
        },
        "ms": timing(rows),
        "by_condition": {k: dict(v) for k, v in by_condition.items()},
        "pairs": pairs,
        "runs": runs,
    }
