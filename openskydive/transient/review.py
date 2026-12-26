"""Audit the real passive pulse study separately from additional consumer experiments."""

import re
from collections import Counter
from itertools import pairwise
from math import isfinite

from ..duplex.device_overlap_audit import typed_equal
from ..overlap.disclosure import fields, manifest_fields
from ..overlap.run import check_inputs
from ..paired.audit import verify_observations
from ..paired.cases import ORDER_SEED
from ..paired.evidence import require
from ..paired.exposure import stamp_ns
from ..paired.hardware import Board
from ..paired.protocol import verify_language_spans, verify_legacy, verify_prompt
from ..paired.publication_audit import verify_publications
from ..paired.pulse import COMMAND, pulse_order
from ..relay import STRIDE, WIDTH
from ..relay.desk import Scene, render
from .pixels import judge

PROTOCOL = "199223f4d81d9bbdc037b47e672a54580780c2e0"
PULSE_SOURCES = "5edaf53b466a3c485436e56dcf3bbbd2c0c46da529737d618be90f135838493f"
SOURCES = {
    "paired/bridge.py": "415fc3087ffb31b810efa41068f3bc7e5f26ce2eeb71c03d66eba51de2efd133",
    "paired/pulse.py": "95de4cb6014da5168151c00c53a92416ca3ecfaee27eb8e0b537dd7d3502a204",
    "paired/publication_audit.py": "a377adb61d55e9c296ad7b3b58c98d341b2486747432ff74ea59c14ac8e2d838",
    "paired/record.py": "4df63c98e9e86d29a9fef15501960fe305802047401a074f02e1432d6cf6978e",
    "paired/run.py": "39bbf0210091e677d91fe7d3ef347782a4c0209601865f6d7b0e0856c61d43e8",
    "paired/hardware.py": "f30bb793ca6a3a0bc3fd0452907fc844eba0bce507e86d0a0107ba38a66eb155",
    "duplex/streams.py": "6a031ed5db712bb8c90f27e5a6aa154b381d09c0e6c42b994f0fea80934d17b2",
    "studio/capture.py": "de4b8bf0d656e54f05852936e79b64752841b0d225dc546f3c36d982c568401c",
    "relay/desk.py": "62051e4e8e9068a1e0413ec8abf89608c043463e2f360dc6f349ca32fb4a05c9",
    "relay/model.py": "046c3bb6396e087f15b82c002cd80aa58ea977069b80b3fde23a315fdc793927",
    "atlas/semantic.py": "e03ace17f909a4c1962521943e949d55ebcb5c3ba6712aa943aba42a3120b6e7",
}


def check_schedule(meta, rows):
    fields(meta, ("format", "manifest", "startup", "warmup_trials"))
    m = meta["manifest"]
    manifest_fields(m, PULSE_SOURCES)
    check_inputs(m)
    startup = meta["startup"]
    timers = ("vision_load_ms", "qwen_load_ms", "cold_generate_ms")
    fields(startup, (*timers, "edge", "raw"))
    require(
        all(
            type(startup[t]) in (float, int) and isfinite(startup[t]) and startup[t] > 0
            for t in timers
        )
        and startup["edge"] == "159.0.4402.78"
        and startup["raw"] == ["相机|主页"],
        "unreviewed cold generation or Edge version",
    )
    design = pulse_order("wall", publication_audit=True)
    idle = m["idle"]
    require(
        m["suite"] == "passive-pulse"
        and typed_equal(m["order_seed"], ORDER_SEED)
        and typed_equal(m["order"], design)
        and all(
            m["sources"].get("openskydive/" + key) == value
            for key, value in SOURCES.items()
        )
        and len(idle) >= 7
        and all(
            type(t) in (int, float)
            and isfinite(t)
            and type(u) is type(f) is int
            and 0 <= u <= 100
            and f > 0
            for t, u, f in idle
        )
        and idle[-7][0] <= -30
        and idle[-1][0] == 0
        and all(a[0] < b[0] for a, b in pairwise(idle))
        and all(
            type(busy) is type(free) is int and 0 <= busy <= 15 and free >= 20480
            for _, busy, free in idle[-7:]
        ),
        "unexpected collector, design or idle decision",
    )
    require(
        type(meta["warmup_trials"]) is list
        and len(meta["warmup_trials"]) == 1
        and meta["format"] == "openskydive.paired.v1"
        and m["scope"]
        == "isolated_headless_edge_live_qwen_cuda_reader_cpu_effect_receipt"
        and m["idle_fields"]
        == ["seconds_relative_to_admission", "gpu_util_pct", "free_mib"]
        and m["board_fields"]
        == ["ms", "gpu_util_pct", "used_mib", "free_mib", "temp_c", "power_w"],
        "unexpected environment or warmup",
    )
    trials = meta["warmup_trials"] + rows
    jobs = [{**design[0], "run": "warm-pulse"}, *design]
    for r, item in zip(trials, jobs, strict=True):
        fields(
            r,
            {
                *item,
                "command",
                "goal",
                "language_error",
                "background_at",
                "expected_centers",
                "windows",
                "observed_ms",
                "timings",
                "producer",
                "captures",
                "readings",
                "reads",
                "boundaries",
                "decoding",
                "bindings",
                "effects",
                "receipts",
                "demands",
                "rejects",
                "publications",
            },
        )
        require(typed_equal({k: r[k] for k in item}, item), "passive row identity")
        check_trial(r)
    return trials


def check_fields(r):
    """Constrain the successful pulse format even when rechecking a local warmup."""
    t = r["timings"]
    fields(t, ("qwen", "reader", "board", "peak_alloc_mib"))
    require(
        type(t["peak_alloc_mib"]) in (float, int)
        and isfinite(t["peak_alloc_mib"])
        and t["peak_alloc_mib"] > 0,
        "allocation",
    )
    for entry in (*t["qwen"], *t["reader"]):
        fields(entry, ("start", "submitted", "cuda_ms"))
        require(
            all(
                type(x) in (float, int) and isfinite(x) and x >= 0
                for x in entry.values()
            ),
            "invalid model timing",
        )
    for o in r["captures"]:
        fields(o, ("seq", "rgb", "start", "end"))
        require(
            type(o["rgb"]) is str
            and re.fullmatch("[0-9a-f]{64}", o["rgb"])
            and 0 <= stamp_ns(o["start"]) <= stamp_ns(o["end"]),
            "bad capture",
        )
    for o in r["readings"]:
        fields(
            o,
            {
                "seq",
                "entry",
                "entry_seq",
                "version_at_entry",
                "goal_at_entry",
                "busy_at_entry",
                "source",
                "source_start",
                "generation",
                "start",
                "end",
                "reason",
                "delta_l1",
            }
            | ({"cells", "scores"} if o["reason"] != "cache" else set()),
        )
        require(
            type(o["delta_l1"]) in (int, float)
            and 0 <= o["delta_l1"] <= 255
            and type(o["busy_at_entry"]) is bool
            and type(o["version_at_entry"]) is int
            and all(type(s) in (float, int) for s in o.get("scores", [])),
            "invalid observation",
        )
    for w in r["windows"]:
        fields(
            w,
            (
                "state",
                "ack",
                "begin",
                "until",
                "captured",
                "encoded",
                "busy",
                "matched",
                "latency_ms",
                "miss",
            ),
        )
        require(
            type(w["state"]) is int
            and type(w["busy"]) is bool
            and (w["matched"] is None or type(w["matched"]) is int)
            and all(type(n) is int for n in (*w["captured"], *w["encoded"])),
            "invalid window",
        )
    for d in r["decoding"]:
        fields(
            d,
            (
                "version",
                "prefixes",
                "published",
                "start",
                "prompt",
                "max_new_tokens",
                "raw",
                "tokens",
                "end",
                "cancelled",
            ),
        )
        require(
            all(
                0 <= stamp_ns(t) and type(s) is str
                for t, s in (*d["prefixes"], *d["published"])
            ),
            "decode record",
        )
    for entry in r["reads"]:
        fields(
            entry,
            (
                "start",
                "end",
                "after",
                "boundary",
                "min_seq",
                "seq",
                "source",
                "generation",
            ),
        )
        require(
            all(type(x) in (int, float) and isfinite(x) for x in entry.values()),
            "invalid read",
        )
    fields(
        r["producer"], ("paced_waits", "priority_feed_wakes", "target_roi", "watchdog")
    )
    require(
        all(type(x) is int and x >= 0 for x in r["producer"].values()),
        "invalid producer counts",
    )


def check_trial(r):
    check_fields(r)
    readings = verify_observations(r)
    pubs = verify_publications(r)
    require(
        pubs
        and len(r["reads"]) == len(r["decoding"]) == len(r["demands"]) == 1
        and r["goal"] == "A"
        and r["command"] == COMMAND
        and r["language_error"] == ""
        and all(
            r[k] == []
            for k in ("bindings", "effects", "boundaries", "receipts", "rejects")
        )
        and len(r["windows"]) == 8,
        "unexpected read, action, request or window count",
    )
    d = r["decoding"][0]
    verify_prompt(d, r["mode"], COMMAND)
    verify_language_spans(r)
    verify_legacy(d, True)
    initial = r["reads"][0]
    target = r["demands"][0]
    cutoff = stamp_ns(r["observed_ms"])
    require(
        d["cancelled"] is False
        and typed_equal(d["version"], 1)
        and type(d["tokens"]) is int
        and d["tokens"] > 0
        and d["published"]
        and "error" not in d
        and d["published"][0][1] == "A"
        and typed_equal(target[1:], [1, "A"])
        and 0
        <= initial["start"]
        <= initial["end"]
        <= d["start"]
        <= d["published"][0][0]
        <= target[0]
        <= r["background_at"]
        <= r["windows"][0]["begin"]
        and typed_equal(initial["min_seq"], 0)
        and initial["after"] == initial["boundary"] < 0
        and r["background_at"] - target[0] >= 109.999
        and r["windows"][0]["begin"] - r["background_at"] >= 79.999
        and all(d["start"] <= t <= r["observed_ms"] for t, _ in d["published"])
        and all(a[0] <= b[0] for a, b in pairwise(d["published"]))
        and stamp_ns(d["end"]) <= cutoff,
        "invalid initial consumer or decode timeline",
    )
    _, buttons, _ = render(Scene(r["seed"], tick=1))
    require(
        r["expected_centers"] == [list(buttons[k]) for k in ("A", "B")],
        "wrong target locations",
    )
    live = []
    last_encoded = None
    for obs in readings.values():
        seq = obs["seq"]
        pub = pubs[seq]
        # active(True) precedes submitting the worker and active(False)
        # follows its return, so only the implication below is valid.
        require(
            (obs["version_at_entry"], obs["goal_at_entry"])
            == ((1, "A") if obs["entry"] >= target[0] else (0, None))
            and (not (d["start"] < obs["entry"] < d["end"]) or obs["busy_at_entry"])
            and obs["entry"] <= r["observed_ms"],
            "inconsistent demand or observation start",
        )
        require(
            pub["generation"] == pub["fresh_generation"] == 0,
            "passive generation advanced",
        )
        if obs["reason"] == "cache":
            require(
                obs["entry_seq"] == seq and obs["source"] == last_encoded,
                "cache did not use last real encoding",
            )
        else:
            last_encoded = seq
        if pub["status"] == "published":
            # This producer and the cutoff run on one event loop. No await
            # separates the cutoff from entering the closing context.
            at = stamp_ns(pub["published_at"])
            require(at <= cutoff, "publication later than passive cutoff")
            if at <= stamp_ns(initial["end"]):
                live.append(seq)
        else:
            require(
                pub["closing"] is True
                and pub["terminal_reason"] == "closing"
                and obs["reason"] != "cache"
                and stamp_ns(pub["terminal_at"]) >= cutoff,
                "unexpected unpublished result in completed run",
            )
    require(
        live and live[-1] == initial["seq"],
        "initial consumer did not receive latest publication",
    )
    board = r["timings"]["board"]
    require(
        board
        and all(
            len(s) == 6
            and all(type(x) in (int, float) and isfinite(x) for x in s)
            and 0 <= s[1] <= 100
            and min(s[2:]) >= 0
            and s[0] <= r["observed_ms"] + 0.0005
            for s in board
        )
        and all(a[0] < b[0] for a, b in pairwise(board)),
        "board telemetry",
    )


def images_by_state(trials, pixels):
    wanted = {}
    for r in trials:
        wanted.setdefault(str(r["seed"]), set()).update(f["rgb"] for f in r["captures"])
    require(wanted.keys() == pixels.keys(), "layout inventory")
    for seed, keys in wanted.items():
        require(keys == pixels[seed].keys(), "image inventory")
        for item in pixels[seed].values():
            require(
                set(item) == {"state", "site_l1_sums"}
                and typed_equal(item["state"], judge(item["site_l1_sums"])),
                "two-site result changed",
            )


def located(reading, center):
    """Recompute the grid location from the raw first class, independently of pulse_audit."""
    cell = reading["cells"][0]
    stride_count = WIDTH // STRIDE
    x = (cell % stride_count) * STRIDE + STRIDE // 2
    y = (cell // stride_count) * STRIDE + STRIDE // 2
    return (
        reading["scores"][0] >= 0.5
        and abs(x - center[0]) <= 16
        and abs(y - center[1]) <= 16
    )


def endpoints(row, states):
    """Reconstruct ordered eligible sets without using the collector's hit labels."""
    frames = {c["seq"]: c for c in row["captures"]}
    pubs = {p["seq"]: p for p in row["publications"]}
    result = []
    for i, w in enumerate(row["windows"]):
        left, right = map(stamp_ns, (w["ack"], w["until"]))
        state = 1 - i % 2
        require(
            w["state"] == state
            and left < right <= stamp_ns(row["observed_ms"])
            and stamp_ns(w["begin"]) <= left
            and (i == 0 or row["windows"][i - 1]["until"] == w["begin"]),
            "change window order",
        )
        visible = [
            c["seq"]
            for c in frames.values()
            if left <= stamp_ns(c["end"]) < right and states[c["rgb"]]["state"] == state
        ]
        strict = [seq for seq in visible if stamp_ns(frames[seq]["start"]) >= left]
        center = row["expected_centers"][state]
        event = {"run": row["run"], "index": i, "exposure_ns": right - left}
        for label, ids in (("strict", strict), ("visible", visible)):
            encoded = [
                o
                for o in row["readings"]
                if o["reason"] != "cache" and o["source"] in ids
            ]
            complete = [o for o in encoded if stamp_ns(o["end"]) < right]
            ok = [o["seq"] for o in complete if located(o, center)]
            published = [
                s
                for s in ok
                if pubs[s]["status"] == "published"
                and not pubs[s]["closing"]
                and pubs[s]["generation"] == pubs[s]["fresh_generation"] == 0
                and stamp_ns(pubs[s]["published_at"]) + 1 < right
            ]
            event[label] = ok[0] if ok else None
            event[label + "_published"] = published[0] if published else None
            event[label + "_publish_ns"] = (
                stamp_ns(pubs[published[0]]["published_at"]) - left
                if published
                else None
            )
            event[label + "_publish_miss"] = (
                None
                if published
                else "no_capture"
                if not ids
                else "not_encoded"
                if not encoded
                else "late"
                if not complete
                else "wrong_prediction"
                if not ok
                else "not_published_in_time"
            )
        result.append(event)
    return result


def counts(rows):
    observations = [o for r in rows for o in r["readings"]]
    receipts = [p for r in rows for p in r["publications"]]
    return {
        "trials": len(rows),
        "captures": sum(len(r["captures"]) for r in rows),
        "reader": sum(o["reason"] != "cache" for o in observations),
        "cache": sum(o["reason"] == "cache" for o in observations),
        "entry_replacements": sum(o["entry_seq"] != o["seq"] for o in observations),
        "dispositions": dict(Counter(p["status"] for p in receipts)),
        "initial_reads": sum(len(r["reads"]) for r in rows),
        "pressured": sum(
            any(Board.under_pressure(v) for v in r["timings"]["board"]) for r in rows
        ),
        "outputs": dict(Counter(r["decoding"][0]["raw"] for r in rows)),
        "qwen_forwards": sum(len(r["timings"]["qwen"]) for r in rows),
    }
