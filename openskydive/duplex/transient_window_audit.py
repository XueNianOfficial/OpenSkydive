"""Offline paired transient-visibility audit. No capture, device, model, or executor."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _fields(obj, names):
    _need(isinstance(obj, dict) and set(obj) == set(names.split()), "unexpected/missing fields")


def _int(value):
    _need(type(value) is int and 0 <= value < 2**63, "expected nonnegative int64 timestamp/count")
    return value


def _hex(value):
    _need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _pairs(pairs):
    obj = {}
    for k, v in pairs:
        _need(k not in obj, "duplicate JSON field")
        obj[k] = v
    return obj


def load(path):
    def bad_constant(_):
        raise ValueError("non-finite JSON constant")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_pairs,
                      parse_constant=bad_constant)


def _kind(start, end, ready, on, off, margin):
    # Independent per-stamp +/- eps => 2 eps on each strict comparison. Ties ambiguous.
    if end + margin < on or off + margin < start:
        return "outside"
    if start - on <= margin or off - end <= margin:
        return "source_boundary"
    if off - ready > margin:
        return "strict"
    return "late" if ready - off > margin else "ready_boundary"


def audit(data, manifest_sha256):
    _fields(data, "manifest completed stop")
    m = data["manifest"]
    _fields(m, "schema evidence_label observer_sha256 clock_sha256 fixture_sha256 "
               "policies exposure_tolerance_us timestamp_error_us pairs")
    _need(digest(m) == _hex(manifest_sha256), "external manifest hash mismatch")
    _need(m["schema"] == "openskydive.transient-windows.v1", "schema")
    _need(m["evidence_label"] in ("synthetic", "reported_fixture"), "scope")
    for field in ("observer_sha256", "clock_sha256", "fixture_sha256"):
        _hex(m[field])
    _fields(m["policies"], "A B")
    for pin in m["policies"].values():
        _hex(pin)
    tolerance = _int(m["exposure_tolerance_us"])
    eps = _int(m["timestamp_error_us"])
    pairs = m["pairs"]
    _need(type(pairs) is list and pairs, "empty/non-list schedule")
    planned = []
    counterbalance = Counter()
    seen_ids = set()
    for p in pairs:
        _fields(p, "id order nominal_us goal_sha256")
        ident = p["id"]
        _need(type(ident) is str and ident and ident not in seen_ids, "duplicate/empty pair ID")
        seen_ids.add(ident)
        _need(p["order"] in ("AB", "BA"), "arm order")
        n = _int(p["nominal_us"])
        _need(n > 0, "nonpositive nominal exposure")
        _hex(p["goal_sha256"])
        counterbalance[n, p["order"]] += 1
        planned.extend((p, arm) for arm in p["order"])
    _need(all(counterbalance[n, "AB"] == counterbalance[n, "BA"] for n, _ in counterbalance),
          "expected counterbalanced arm order for each nominal exposure")
    rows = data["completed"]
    _need(type(rows) is list and len(rows) <= len(planned), "completed prefix")
    stop = data["stop"]
    if len(rows) == len(planned):
        _need(stop is None, "full set cannot have stop record")
    else:
        _fields(stop, "state next_pair next_arm")
        p, arm = planned[len(rows)]
        _need(stop == {"state": stop["state"], "next_pair": p["id"], "next_arm": arm}
              and stop["state"] in ("not_started", "interrupted"), "partial prefix/stop mismatch")

    sessions, results = set(), {}
    by_arm = {a: Counter() for a in "AB"}
    for (p, arm), row in zip(planned, rows):
        _fields(row, "pair arm session_sha256 completeness_sha256 command_us confirmed_us "
                     "next_mutation_us frames")
        _need((row["pair"], row["arm"]) == (p["id"], arm), "unexpected trial order")
        sid = _hex(row["session_sha256"])
        _need(sid not in sessions, "session reused")
        sessions.add(sid)
        _hex(row["completeness_sha256"])  # Reference only; caller must independently audit seal.
        cmd, on, off = map(_int, (row["command_us"], row["confirmed_us"], row["next_mutation_us"]))
        _need(cmd <= on < off, "wrong fixture ordering")
        frames = row["frames"]
        _need(type(frames) is list, "frame list")
        counts, nominal_hit, first_ready, last_seq, last_start = Counter(), False, None, -1, -1
        for f in frames:
            _fields(f, "seq capture_start_us capture_end_us ready_us observed_sha256")
            seq, start, end, ready = map(_int, (f["seq"], f["capture_start_us"],
                                               f["capture_end_us"], f["ready_us"]))
            _need(seq > last_seq and start >= last_start and start <= end <= ready,
                  "invalid capture sequence/timestamp")
            last_seq, last_start = seq, start
            if _hex(f["observed_sha256"]) != p["goal_sha256"]:
                counts["other_semantics"] += 1
                continue
            kind = _kind(start, end, ready, on, off, 2*eps)
            counts[kind] += 1
            if kind == "strict":
                first_ready = ready if first_ready is None else min(first_ready, ready)
            nominal_hit |= _kind(start, end, ready, on, on + p["nominal_us"], 2*eps) == "strict"
        strict = first_ready is not None
        resolvable = off - on > 4*eps
        res = {"pair": p["id"], "arm": arm, "nominal_us": p["nominal_us"],
               "command_to_confirmed_us": on - cmd, "actual_exposure_us": off - on,
               "strict": strict if resolvable else None, "on_to_first_strict_ready_us": None if not strict else first_ready-on,
               "hypothetical_nominal_hit": nominal_hit, "frame_diagnostics": dict(counts)}
        results[p["id"], arm] = res
        by_arm[arm].update(completed=1, scorable=int(resolvable), strict=int(strict),
                           unresolved=int(not resolvable), nominal_only=int(resolvable and nominal_hit and not strict),
                           actual_only=int(strict and not nominal_hit))
    paired, comparable = [], Counter()
    for p in pairs:
        a, b = (results.get((p["id"], arm)) for arm in "AB")
        if a is None or b is None:
            paired.append({"pair":p["id"], "eligibility":"incomplete"})
            continue
        if a["strict"] is None or b["strict"] is None:
            paired.append({"pair":p["id"], "eligibility":"clock_resolution_insufficient"})
            continue
        delta = abs(a["actual_exposure_us"] - b["actual_exposure_us"])
        eligible = delta + 4*eps <= tolerance
        outcome = ("both" if b["strict"] else "A_only") if a["strict"] else (
            "B_only" if b["strict"] else "neither")
        paired.append({"pair":p["id"], "eligibility":"matched" if eligible else "exposure_mismatch",
                       "abs_exposure_diff_us":delta, "raw_outcome":outcome})
        if eligible:
            comparable[outcome] += 1
    interrupted = int(stop is not None and stop["state"] == "interrupted")
    return {"evidence_label": m["evidence_label"], "manifest_sha256":manifest_sha256,
            "planned":len(planned), "completed":len(rows), "interrupted":interrupted,
            "not_run":len(planned)-len(rows)-interrupted, "session_complete":stop is None,
            "arms":{arm:dict(counts) for arm,counts in by_arm.items()},
            "matched_pair_outcomes":dict(comparable), "pairs":paired,
            "trials":list(results.values()), "independent_physical_display_latency":"unmeasured"}


def inspect_legacy(data):
    """Recount published synthetic source-sequence matches; never invent missing times."""
    _need(data.get("scope") == "balanced descriptive CPU synthetic repeats", "legacy scope")
    _need([r.get("order") for r in data["runs"]] == ["AB", "BA"], "legacy order")
    output = []
    for run in data["runs"]:
        item = {"order":run["order"]}
        changes, nframes = run["schedule_changes"], _int(run["frames"])
        _need(type(changes) is list and len(changes)>0 and all(type(i) is int for i in changes)
              and sorted(set(changes)) == changes and 0 <= changes[0] <= changes[-1] < nframes,
              "legacy schedule")
        for key in ("baseline", "candidate"):
            arm = run[key]
            detail = arm["changes_detail"]
            _need(len(detail) == len(changes), "incomplete details")
            hits = 0
            for ix, (row, tick) in enumerate(zip(detail, changes)):
                begin, nxt = tick+1, changes[ix+1]+1 if ix+1<len(changes) else nframes+1
                _need(_int(row["source_release_seq"]) == begin, "legacy release mismatch")
                seq, lat, age = row["matched_source_seq"], row["ready_latency_ms"], row["matched_source_age_ms"]
                if seq is None:
                    _need(lat is None and age is None, "partial miss")
                    continue
                _need(begin <= _int(seq) < nxt and all(type(v) in (int,float) and math.isfinite(v)
                      and v >= 0 for v in (lat,age)), "match outside source interval")
                hits += 1
            _need(_int(arm["detected"]) == hits and _int(arm["missed_persistent_changes"]) == len(detail)-hits
                  and _int(arm["changes"]) == len(detail), "legacy count mismatch")
            item[key] = {"sequence_matches":hits, "changes":len(detail)}
        output.append(item)
    return {"evidence_label":"published_cpu_synthetic_summary", "recount":output,
            "strict_actual_window_hits":None, "reason":"no absolute confirmation, next mutation, "
            "capture interval and readiness timestamps in change-level summary"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest-sha256")
    group.add_argument("--inspect-legacy", action="store_true")
    args = p.parse_args()
    try:
        data = load(args.evidence)
        output = inspect_legacy(data) if args.inspect_legacy else audit(data, args.manifest_sha256)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.exit(2, f"invalid evidence: {exc}\n")
    print(json.dumps(output, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
