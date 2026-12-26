"""CPU-only overlap audit; never collects a trace or starts a GPU workload."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
from decimal import Decimal
from pathlib import Path


class InputRejected(ValueError):
    """Controlled diagnostic; never include a private pathname or raw value."""


def require(ok, message):
    if not ok:
        raise InputRejected(message)


def safe_input_error(exc):
    if isinstance(exc, InputRejected):
        return str(exc)
    if isinstance(exc, OSError):
        return "local input could not be read or decoded"
    if isinstance(exc, KeyError):
        return "required input field missing"
    if isinstance(exc, UnicodeError):
        return "invalid input text encoding"
    if isinstance(exc, json.JSONDecodeError):
        return "invalid JSON"
    if isinstance(exc, EOFError):
        return "truncated input"
    return "invalid measurement data"


def _object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate json field")
        out[key] = value
    return out


def load(text):
    def invalid(_):
        raise InputRejected("nonfinite json")
    return json.loads(text, parse_float=Decimal, parse_constant=invalid, object_pairs_hook=_object)


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def integer(x, name, low=0):
    require(type(x) is int and x >= low, name)
    return x


def scalar(x, name, factor):
    """Convert exact decimal host/event units to integer nanoseconds.

    Decimal multiplication uses a finite context; never round first and then
    ask whether the rounded result looks integral. The factors are powers of
    ten, so shift source digits exactly, rejecting any fractional nanosecond.
    Bound the domain to a signed 64-bit magnitude without allocating huge
    powers for untrusted decimal exponents.
    """
    require(type(x) in (int, Decimal), name)
    require(type(factor) is int and factor > 0, "invalid time scale")
    power = len(str(factor)) - 1
    require(factor == 10 ** power, "invalid time scale")
    if type(x) is int:
        value = x * factor
    else:
        require(x.is_finite(), name + " precision")
        sign, digits, exponent = x.as_tuple()
        if not any(digits):
            return 0
        shift = exponent + power
        if shift < 0:
            drop = -shift
            require(drop <= len(digits) and not any(digits[-drop:]), name + " precision")
            digits, shift = digits[:-drop], 0
        require(len(digits) + shift <= 19, name + " range")
        value = 0
        for digit in digits:
            value = value * 10 + digit
        value *= 10 ** shift
        if sign:
            value = -value
    require(abs(value) <= (1 << 63) - 1, name + " range")
    return value


def text_id(x):
    require(type(x) is str and 0 < len(x) <= 200, "bad identifier")
    return x


def measurement_id(x, field):
    """Bound public run/mode labels; never permit paths/control text."""
    require(type(x) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", x),
            "invalid measurement " + field)
    return x


def merge(items):
    out = []
    for a, b in sorted(items):
        require(a <= b, "negative interval")
        if a == b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def size(items):
    return sum(b - a for a, b in items)


def intersection(left, right):
    a, b = merge(left), merge(right)
    i = j = overlap = 0
    while i < len(a) and j < len(b):
        overlap += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def recorded_pre_model_abstention(row, mode):
    """Retain explicit no-model journal evidence, never call it observed zero."""
    if (row.get("success") is not False or row.get("strict") is not False
            or type(row.get("vision_frames")) is not int or row["vision_frames"] != 0
            or "first_action_ms" not in row or row["first_action_ms"] is not None):
        return False
    for field in ("decoding", "actions", "readings", "reads", "vision_spans",
                  "boundaries", "effects", "receipts"):
        if type(row.get(field)) is not list or row[field]:
            return False
    requests, bindings = row.get("requests"), row.get("bindings")
    if (type(requests) is not list or type(bindings) is not list
            or not requests or len(requests) != len(bindings)):
        return False
    for i, (req, binding) in enumerate(zip(requests, bindings), 1):
        if (type(req) is not dict or type(binding) is not dict
                or type(req.get("version")) is not int or req["version"] != i
                or type(binding.get("version")) is not int or binding["version"] != i
                or req.get("status") != "failed" or binding.get("status") != "abstain"
                or binding.get("arm") != mode or req.get("raw") != "" or binding.get("raw") != ""
                or type(req.get("tokens")) is not int or req["tokens"] != 0
                or type(binding.get("tokens")) is not int or binding["tokens"] != 0
                or "first_prefix" not in req or req["first_prefix"] is not None
                or type(binding.get("steps")) is not list or binding["steps"]):
            return False
    return True


def audit_paired(lines):
    """Paired.v1: both bracket endpoints are HOST samples; cuda_ms is unanchored."""
    it = iter(lines)
    meta = next(it, None)
    require(type(meta) is dict and meta.get("format") == "openskydive.paired.v1",
            "not paired.v1")
    require(type(meta.get("manifest")) is dict, "invalid manifest")
    order = meta["manifest"]["order"]
    require(type(order) is list and order, "empty or invalid order")
    require(type(meta.get("warmup_trials")) is list, "invalid warmup list")
    arms, seen = {}, set()
    for spec, row in zip(order, it, strict=True):
        require(type(spec) is dict and {"run", "mode"} <= spec.keys(),
                "manifest run/mode required")
        require(type(row) is dict and spec.keys() <= row.keys(),
                "trial missing manifest fields")
        # Compare identities type-exactly, including task payload; no row swaps.
        require(typed_equal({k: row[k] for k in spec}, spec), "row disagrees with manifest")
        run, mode = measurement_id(spec["run"], "run"), measurement_id(spec["mode"], "mode")
        require(run not in seen, "duplicated run")
        seen.add(run)
        stat = arms.setdefault(mode, {"trials": 0, "reader_events": 0, "qwen_events": 0,
                                      "both_observed": 0, "positive_host_bracket_trials": 0,
                                      "recorded_pre_model_abstention_trials": 0,
                                      "missing_role_trials": 0,
                                      "observed_host_submission_intersection_ns": 0})
        stat["trials"] += 1
        require(type(row.get("timings")) is dict, "missing timings")
        stages = []
        for role in ("reader", "qwen"):
            events = row["timings"].get(role)
            require(type(events) is list, "missing events")
            brackets = []
            for event in events:
                require(type(event) is dict and {"start", "submitted", "cuda_ms"} <= event.keys(),
                        "empty or malformed timing record")
                start = scalar(event["start"], "start", 10**6)
                stop = scalar(event["submitted"], "submitted", 10**6)
                elapsed = scalar(event["cuda_ms"], "elapsed_ms", 10**6)
                require(stop >= start and elapsed >= 0, "invalid timing")
                brackets.append((start, stop))
            stat[role + "_events"] += len(events)
            stages.append(brackets)
        if not any(stages):
            require(recorded_pre_model_abstention(row, mode), "empty trial without abstention evidence")
            stat["recorded_pre_model_abstention_trials"] += 1
        elif not all(stages):
            stat["missing_role_trials"] += 1
        else:
            value = intersection(*stages)
            stat["both_observed"] += 1
            stat["positive_host_bracket_trials"] += int(value > 0)
            stat["observed_host_submission_intersection_ns"] += value
    for stat in arms.values():
        # Missing/no-model trials do not contribute a fabricated observed zero.
        partial = stat["observed_host_submission_intersection_ns"]
        stat["observed_host_submission_intersection_ns"] = partial if stat["both_observed"] else None
        stat["host_submission_intersection_ns"] = partial if stat["both_observed"] == stat["trials"] else None
    return {"schema": "paired.v1", "warmup_trials_excluded": len(meta["warmup_trials"]),
            "modes": arms, "kernel_intersection_ns": None,
            "device_result": "unknown_no_common_device_execution_endpoints"}


def audit_contention(doc):
    """Describe concurrent host envelopes; do not infer kernels by adding elapsed_ms."""
    require(type(doc) is dict and doc.get("kind") == "real_model_gpu_contention",
            "not a contention probe")
    records = doc["records"]
    require(type(records) is list and records, "empty contention records")
    buckets = {"vision": [], "language": []}
    phases = {"warm", "vision_solo", "language_solo", "concurrent"}
    unknown = False
    n = dict.fromkeys(buckets, 0)
    event_durations = {}
    warmup_rows = 0
    for row in records:
        require(type(row) is dict and {"op", "phase", "host_ms", "device_ms"} <= row.keys(),
                "empty or malformed contention record")
        op, phase = row["op"], row["phase"]
        require(op in buckets and phase in phases, "unknown op or phase")
        h = scalar(row["host_ms"], "host_ms", 10**6)
        d = scalar(row["device_ms"], "device_ms", 10**6)
        require(h >= 0 and d >= 0, "negative duration")
        if phase == "warm":
            warmup_rows += 1
            continue
        require(phase == "concurrent" or phase == op + "_solo", "op disagrees with phase")
        event_durations.setdefault(op + "/" + phase, []).append(d)
        if phase != "concurrent":
            continue
        n[op] += 1
        if "t_abs" not in row:
            unknown = True
            continue
        a = scalar(row["t_abs"], "host absolute seconds", 10**9)
        require(a >= 0, "negative host timestamp")
        buckets[op].append((a, a + h))
    require(bool(event_durations), "no measured contention records")
    v, l = buckets["vision"], buckets["language"]
    observed = not unknown and all(n.values())
    overlap = intersection(v, l) if observed else None
    language_wall = size(merge(l)) if observed else None
    # Coverage of individual language calls eliminates the "400 encodes" illusion.
    by_call = [intersection(v, [call]) for call in l] if observed else []
    # Nearest-rank p95 is the maximum for n=8; never infer a population tail.
    summaries = {k: {"n": len(xs), "p95_ns": sorted(xs)[(95*len(xs)+99)//100-1]}
                 for k, xs in event_durations.items()}
    return {"schema": "contention", "concurrent_calls": n,
            "observed_warmup_records_excluded": warmup_rows,
            "worker_thread_warmup_verified": None, "call_cap_hit_verified": None,
            "event_elapsed_nearest_rank": summaries,
            "language_call_host_intersections_ns": by_call if observed else None,
            "host_call_intersection_ns": overlap, "language_host_union_ns": language_wall,
            "language_calls_with_positive_host_intersection":
                sum(x > 0 for x in by_call) if observed else None,
            "language_calls_without_host_intersection":
                sum(x == 0 for x in by_call) if observed else None,
            "device_result": "unknown_no_common_device_execution_endpoints",
            "kernel_intersection_ns": None}


def audit_kernels(doc, *, allow_empty=False):
    """Intersection of attributed GPU kernel execution intervals, never event brackets.

    Empty direct censuses are invalid. The SQLite importer may retain an
    explicitly inconclusive empty measurement only to report its diagnostics.
    """
    require(type(doc) is dict and doc.get("format") == "openskydive.kernel-census.v1",
            "unknown kernel schema")
    require(type(allow_empty) is bool, "invalid empty-record policy")
    # All values are attestations by upstream producer, not proofs of collection.
    kind = doc["evidence_kind"]
    require(kind in ("synthetic_fixture", "normalized_profiler_export"), "unknown evidence")
    c = doc["capture"]
    require(type(c) is dict, "invalid capture")
    dev, clock = text_id(c["device"]), text_id(c["clock"])
    lo, hi = integer(c["start_ns"], "window start"), integer(c["end_ns"], "window end")
    require(lo < hi, "invalid measurement window")
    complete, cut, warm = c["complete"], c["call_cap_hit"], c["warmup_excluded"]
    require(all(type(b) is bool for b in (complete, cut, warm)), "invalid coverage flags")
    dropped = integer(c["lost_records"], "invalid loss count")
    require(type(c["scope_pids"]) is list, "scope_pids must be list")
    scope = {integer(pid, "bad pid", 1) for pid in c["scope_pids"]}
    require(scope and len(scope) == len(c["scope_pids"]), "duplicate or empty scope")
    require(type(doc.get("correlations")) is list, "invalid correlation records")
    require(type(doc.get("kernels")) is list and (doc["kernels"] or allow_empty),
            "empty or invalid kernel records")
    mapping = {}
    for m in doc["correlations"]:
        require(type(m) is dict and bool(m), "empty or invalid correlation")
        key = (integer(m["pid"], "pid", 1), text_id(m["context"]),
               integer(m["correlation"], "correlation"))
        require(key[0] in scope and key not in mapping, "ambiguous mapping or pid")
        require(m["role"] in ("reader", "qwen", "other"), "unknown mapped role")
        mapping[key] = m["role"]
    roles = {"reader": [], "qwen": []}
    seen = set()
    unmapped = excluded = 0
    streams = {}
    for k in doc["kernels"]:
        require(type(k) is dict and k.get("record_type") == "kernel_execution",
                "empty or non-kernel activity")
        pid = integer(k["pid"], "pid", 1)
        context, kid = text_id(k["context"]), text_id(k["id"])
        device = text_id(k["device"])
        key = (device, pid, context, kid)
        require(key not in seen, "duplicate kernel activity")
        seen.add(key)
        if device != dev or pid not in scope:
            excluded += 1
            continue
        require(text_id(k["clock"]) == clock, "incomparable clock domain")
        stream = text_id(k["stream"])
        a, b = integer(k["start_ns"], "kernel start"), integer(k["end_ns"], "kernel end")
        require(a < b, "invalid kernel extent")
        a, b = max(a, lo), min(b, hi)
        if a >= b:
            continue
        streams.setdefault((pid, context, stream), []).append((a, b))
        role = mapping.get((pid, context, integer(k["correlation"], "correlation")))
        if role is None:
            unmapped += 1
        elif role != "other":
            roles[role].append((a, b))
    for intervals in streams.values():
        ordered = sorted(intervals)
        require(all(x[1] <= y[0] for x, y in zip(ordered, ordered[1:])),
                "contradictory overlapped kernels on a single execution stream")
    delta = intersection(roles["reader"], roles["qwen"]) if all(roles.values()) else None
    issues = [s for failed, s in [(not complete, "incomplete_capture"), (cut, "call_cap_hit"),
              (not warm, "warmup_not_excluded"), (dropped > 0, "lost_records"),
              (unmapped > 0, "unattributed_in_scope"), (not doc["kernels"], "empty_kernel_records"),
              (not all(roles.values()), "missing_role")]
              if failed]
    return {"schema": doc["format"], "evidence_kind": kind, "scope": "named_processes_device_window",
            "conditions_missing": issues, "scope_excluded_records": excluded,
            "unattributed_in_scope_records": unmapped,
            "reader_union_ns": size(merge(roles["reader"])),
            "qwen_union_ns": size(merge(roles["qwen"])),
            "observed_attributed_intersection_ns": delta,
            "kernel_intersection_ns": None if issues else delta,
            "device_result": ("inconclusive" if issues else
                              "conditional_on_independently_verified_export" if kind != "synthetic_fixture"
                              else "synthetic_only")}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("format", choices=["paired", "contention", "kernels"])
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True, help="Expected digest from independent source")
    a = p.parse_args(argv)
    try:
        # Bind the exact same bytes that are decoded, not a pathname reopened later.
        raw = a.path.read_bytes()
        require(sha256(raw) == a.sha256, "wrong input digest")
        if a.format == "paired":
            with gzip.open(io.BytesIO(raw), "rt", encoding="utf8") as stream:
                report = audit_paired(load(line) for line in stream)
        else:
            fn = audit_kernels if a.format == "kernels" else audit_contention
            report = fn(load(raw.decode("utf-8-sig")))
    except (OSError, ValueError, KeyError, TypeError, EOFError, ArithmeticError) as exc:
        p.exit(2, "measurement input rejected: " + safe_input_error(exc) + "\n")
    print(json.dumps({"input_sha256": a.sha256, **report}, sort_keys=True))


if __name__ == "__main__":
    main()
