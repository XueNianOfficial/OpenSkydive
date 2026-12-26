import gzip
import hashlib
import json
import subprocess
import sys
from decimal import Decimal, localcontext

import pytest

from openskydive.duplex.device_overlap_audit import (
    audit_contention, audit_kernels, audit_paired, intersection, load, scalar,
)


def kernel(i, corr, stream, start, end):
    return dict(record_type="kernel_execution", id=str(i), pid=12, context="ctx",
                device="GPU0", clock="trace-ts", stream=stream, correlation=corr,
                start_ns=start, end_ns=end)


def census():
    return {
        "format": "openskydive.kernel-census.v1", "evidence_kind": "synthetic_fixture",
        "capture": dict(device="GPU0", clock="trace-ts", start_ns=100, end_ns=200,
                        complete=True, call_cap_hit=False, warmup_excluded=True,
                        lost_records=0, scope_pids=[12]),
        "correlations": [dict(pid=12, context="ctx", correlation=i, role=r)
                         for i, r in [(1, "reader"), (2, "qwen")]],
        "kernels": [kernel("a", 1, "s1", 85, 125), kernel("b", 1, "s3", 118, 135),
                    kernel("c", 2, "s2", 115, 140), kernel("d", 2, "s2", 190, 230)]}


def test_clip_union_and_scope():
    d = census()
    d["kernels"] += [dict(kernel("e", 2, "s1", 3, 6), device="other"),
                     dict(kernel("f", 2, "s1", 3, 6), pid=99)]
    r = audit_kernels(d)
    assert r["device_result"] == "synthetic_only"
    assert (r["reader_union_ns"], r["qwen_union_ns"], r["kernel_intersection_ns"]) == (35, 35, 20)
    assert r["scope_excluded_records"] == 2


def test_conditional_known_zero_not_unknown():
    d = census()
    d["evidence_kind"] = "normalized_profiler_export"
    d["kernels"] = [kernel("a", 1, "s1", 100, 120), kernel("b", 2, "s1", 120, 130)]
    r = audit_kernels(d)
    assert r["kernel_intersection_ns"] == 0
    assert r["device_result"] == "conditional_on_independently_verified_export"
    d["kernels"].pop()
    missing = audit_kernels(d)
    assert missing["kernel_intersection_ns"] is None
    assert missing["observed_attributed_intersection_ns"] is None


@pytest.mark.parametrize("field,value", [
    ("complete", False), ("call_cap_hit", True), ("warmup_excluded", False), ("lost_records", 1)])
def test_negative_or_truncated_coverage_inconclusive(field, value):
    d = census()
    d["capture"][field] = value
    r = audit_kernels(d)
    assert r["device_result"] == "inconclusive"
    assert r["kernel_intersection_ns"] is None and r["observed_attributed_intersection_ns"] == 20


def test_graph_child_must_be_attributed():
    d = census()
    d["kernels"][1]["correlation"] = 800
    r = audit_kernels(d)
    assert r["unattributed_in_scope_records"] == 1
    assert r["kernel_intersection_ns"] is None
    assert r["observed_attributed_intersection_ns"] == 10


@pytest.mark.parametrize("bad", ["clock", "type", "zero", "dtype", "dup", "same_stream", "bool",
                                "bad_mapping", "nan"])
def test_invalid_census(bad):
    d = census()
    k = d["kernels"][0]
    if bad == "clock":
        k["clock"] = "qpc"
    elif bad == "type":
        k["record_type"] = "cuda_event_bracket"
    elif bad == "zero":
        k["end_ns"] = k["start_ns"]
    elif bad == "dtype":
        k["start_ns"] = 85.0
    elif bad == "dup":
        d["kernels"].append(dict(k))
    elif bad == "same_stream":
        d["kernels"][2]["stream"] = k["stream"]
    elif bad == "bool":
        d["capture"]["complete"] = 1
    elif bad == "bad_mapping":
        d["correlations"].append(dict(d["correlations"][0], role="qwen"))
    else:
        with pytest.raises(ValueError):
            load('{"n":NaN}')
        return
    with pytest.raises(ValueError):
        audit_kernels(d)


def paired():
    spec = dict(run="r", mode="duplex", task={"enabled": True})
    meta = {"format": "openskydive.paired.v1", "manifest": {"order": [spec]}, "warmup_trials": [1]}
    row = dict(spec, timings={
        "reader": [{"start": 10, "submitted": 15, "cuda_ms": 13}],
        "qwen": [{"start": 12, "submitted": 20, "cuda_ms": 10}]})
    return meta, row


def test_submission_overlap_not_kernel_evidence():
    r = audit_paired(paired())
    assert r["kernel_intersection_ns"] is None
    assert r["modes"]["duplex"]["host_submission_intersection_ns"] == 3_000_000
    assert r["warmup_trials_excluded"] == 1


@pytest.mark.parametrize("bad", ["empty", "extra", "missing", "repeat", "row_id", "nested_type"])
def test_invalid_archive(bad):
    m, row = paired()
    args = [m, row]
    if bad == "empty":
        args = []
    elif bad == "extra":
        args.append(row)
    elif bad == "missing":
        args.pop()
    elif bad == "repeat":
        m["manifest"]["order"] *= 2
        args.append(row)
    elif bad == "row_id":
        row["run"] = "other"
    else:
        row["task"] = {"enabled": 1}
    with pytest.raises(ValueError):
        audit_paired(args)


@pytest.mark.parametrize("field", ["run", "mode"])
def test_trial_identity_must_be_bound_by_manifest(field):
    m, row = paired()
    del m["manifest"]["order"][0][field]
    row[field] = "unbound"
    with pytest.raises(ValueError, match="manifest run/mode required"):
        audit_paired([m, row])


@pytest.mark.parametrize("value", ["", "   ", "line\nfeed", "home/private", True, 1])
@pytest.mark.parametrize("field", ["run", "mode"])
def test_identity_is_a_safe_typed_label(field, value):
    m, row = paired()
    m["manifest"]["order"][0][field] = row[field] = value
    with pytest.raises(ValueError, match="invalid measurement"):
        audit_paired([m, row])


def abstention(row):
    row.update(timings={"reader": [], "qwen": []}, success=False, strict=False,
               vision_frames=0, first_action_ms=None,
               requests=[dict(version=1, status="failed", tokens=0, raw="", first_prefix=None)],
               bindings=[dict(version=1, arm=row["mode"], status="abstain", tokens=0, raw="", steps=[])])
    row.update({k: [] for k in ("decoding", "actions", "readings", "reads", "vision_spans",
                                "boundaries", "effects", "receipts")})
    return row


def test_explicit_pre_model_abstention_retained_not_measured_zero():
    m, row = paired()
    arm = audit_paired([m, abstention(row)])["modes"]["duplex"]
    assert arm["trials"] == 1 and arm["recorded_pre_model_abstention_trials"] == 1
    assert arm["both_observed"] == 0 and arm["missing_role_trials"] == 0
    assert arm["host_submission_intersection_ns"] is None
    assert arm["observed_host_submission_intersection_ns"] is None


def test_mixed_observed_and_abstention_report_partial_host_sum_only():
    m, row = paired()
    second = dict(m["manifest"]["order"][0], run="second")
    m["manifest"]["order"].append(second)
    arm = audit_paired([m, row, abstention(dict(second))])["modes"]["duplex"]
    assert arm["trials"] == 2 and arm["both_observed"] == 1
    assert arm["observed_host_submission_intersection_ns"] == 3_000_000
    assert arm["recorded_pre_model_abstention_trials"] == 1
    assert arm["host_submission_intersection_ns"] is None


@pytest.mark.parametrize("bad", ["no_journal", "wrong_mode", "positive_tokens", "actual_action",
                                "truthy_failure", "wrong_version", "missing_field"])
def test_empty_trial_without_explicit_abstention_evidence_rejected(bad):
    m, row = paired()
    abstention(row)
    if bad == "no_journal":
        row.pop("bindings")
    elif bad == "wrong_mode":
        row["bindings"][0]["arm"] = "other"
    elif bad == "positive_tokens":
        row["requests"][0]["tokens"] = 1
    elif bad == "actual_action":
        row["actions"].append({"kind": "open"})
    elif bad == "truthy_failure":
        row["success"] = 0
    elif bad == "wrong_version":
        row["bindings"][0]["version"] = True
    else:
        row.pop("first_action_ms")
    with pytest.raises(ValueError, match="empty trial"):
        audit_paired([m, row])


def test_single_missing_role_retained_as_unknown_not_zero():
    m, row = paired()
    row["timings"]["reader"] = []
    arm = audit_paired([m, row])["modes"]["duplex"]
    assert arm["missing_role_trials"] == 1
    assert arm["host_submission_intersection_ns"] is None
    assert arm["observed_host_submission_intersection_ns"] is None


def test_empty_timing_event_rejected():
    m, row = paired()
    row["timings"]["reader"] = [{}]
    with pytest.raises(ValueError, match="empty or malformed timing"):
        audit_paired([m, row])


def test_empty_normalized_kernel_census_rejected():
    d = census()
    d["kernels"] = []
    with pytest.raises(ValueError, match="empty or invalid kernel records"):
        audit_kernels(d)


def test_exact_scaling_independent_of_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 2
        assert scalar(Decimal("123456789.000001"), "ms", 10**6) == 123456789000001
        assert scalar(Decimal("1.230000"), "ms", 10**6) == 1230000
        assert scalar(Decimal("-0.000001"), "ms", 10**6) == -1
        assert scalar(Decimal("0E-10000000"), "ms", 10**6) == 0


@pytest.mark.parametrize("value,factor", [
    ("0.0000010000000000000000000000000000000001", 10**6),
    ("123456789.0000000000000000000000000001", 10**6),
    ("0.0000000010000000000000000000000000000001", 10**9),
    ("1E-10000000", 10**6),
])
def test_inexact_subnanosecond_rejected_before_any_rounding(value, factor):
    with localcontext() as ctx:
        ctx.prec = 2
        with pytest.raises(ValueError, match="precision"):
            scalar(Decimal(value), "timing", factor)


def test_unbounded_decimal_exponent_rejected_without_expanding_it():
    with pytest.raises(ValueError, match="range"):
        scalar(Decimal("1E10000000"), "timing", 10**6)


def rr(op, t, h, d, phase="concurrent"):
    return dict(op=op, phase=phase, t_abs=t, host_ms=h, device_ms=d)


def test_host_contention_union_and_tail():
    d = dict(kind="real_model_gpu_contention", records=[rr("language", 0, 30, 28),
             rr("language", 2, 40, 35), rr("vision", 0, 15, 10),
             rr("vision", 3, 15, 7, "warm")])
    r = audit_contention(d)
    assert r["host_call_intersection_ns"] == 15_000_000
    assert r["language_calls_without_host_intersection"] == 1
    assert r["kernel_intersection_ns"] is None
    assert r["observed_warmup_records_excluded"] == 1
    assert r["event_elapsed_nearest_rank"]["language/concurrent"] == {"n": 2, "p95_ns": 35_000_000}
    del d["records"][0]["t_abs"]
    r = audit_contention(d)
    assert r["host_call_intersection_ns"] is None and r["language_calls_without_host_intersection"] is None


@pytest.mark.parametrize("rows", [[], [{}], [rr("vision", 3, 15, 7, "warm")]])
def test_empty_or_warmup_only_contention_refused(rows):
    with pytest.raises(ValueError, match="records|record"):
        audit_contention(dict(kind="real_model_gpu_contention", records=rows))


def test_incompatible_solo_phase_refused():
    with pytest.raises(ValueError):
        audit_contention(dict(kind="real_model_gpu_contention", records=[rr("vision", 0, 10, 9, "language_solo")]))


def test_same_elapsed_durations_compatible_with_two_device_timelines():
    # Exact same hypothetical launch timestamps and event elapsed durations do not
    # constrain alignment of independently queued streams to their launch clock.
    assert intersection([(0, 10)], [(10, 20)]) == 0
    assert intersection([(0, 10)], [(5, 15)]) == 5


def test_cli_digest_and_framing(tmp_path):
    path = tmp_path / "paired.jsonl.gz"
    data = gzip.compress(("\n".join(json.dumps(x) for x in paired())+"\n").encode())
    path.write_bytes(data)
    args = [sys.executable, "-B", "-m", "openskydive.duplex.device_overlap_audit",
            "paired", str(path), "--sha256"]
    good = subprocess.run(args + [hashlib.sha256(data).hexdigest()], capture_output=True, text=True)
    assert good.returncode == 0 and json.loads(good.stdout)["kernel_intersection_ns"] is None
    bad = subprocess.run(args + ["0"*64], capture_output=True, text=True)
    assert bad.returncode == 2 and "wrong input digest" in bad.stderr


def test_duplicate_json_rejected():
    with pytest.raises(ValueError):
        load('{"field":0,"field":1}')


def test_cli_does_not_expose_local_missing_file_path(tmp_path):
    path = tmp_path / "private_input_marker_file.json"
    args = [sys.executable, "-B", "-m", "openskydive.duplex.device_overlap_audit",
            "kernels", str(path), "--sha256", "0"*64]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 2
    assert "local input could not be read" in result.stderr
    assert str(path) not in result.stderr and path.name not in result.stderr
