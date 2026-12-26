"""Public CPU replay and mutations, with no private Nsight files or model loads."""

from copy import deepcopy

import pytest

from openskydive.overlap.archive import report
from openskydive.overlap.segments import check_segments, disjoint, shared
from openskydive.overlap.study import check_device, check_failed, check_study


@pytest.fixture(scope="module")
def evidence():
    return check_study()


def test_reviewed_public_study_keeps_all_attempts_and_no_complete_estimate(evidence):
    data, host, device, failed = evidence
    assert list(host["host"]) == ["window01", "window05", "window06", "window07"]
    assert failed["id"] == "window02" and len(failed["rows"]) == 2
    base = data["runs"][0]["rows"][-1]["reader"]
    rows = [r for proc in [*data["runs"], failed] for r in proc["rows"]]
    assert len(rows) == 14
    for row in rows:
        assert row["qwen"]["ids"] == [98287, 91, 100853, 248046]
        assert row["qwen"]["raw"] == "搜索|邮件"
        for first, other in zip(base, row["reader"], strict=True):
            assert (
                first["scores"] == other["scores"] and first["cells"] == other["cells"]
            )
    for name, expected in [("window05", 4379775), ("window06", 224830)]:
        profile = device["profiles"][name]
        assert profile["result"]["kernel_intersection_ns"] is None
        assert profile["result"]["observed_attributed_intersection_ns"] == expected
        assert profile["conditions"]["lost_records"] is None
        assert profile["conditions"]["time_alignment_verified"] is None
        assert profile["conditions"]["call_cap_hit"] is None
        assert device["invocations"][name]["reader_kernels_per_call"] == [44] * 16
    calls = device["invocations"]["window05"]
    assert calls["ordinary_qwen_shared_ns_per_range"] == [0] * 5
    assert calls["graph_shared_ns_per_launch"] == [2265899, 1096760, 1017116, 0]
    assert host["pairs"]["graph"]["traced_minus_control_ms"]["drained_ms"] == 2.5996
    assert host["pairs"]["native"]["traced_minus_control_ms"]["drained_ms"] == 379.5755


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "stamps",
        "manifest_bool",
        "pressure",
        "idle",
        "collector",
        "tokens",
        "thread",
        "role",
        "removed_warmup",
        "id",
        "shard",
        "frame",
        "driver",
        "protocol",
        "source",
    ],
)
def test_reject_host_record_changes(evidence, change):
    data = deepcopy(evidence[0])
    r = data["runs"][1]
    m, s = r["manifest"], r["startup"]
    if change == "order":
        data["runs"].reverse()
    elif change == "stamps":
        m["admitted_utc"] = data["runs"][0]["manifest"]["admitted_utc"]
    elif change == "manifest_bool":
        m["order"][0]["trace_requested"] = 1
    elif change == "pressure":
        m["idle"][-5][1] = 16
    elif change == "idle":
        m["idle"][-7][0] = -29.99
    elif change == "collector":
        s["collector"] = data["runs"][0]["startup"]["collector"]
    elif change == "tokens":
        s["input_ids"][-1] += 1
    elif change == "thread":
        r["rows"][1]["same_threads"] = 1
    elif change == "role":
        r["rows"][0]["marked"] = True
    elif change == "removed_warmup":
        r["rows"].pop(1)
    elif change == "id":
        r["id"] = "window01"
    elif change == "shard":
        next(iter(m["shards"].values()))["sha256"] = "0" * 64
    elif change == "frame":
        s["rgb"].reverse()
    elif change == "driver":
        m["gpu_driver"] += "b"
    elif change == "protocol":
        s["protocol"] = "0" * 40
    else:
        m["sources"]["openskydive/fastdecode/graph.py"] = "f" * 64
    with pytest.raises(ValueError):
        report(data)


@pytest.mark.parametrize(
    "key",
    [
        "lost_records",
        "call_cap_hit",
        "complete",
        "time_alignment_verified",
        "concurrent_kernel_activity",
        "markers",
        "warning",
        "full",
        "bin",
        "layout",
        "depth",
        "children",
        "staging",
        "reader",
        "missing",
        "relabel",
        "failed",
    ],
)
def test_no_promotion_of_partial_results(evidence, key):
    data, _, saved, failed = evidence
    profile = deepcopy(saved["profiles"]["window05"])
    run = data["runs"][1]
    invocation = deepcopy(saved["invocations"]["window05"])
    if key in profile["conditions"]:
        profile["conditions"][key] = 0 if key == "lost_records" else True
    elif key == "markers":
        profile["inventory"]["markers"]["openskydive.qwen.graph"] -= 1
    elif key == "warning":
        profile["diagnostics"]["possible_missing_cuda_events"] = False
    elif key == "full":
        profile["result"]["kernel_intersection_ns"] = 4379775
    elif key == "bin":
        profile["occupancy"]["bins"][0][3] += 1
    elif key == "layout":
        profile["occupancy"]["bin_fields_ns"].reverse()
    elif key == "depth":
        profile["inventory"]["stack_check"]["native_depth_reported"] = True
    elif key == "children":
        invocation["graph_children_per_launch"] = [12195, 0, 0, 0]
    elif key == "staging":
        invocation["ordinary_qwen_kernels_per_range"] = [12197, 0, 0, 0, 0]
        invocation["graph_children_per_launch"] = []
    elif key == "reader":
        invocation["reader_kernels_per_call"][:2] = [88, 0]
    elif key == "missing":
        invocation["graph_shared_ns_per_launch"].pop()
    elif key == "relabel":
        profile["result"]["mode"] = "native"
    elif key == "failed":
        attempt = deepcopy(failed)
        attempt["rows"].append(deepcopy(run["rows"][-1]))
        with pytest.raises(ValueError):
            check_failed(data, attempt)
        return
    with pytest.raises(ValueError):
        check_device(run, profile)
        check_segments(invocation, profile)


def test_invocation_join_does_not_sum_duplicates():
    with pytest.raises(ValueError, match="overlap within"):
        disjoint([[(2, 9)], [(8, 10)]])
    assert shared(disjoint([[(2, 9), (9, 14)]]), disjoint([[(4, 12), (13, 19)]])) == 9
