"""Private V1 and Ubuntu data are never needed by these preflight checks."""

import hashlib
import json
import uuid

import pytest

from tools import desktop_continuity_preflight as check


def test_coverage_excludes_the_target_from_history():
    counts = check.coverage([check.runs([*range(8), *range(9, 18)]), []])
    assert counts["steps"] == 17
    assert counts["adjacent_pairs"] == 15
    assert counts["8"]["overlapping_windows_k_steps"] == 3
    assert counts["8"]["targets_with_k_past_steps"] == 1
    assert counts["16"]["targets_with_k_past_steps"] == 0


def test_historical_storage_inventory():
    assert check.volume_cost("ubuntu", 0, 0)["required_bytes"] == 73_520_638_209
    assert check.volume_cost("win_mac", 0, 0)["required_bytes"] == 102_005_473_280
    with pytest.raises(ValueError):
        check.volume_cost("other", 0, 0)


def test_header_requires_a_complete_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"unexpected":42}\n')
    with pytest.raises(ValueError, match="pre-split hash header"):
        check.staged_hashes(path)
    path.write_bytes(b'{"system":"unknown"}\n')
    with pytest.raises(ValueError, match="unrecognized system"):
        check.metadata(path)


def test_portable_preflight_with_artificial_files(tmp_path, monkeypatch):
    """Exercise the fixed inventory and every path with generated input and test-only pins."""
    def put(name, data):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        return path

    def pin(name, path):
        monkeypatch.setattr(check, name, hashlib.sha256(path.read_bytes()).hexdigest())

    def encode(value):
        return (json.dumps(value) + "\n").encode()

    visible = "a" * 64
    header = ('{"id":"' + visible + '","trajectory":"' + check.digest("other-0") + '","_task":"'
              + visible + '","_original_task":"' + visible + '","step":0,').encode()
    # Invalid JSON after the prefix deliberately ensures that no V1 payload is decoded.
    rows = put("processed/agentnet/chunks/rows.jsonl", header + b"\xff\n")
    monkeypatch.setattr(check, "PREFIX_SHA", hashlib.sha256(header).hexdigest())
    pin("WORKING_SET_SHA", put("data-reports/working-set.json", encode({"agentnet": {
        "partitions": {"train": {"rows": 1, "adjacent_pairs": 0}},
        "alignment": {"counts": {"source_tasks": 1, "source_steps": 1, "decoded": 1}},
    }})))
    metadata = bytearray()
    annotations = bytearray()
    for index in range(17532):
        metadata.extend(encode(dict(task_id=f"other-{index}", system="Windows", step_num=1)))
    for index in range(5000):
        task = dict(task_id=f"local-{index}", instruction=f"Open synthetic item {index}.")
        metadata.extend(encode(dict(**task, system="Ubuntu", step_num=1)))
        step = dict(index=0, image=f"{uuid.UUID(int=index)}.png",
                    value=dict(code="computer.terminate(status='done')", last_step_correct=False))
        annotations.extend(encode(dict(**task, traj=[step], task_completed=False)))
    pin("META_SHA", put("sources/agentnet/meta_data_merged.jsonl", metadata))
    pin("UBUNTU_SHA", put("sources/agentnet-continuity/agentnet_ubuntu_5k.jsonl", annotations))
    monkeypatch.setattr(check, "UBUNTU_BYTES", len(annotations))

    output = tmp_path / "continuity/continuity-v1.json"
    result = check.aggregate(tmp_path)
    assert result["ubuntu"]["coverage"]["disjoint_full_paths_with_instruction"]["tasks"] == 5000
    assert result["ubuntu"]["counts"]["task_outcome_true"] == 0
    payload = check.encode(result)
    assert payload.endswith(b"\r\n") and b"\n" not in payload.replace(b"\r\n", b"")
    assert b"Open synthetic" not in payload and b"local-" not in payload
    with pytest.raises(ValueError, match="historical digest"):
        check.run(tmp_path)
    assert not output.exists()
    monkeypatch.setattr(check, "PREFLIGHT_SHA", hashlib.sha256(payload).hexdigest())
    check.run(tmp_path)
    with pytest.raises(ValueError, match="already present"):
        check.run(tmp_path)
    assert output.read_bytes() == payload
    rows.write_bytes(header[:-2] + b"1,\n")
    with pytest.raises(ValueError, match="V1 pre-split prefix mismatch"):
        check.aggregate(tmp_path)
    rows.write_bytes(header + b"no newline")
    with pytest.raises(ValueError, match="incomplete pre-split line"):
        check.staged_hashes(rows)
