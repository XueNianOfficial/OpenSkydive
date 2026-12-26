"""Static/fake resource preflight controls; never load actual Qwen or CUDA."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import timedelta

import pytest

from openskydive.duplex import matched_qwen_preflight as p
from openskydive.duplex import matched_qwen_preflight_supervise as s
from openskydive.duplex import matched_qwen_preflight_worker as w


class Renderer:
    def render(self, messages):
        return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))

    def count(self, text):
        return max(1, len(text) // 4)


def _write(root, name, obj):
    path = root / name
    if isinstance(obj, bytes):
        path.write_bytes(obj)
    else:
        path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def fake_snapshot(root):
    a, b = "model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors"
    _write(root, a, b"synthetic-shard-1")
    _write(root, b, b"synthetic-shard-2")
    _write(root, "model.safetensors.index.json", {"metadata": {"total_size": 100},
                                                   "weight_map": {"x": a, "y": b}})
    _write(root, "config.json", {"text_config": {"max_position_embeddings": 65536}})
    _write(root, "generation_config.json", {"eos_token_id": [1, 2]})
    _write(root, "tokenizer_config.json", {"model_max_length": 65536})
    _write(root, "tokenizer.json", {"opaque": "fixture"})
    _write(root, "chat_template.jinja", b"synthetic template")
    return p.SnapshotSpec("fixture-revision", 100, {a: p.digest(root / a), b: p.digest(root / b)},
                          {n: p.digest(root / n) for n in ("tokenizer.json", "chat_template.jinja")})


def test_local_fingerprint_fake_bytes_and_custom_code_extra_or_mismatch(tmp_path):
    spec = fake_snapshot(tmp_path)
    out = p.fingerprint_model(tmp_path, spec=spec)
    assert out["weight_bytes"] == 100 and len(out["files"]) == 8
    assert out == p.fingerprint_model(tmp_path, spec=spec)
    _write(tmp_path, "local_model.py", b"not executed")
    with pytest.raises(p.PreflightError, match="executable"):
        p.fingerprint_model(tmp_path, spec=spec)
    (tmp_path / "local_model.py").unlink()
    _write(tmp_path, "tokenizer_config.json", {"auto_map": {"AutoTokenizer": "custom.X"}})
    with pytest.raises(p.PreflightError, match="custom"):
        p.fingerprint_model(tmp_path, spec=spec)
    _write(tmp_path, "tokenizer_config.json", {"model_max_length": 65536})
    _write(tmp_path, "unexpected_config.json", {})
    with pytest.raises(p.PreflightError, match="unreviewed"):
        p.fingerprint_model(tmp_path, spec=spec)
    (tmp_path / "unexpected_config.json").unlink()
    _write(tmp_path, next(iter(spec.shards)), b"tampered")
    with pytest.raises(p.PreflightError, match="hash mismatch"):
        p.fingerprint_model(tmp_path, spec=spec)


def test_effective_context_and_tiers_are_static_only_and_combined_bound():
    assert p.effective_context({"max_position_embeddings": 8192}, 10**30) == 8192
    assert p.effective_context({"max_position_embeddings": 8192}, 4096) == 4096
    assert p.effective_context({"max_position_embeddings": 8192, "sliding_window": 4096}) == 4096
    assert p.choose_tiers(1000, 500, 8192) == p.matched.Limits(1024, 4096)
    assert p.choose_tiers(4000, 900, 10000) == p.matched.Limits(1536, 6144)
    with pytest.raises(p.PreflightError):
        p.choose_tiers(4000, 900, 7000)
    with pytest.raises(p.PreflightError):
        p.choose_tiers(9000, 100, 32768)
    with pytest.raises(p.PreflightError):
        p.effective_context({})


def test_static_canaries_actually_compile_with_fake_only_renderer():
    facts = p.static_canaries(Renderer())
    assert len(facts) == 13
    assert facts == p.static_canaries(Renderer())
    assert {r["arm"] for r in facts} == {"flat", "ast", "ledger"}
    assert all(r["prompt_tokens"] > 0 and r["output_tokens"] > 0 for r in facts)
    assert sum(r["name"] == "replace_group" for r in facts) == 2
    assert sum(r["name"] == "drop_insert" for r in facts) == 2


def test_fixed_stress_padding_count_and_resource_measurement_no_semantic_gate():
    renderer = Renderer()
    short, n, pad = p.stress_prompt(renderer, 4096)
    assert p.STRESS_SYSTEM in short and n == renderer.count(short) and pad is None
    long, n, pad = p.stress_prompt(renderer, 4096, long=True)
    assert 0 <= 4096 - n < pad and n == renderer.count(long)
    limits = p.matched.Limits(1024, 4096)
    rows = [{"name": name, "termination": "eos", "peak_reserved_mib": 9000,
             "tokens": 512 if name == "stress_long" else 5,
             "prompt_tokens": n if name == "stress_long" else 50,
             "padding_step_tokens": pad if name == "stress_long" else None,
             "first_argmax_ms": 20.0, "checks": [0, 20, 22, 24, 26],
             "smoke_shadow_status": "rejected"} for name, _, _ in p.CALLS]
    ok = p.resource_gate(rows, limits)
    assert ok["resource_pass"] and ok["stress_sufficient"] and ok["no_semantic_gate"]
    assert ok["formal_worst_case_seconds"] > 0
    rows[3]["tokens"] = 1
    assert not p.resource_gate(rows, limits)["resource_pass"]
    rows[3]["tokens"] = 512
    rows[1]["peak_reserved_mib"] = p.RESERVED_CAP_MIB + 1
    assert not p.resource_gate(rows, limits)["resource_pass"]
    with pytest.raises(p.PreflightError):
        p.resource_gate(rows[:-1], limits)


def test_slot_context_phase_and_board_gates_are_fail_closed():
    now = s.utc()
    assert s.slot_remaining(now-timedelta(seconds=1), now+timedelta(seconds=900), now) == 720
    with pytest.raises(p.PreflightError):
        s.slot_remaining(now+timedelta(seconds=1), now+timedelta(seconds=900), now)
    assert s.enough_gpu_window(p.LOAD_SECONDS+sum(x[2] for x in p.CALLS)+p.FINALIZATION_SECONDS)
    assert not s.enough_gpu_window(100)
    good = (0, 15, 100, 20480, 55, 20)
    assert s.cold_ok(good) and not s.pressure(good)
    assert not s.cold_ok((0, 16, 100, 20480, 55, 20))
    assert s.pressure((0, 1, 100, 12287, 55, 20)) and s.pressure(None)
    assert s.pressure((0, 1, 100, 15000, 85, 20))
    phases = [{"session": "synthetic", "pid": 1, "number": i, "phase": name, "cap_seconds": s.phase_budget(name)}
              for i, name in enumerate(s.PHASES, 1)]
    assert s.validate_phases(phases, "synthetic", 1)["phase"] == "postfingerprint"
    with pytest.raises(p.PreflightError):
        s.validate_phases(phases[1:], "synthetic", 1)


def test_cpu_ready_recomputes_budget_and_pins_snapshot():
    facts = [{"name": name, "arm": arm, "prompt_tokens": 1000, "output_tokens": 500,
              "prompt_sha256": "1"*64, "raw_sha256": "2"*64} for name, arm in p.STATIC_CANARY_KEYS]
    files = {n: {"sha256": "0"*64, "bytes": 5} for n in p.REQUIRED_CONFIG}
    files.update({n: {"sha256": h, "bytes": 5} for n, h in {**p.EXPECTED_SHARDS, **p.EXPECTED_TOKENIZER}.items()})
    record = {"static_canaries": facts, "limits": {"max_prompt_tokens": 4096, "max_new_tokens": 1024},
              "context_limit": 8192, "cpu_threads": 4, "static_only": True,
              "fingerprint": {"revision": p.EXPECTED_REVISION, "weight_bytes": p.EXPECTED_WEIGHT_BYTES,
                              "files": files, "manifest_sha256": p._json_digest(files)}}
    assert s.cpu_ready_ok(record)
    assert not s.cpu_ready_ok({**record, "limits": {"max_prompt_tokens": 6144, "max_new_tokens": 1024}})
    assert not s.cpu_ready_ok({**record, "context_limit": 4096})


def test_exclusive_atomic_receipt_and_worker_sticky_stop(tmp_path):
    now = s.utc()

    class FakeCuda:
        @staticmethod
        def max_memory_reserved():
            return 0

    class FakeTorch:
        cuda = FakeCuda()

    guard = w.Guard(tmp_path, "fixture", {"slot_end": (now+timedelta(seconds=700)).isoformat(),
                                         "remaining_seconds": 650}, FakeTorch())
    guard.start("warm")
    phase = p.load_json(tmp_path/"phase-001.json")
    assert phase["phase"] == "warm"
    with pytest.raises(p.PreflightError):
        s.write_new(tmp_path/"phase-001.json", {})
    s.write_new(tmp_path/"stop.json", {"session": "fixture", "reason": "dummy"})
    assert guard.cancelled() and guard.cancelled()
    with pytest.raises(p.PreflightError):
        guard.require()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned job only")
def test_owned_job_actual_dummy_pid_membership_and_termination_no_gpu(tmp_path):
    """A controlled CPU sleep process, no actual workload/model allocation."""
    import secrets
    name = "Local\\OpenSkydiveDummyCPU-" + secrets.token_hex(16)
    ready = tmp_path/"ready.json"
    job = s.OwnedJob(name)
    child = None
    try:
        code = ("import json,os,time; from pathlib import Path; "
                "from openskydive.duplex.matched_qwen_preflight_supervise import join_parent_job; "
                "join_parent_job(os.environ['DUMMY_JOB']); "
                "Path(os.environ['DUMMY_READY']).write_text(json.dumps({'pid':os.getpid()}),encoding='utf8'); time.sleep(30)")
        child = subprocess.Popen([sys.executable, "-B", "-c", code], cwd=s.ROOT,
                                 env={**os.environ, "DUMMY_JOB": name, "DUMMY_READY": str(ready)},
                                 creationflags=s.NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        job.add_launcher(child)
        until = time.monotonic() + 5
        while not ready.is_file() and child.poll() is None and time.monotonic() < until:
            time.sleep(.05)
        assert ready.is_file(), "actual dummy Python worker did not join exact parent job"
        pid = json.loads(ready.read_text(encoding="utf-8"))["pid"]
        assert job.contains_pid(pid) and pid != os.getpid()
        job.terminate()
        assert child.wait(timeout=5) != 0
    finally:
        job.close()
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=5)

def test_future_acquisition_source_budget_and_external_manifest_before_model():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, validate_registered_pairing
    from openskydive.duplex.matched_transaction_shadow import InputError

    def metadata(n):
        return [{"episode_id": f"opaque{i}", "turn_id": "one", "caller_id": "fixture", "session_id": "fixture",
                 "epoch": 1, "text": "opaque", "link": None} for i in range(n)]

    for count in (48, 72):
        pairing = pair_source_only(metadata(count))
        assert validate_registered_pairing(pairing, expected_source_manifest_sha256=pairing.source_manifest_sha256,
                                           expected_schedule_sha256=pairing.schedule_sha256) == pairing
        with pytest.raises(InputError):
            validate_registered_pairing(pairing, expected_source_manifest_sha256="0"*64,
                                        expected_schedule_sha256=pairing.schedule_sha256)
    for count in (47, 73):
        pairing = pair_source_only(metadata(count))
        with pytest.raises(InputError):
            validate_registered_pairing(pairing, expected_source_manifest_sha256=pairing.source_manifest_sha256,
                                        expected_schedule_sha256=pairing.schedule_sha256)
