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
from openskydive.duplex import matched_qwen_preflight_identity as ident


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
    _write(root, "config.json", {"architectures":["Qwen3_5ForConditionalGeneration"],
                                   "text_config":{"max_position_embeddings":65536,"eos_token_id":248044}})
    _write(root, "tokenizer_config.json", {"model_max_length": 65536})
    _write(root, "tokenizer.json", {"opaque": "fixture"})
    _write(root, "chat_template.jinja", b"synthetic template")
    return p.SnapshotSpec("fixture-revision", 100, {a: p.digest(root / a), b: p.digest(root / b)},
                          {n: p.digest(root / n) for n in ("tokenizer.json", "chat_template.jinja")})


def test_local_fingerprint_fake_bytes_and_custom_code_extra_or_mismatch(tmp_path):
    spec = fake_snapshot(tmp_path)
    out = p.fingerprint_model(tmp_path, spec=spec)
    assert out["weight_bytes"] == 100 and len(out["files"]) == 7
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
    _, rows = _old_acceptable_resource_rows()
    rows[3].update({"prompt": long, "prompt_sha256": hashlib.sha256(long.encode()).hexdigest(),
                    "prompt_tokens": n, "padding_step_tokens": pad})
    ok = p.resource_gate(rows, limits)
    assert ok["resource_pass"] and ok["stress_sufficient"] and ok["no_semantic_gate"]
    assert ok["formal_worst_case_seconds"] > 0
    rows[3]["tokens"] = 1
    old_checks = rows[3]["checks"]
    rows[3]["checks"] = old_checks[:3]
    assert not p.resource_gate(rows, limits)["resource_pass"]
    rows[3]["tokens"] = 512
    rows[3]["checks"] = old_checks
    rows[1]["peak_reserved_mib"] = p.RESERVED_CAP_MIB + 1
    with pytest.raises(p.PreflightError):
        p.resource_gate(rows, limits)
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
    phases = [{"session": "synthetic", "pid": 1, "number": i, "phase": name, "cap_seconds": s.phase_budget(name), "utc": (now+timedelta(seconds=i)).isoformat()}
              for i, name in enumerate(s.PHASES, 1)]
    assert s.validate_phases(phases, "synthetic", 1)["phase"] == "postfingerprint"
    with pytest.raises(p.PreflightError):
        s.validate_phases(phases[1:], "synthetic", 1)


def test_cpu_ready_recomputes_budget_and_pins_snapshot():
    facts = [{"name": name, "arm": arm, "prompt_tokens": 1000, "output_tokens": 500,
              "prompt_sha256": "1"*64, "raw_sha256": "2"*64} for name, arm in p.STATIC_CANARY_KEYS]
    files = {n: {"sha256": "0"*64, "bytes": 5} for n in p.REQUIRED_CONFIG}
    files.update({n: {"sha256": h, "bytes": 5} for n, h in {**p.EXPECTED_SHARDS, **p.EXPECTED_TOKENIZER}.items()})
    _, rows = _old_acceptable_resource_rows()
    planned = [{k: r[k] for k in ("name", "limit", "prompt_tokens", "prompt_sha256", "padding_step_tokens")} for r in rows]
    record = {"static_canaries": facts, "planned_calls": planned, "limits": {"max_prompt_tokens": 4096, "max_new_tokens": 1024},
              "context_limit": 8192, "text_context_fields":{"max_position_embeddings":8192}, "tokenizer_context_limit":8192,
              "cpu_threads": 4, "static_only": True,
              "fingerprint": {"revision": p.EXPECTED_REVISION, "weight_bytes": p.EXPECTED_WEIGHT_BYTES,
                              "files": files, "manifest_sha256": p._json_digest(files),
                              "generation_config_source": p.GENERATION_CONFIG_SOURCE,
                              "model_config_eos": p.EXPECTED_MODEL_EOS}}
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
        binary, env = ident.direct_interpreter({**os.environ, "DUMMY_JOB": name, "DUMMY_READY": str(ready)})
        child = subprocess.Popen([binary, "-B", "-c", code], cwd=s.ROOT,
                                 env=env,
                                 creationflags=s.NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        job.add_launcher(child)
        until = time.monotonic() + 5
        while not ready.is_file() and child.poll() is None and time.monotonic() < until:
            time.sleep(.05)
        assert ready.is_file(), "actual dummy Python worker did not join exact parent job"
        pid = json.loads(ready.read_text(encoding="utf-8"))["pid"]
        assert job.contains_pid(pid) and pid != os.getpid() and pid == child.pid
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

def _old_acceptable_resource_rows():
    limits = p.matched.Limits(1024, 4096)
    rows = []
    for name, fixed, _ in p.CALLS:
        n = 512 if name == "stress_long" else 5
        checks = [0.0, 20.0] + [22.0+2*i for i in range(n)]
        elapsed = checks[-1]+1
        prompt, raw = "opaque " + name, "synthetic transport text"
        rows.append({"name": name, "termination": "eos", "peak_reserved_mib": 9000,
                     "peak_allocated_mib": 8000, "tokens": n, "prompt": prompt,
                     "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                     "raw": raw, "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                     "prompt_tokens": 4090 if name == "stress_long" else 50,
                     "padding_step_tokens": 20 if name == "stress_long" else None,
                     "first_argmax_ms": 20.0, "checks": checks,
                     "smoke_shadow_status": "rejected" if name.startswith("smoke_") else None,
                     "smoke_total_ms": elapsed+2 if name.startswith("smoke_") else None,
                     "smoke_decode_start_ms": 1.0 if name.startswith("smoke_") else None,
                     "smoke_decode_end_ms": elapsed+1 if name.startswith("smoke_") else None,
                     "cancel_seen": False, "error_type": None,
                     "limit": fixed if fixed is not None else limits.max_new_tokens, "elapsed_ms": elapsed})
    return limits, rows


@pytest.mark.parametrize("change", [
    {"cancel_seen": True}, {"tokens": 99999}, {"peak_reserved_mib": -3},
    {"peak_allocated_mib": 999999}, {"checks": [0, 20, 22]},
    {"prompt_tokens": 999999}, {"limit": 999999},
])
def test_independent_resource_receipt_cannot_self_claim_pass(change):
    limits, rows = _old_acceptable_resource_rows()
    rows[1].update(change)
    try:
        out = p.resource_gate(rows, limits)
    except p.PreflightError:
        return
    assert not out["resource_pass"]


def test_nonfinite_board_telemetry_is_pressure():
    assert s.pressure((0, 1, 100, float("nan"), float("nan"), 20))


def test_bad_sample_cannot_be_hidden_by_next_healthy_board_sample():
    gate = s.ContinuousBoardGate()
    gate.begin_cold()
    samples = [(i,1,100,21000,55,20) for i in range(31)]
    gate.consume(samples, 30.1)
    gate.begin_active()
    samples += [(30.1,100,20000,11000,87,90), (30.2,1,100,21000,55,20)]
    with pytest.raises(p.PreflightError, match="pressure"):
        gate.consume(samples, 30.3)


def test_phase_boolean_sequence_number_rejects():
    row = {"session": "fixture", "pid": 123, "number": True, "phase": "model_load", "cap_seconds": 120, "utc": s.utc().isoformat()}
    with pytest.raises(p.PreflightError):
        s.validate_phases([row], "fixture", 123)


@pytest.mark.skipif(os.name != "nt", reason="Windows direct CPython proof")
def test_windows_actual_child_pid_matches_process_handle_direct():
    binary, env = ident.direct_interpreter(os.environ)
    proc = subprocess.Popen([binary, "-B", "-c", "import os; print(os.getpid())"], env=env,
                            cwd=s.ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=s.NO_WINDOW)
    out, err = proc.communicate(timeout=5)
    assert proc.returncode == 0 and not err and int(out.strip()) == proc.pid

def test_physical_uuid_mask_and_runtime_device_bind_without_smi():
    card = "GPU-11111111-2222-3333-4444-555555555555"
    other = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    assert ident.parse_physical_inventory("0, " + card, None) == card
    assert ident.parse_physical_inventory("0, " + card, card) == card
    for text, mask in [("0, " + card, "0"), ("0, " + card, other),
                       ("0, " + card + "\n1, " + other, None), ("1, " + card, None)]:
        with pytest.raises(p.PreflightError):
            ident.parse_physical_inventory(text, mask)

    class Cuda:
        def __init__(self, value):
            self.value = value
        def device_count(self):
            return 1
        def current_device(self):
            return 0
        def get_device_properties(self, i):
            assert i == 0
            return type("Props", (), {"uuid": self.value})()

    assert ident.bind_cuda(card, Cuda(card.removeprefix("GPU-")), card) == card
    with pytest.raises(p.PreflightError):
        ident.bind_cuda(card, Cuda(other), card)
    with pytest.raises(p.PreflightError):
        ident.bind_cuda(card, Cuda(card), "0")


def test_continuous_board_cold_reset_staleness_and_fresh_release_gate():
    gate = s.ContinuousBoardGate()
    gate.begin_cold()
    samples = [(i,1,100,22000,55,20) for i in range(16)]
    samples += [(16,25,100,22000,55,20)] + [(i,1,100,22000,55,20) for i in range(17,32)]
    gate.consume(samples, 31.1)
    assert not gate.cold_ready()  # busy sample resets despite later healthy sample
    samples += [(i,1,100,22000,55,20) for i in range(32,48)]
    gate.consume(samples, 47.1)
    assert gate.cold_ready()
    gate.begin_active()
    samples += [(48,70,12000,13000,60,100), (49,10,500,21500,60,40)]
    gate.consume(samples, 49.1)
    assert not gate.release_verified(49.1)  # no sample later than release observation
    samples += [(49.2,1,500,21500,55,20)]
    gate.consume(samples, 49.3)
    assert gate.release_verified(49.1)
    for bad, now in [((53,1,500,21500,55,20),53.1), ((49.1,1,500,21500,55,20),49.3),
                     ((49.4,1,500,float("inf"),55,20),49.5)]:
        g = s.ContinuousBoardGate()
        g.consume([(49.2,1,500,21500,55,20)],49.3)
        with pytest.raises(p.PreflightError):
            g.consume([(49.2,1,500,21500,55,20),bad],now)
    with pytest.raises(p.PreflightError):
        gate.consume(samples, 53)


def terminal_fixture():
    limits, rows = _old_acceptable_resource_rows()
    token, runtime, card = "a"*48, "b"*64, "GPU-11111111-2222-3333-4444-555555555555"
    who = ident.identity(token, 111, 222, 333, runtime)
    start = s.utc()
    launch = {"session": token, "parent_pid": 111, "runtime": runtime, "physical_uuid": card, "driver_version": "591.59",
              "expected_sources": {"synthetic": "abc"}, "slot_start": start.isoformat(),
              "slot_end": (start+timedelta(minutes=12)).isoformat()}
    started, ready = dict(who), {**who, "job_joined": True}
    facts = [{"name": name, "arm": arm, "prompt_tokens": 1000, "output_tokens": 500,
              "prompt_sha256": "1"*64, "raw_sha256": "2"*64} for name,arm in p.STATIC_CANARY_KEYS]
    files = {n: {"sha256": "0"*64, "bytes": 5} for n in p.REQUIRED_CONFIG}
    files.update({n: {"sha256": h, "bytes": 5} for n,h in {**p.EXPECTED_SHARDS, **p.EXPECTED_TOKENIZER}.items()})
    planned = [{k:r[k] for k in ("name","limit","prompt_tokens","prompt_sha256","padding_step_tokens")} for r in rows]
    cpu = {"session": token, "pid":222, "static_canaries":facts, "planned_calls":planned,
           "context_limit":8192, "text_context_fields":{"max_position_embeddings":8192}, "tokenizer_context_limit":8192,
           "cpu_threads":4, "static_only":True,
           "limits":{"max_prompt_tokens":4096,"max_new_tokens":1024},
           "fingerprint":{"revision":p.EXPECTED_REVISION,"weight_bytes":p.EXPECTED_WEIGHT_BYTES,
                          "files":files,"manifest_sha256":p._json_digest(files),
                          "generation_config_source":p.GENERATION_CONFIG_SOURCE,
                          "model_config_eos":p.EXPECTED_MODEL_EOS}}
    model = {"session":token,"pid":222,"peak_reserved_mib":9000,"peak_allocated_mib":8000,
             "utc":(start+timedelta(seconds=1.5)).isoformat(), "driver_version": "591.59", "gpu_backend_cuda": "12.8",
             "actual":{"context_limit":8192,"dtype":"bfloat16","attention":"sdpa","training":False,
                       "greedy":True,"single_cuda_device":True,"eos":[248044,248046],
                       "generation_eos":248044,"tokenizer_eos":248046,"local_only":True,
                       "use_kernels":False,"physical_uuid":card}}
    phases = [{"session":token,"pid":222,"number":i,"phase":name,"cap_seconds":s.phase_budget(name),
               "utc":(start+timedelta(seconds=i)).isoformat()} for i,name in enumerate(s.PHASES,1)]
    calls = [{**r,"session":token,"pid":222,"resource_only_no_semantic_score":True,"commit_authorized":False,
              "completed_utc":(start+timedelta(seconds=i+2.5)).isoformat()} for i,r in enumerate(rows)]
    released = {"session":token,"pid":222,"physical_uuid":card,"reserved_mib":0,"driver_version":"591.59",
                "utc":(start+timedelta(seconds=9.5)).isoformat()}
    post = {"session":token,"pid":222,"physical_uuid":card,"driver_version":"591.59","fingerprint":cpu["fingerprint"],
            "source_hashes":launch["expected_sources"],"phase_count":len(phases),
            "utc":(start+timedelta(seconds=10.5)).isoformat()}
    measured = p.resource_gate(calls, limits, planned)
    terminal = {**who,**measured,"physical_uuid":card,"driver_version":"591.59","post_fingerprint_match":True,"calls":len(calls),
                "no_semantic_score":True,"no_action":True,"commit_authorized":False}
    exited = {**who,"status":0}
    return [launch,started,ready,cpu,model,phases,calls,released,post,terminal,exited,True]


def test_parent_independently_recomputes_complete_terminal_not_claimed_pass():
    from copy import deepcopy
    args = terminal_fixture()
    assert s.validate_terminal_evidence(*args)["resource_pass"]
    variants = [
        (5, []), (6, []), (11, False), (7, {**args[7], "reserved_mib": 999999}),
        (8, {**args[8], "source_hashes": {}}), (10, {**args[10], "created": 334}),
        (9, {**args[9], "formal_worst_case_seconds": 0.0}),
        (4, {**args[4], "actual": {**args[4]["actual"], "physical_uuid": "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"}}),
    ]
    for i, changed in variants:
        test = deepcopy(args)
        test[i] = changed
        with pytest.raises(p.PreflightError):
            s.validate_terminal_evidence(*test)
    test = deepcopy(args)
    test[6][1]["prompt"] += " forged"
    test[6][1]["prompt_sha256"] = hashlib.sha256(test[6][1]["prompt"].encode()).hexdigest()
    with pytest.raises(p.PreflightError):
        s.validate_terminal_evidence(*test)
    test = deepcopy(args)
    test[6][1]["checks"] = list(reversed(test[6][1]["checks"]))
    with pytest.raises(p.PreflightError):
        s.validate_terminal_evidence(*test)


@pytest.mark.skipif(os.name != "nt", reason="actual direct Python identity, no GPU")
def test_direct_base_parent_child_creation_runtime_match():
    binary, env = ident.direct_interpreter(os.environ)
    code = ("import os,json; from openskydive.duplex.matched_qwen_preflight_identity import creation_ticks,runtime_identity; "
            "print(json.dumps({'pid':os.getpid(),'parent':os.getppid(),'created':creation_ticks(),'runtime':runtime_identity()}))")
    proc = subprocess.Popen([binary,"-B","-c",code],cwd=s.ROOT,env=env,stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,creationflags=s.NO_WINDOW)
    created = ident.creation_ticks(proc)
    out, err = proc.communicate(timeout=5)
    got=json.loads(out)
    assert proc.returncode==0 and not err
    assert got=={"pid":proc.pid,"parent":os.getpid(),"created":created,"runtime":ident.runtime_identity()}

def test_parent_recomputes_complete_resource_insufficiency_as_negative_not_pass():
    args = terminal_fixture()
    long = args[6][3]
    long["tokens"] = 1
    long["checks"] = long["checks"][:3]
    limits = p.matched.Limits(1024,4096)
    expected = p.resource_gate(args[6], limits, args[3]["planned_calls"])
    assert expected["resource_pass"] is False
    args[9].update(expected)
    args[10]["status"] = 1
    assert s.validate_terminal_evidence(*args) == expected

@pytest.mark.parametrize("escaped_name", ["model.safetensors.index.json", "config.json"])
def test_snapshot_paths_are_all_admitted_before_any_json_or_hash_read(tmp_path, monkeypatch, escaped_name):
    inside = tmp_path / "snapshot"
    inside.mkdir()
    spec = fake_snapshot(inside)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    real_resolve = Path.resolve
    admitted_root = real_resolve(inside, strict=True)
    escaped_path = real_resolve(outside, strict=True)

    def resolve(self, *args, **kwargs):
        if self.name == escaped_name and self.parent == admitted_root:
            return escaped_path
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    json_read, hash_read = p.load_json, p.digest
    reads = []

    def record_json(path):
        reads.append(("json", Path(path).name))
        return json_read(path)

    def record_hash(path):
        reads.append(("hash", Path(path).name))
        return hash_read(path)

    monkeypatch.setattr(p, "load_json", record_json)
    monkeypatch.setattr(p, "digest", record_hash)
    with pytest.raises(p.PreflightError, match="outside snapshot"):
        p.fingerprint_model(inside, spec=spec)
    assert reads == []  # any escaped selected path fails before any data content read


def test_physical_inventory_query_independently_captures_driver_version_mock(monkeypatch):
    card = "GPU-11111111-2222-3333-4444-555555555555"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def query(argv, **kwargs):
        calls.append(argv)
        if "--query-gpu=index,uuid,driver_version" in argv:
            return f"0, {card}, 591.59\n"
        return f"0, {card}\n"

    monkeypatch.setattr(ident.subprocess, "check_output", query)
    assert ident.physical_device() == {"physical_uuid": card, "driver_version": "591.59"}
    assert calls == [["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader,nounits"]]

def test_model_content_reads_use_admitted_resolved_path_not_original_alias(tmp_path, monkeypatch):
    inside = tmp_path / "snapshot"
    inside.mkdir()
    spec = fake_snapshot(inside)
    original = inside / "config.json"
    alias_target = inside / "opaque_config_copy"
    alias_target.write_bytes(original.read_bytes())
    real_resolve = Path.resolve
    admitted_root = real_resolve(inside, strict=True)
    target = real_resolve(alias_target, strict=True)

    def resolve(self, *args, **kwargs):
        if self.name == "config.json" and self.parent == admitted_root:
            return target
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    original_json, original_digest = p.load_json, p.digest
    reads = []

    def read_json(path):
        reads.append(("json", Path(path)))
        return original_json(path)

    def read_digest(path):
        reads.append(("hash", Path(path)))
        return original_digest(path)

    monkeypatch.setattr(p, "load_json", read_json)
    monkeypatch.setattr(p, "digest", read_digest)
    out = p.fingerprint_model(inside, spec=spec)
    assert out["text_config"]["max_position_embeddings"] == 65536
    assert ("hash", target) in reads and reads.count(("json", target)) == 1
    assert not any(path == admitted_root/"config.json" for _, path in reads)


def test_physical_driver_missing_invalid_or_conflicting_record_fails_closed():
    card = "GPU-11111111-2222-3333-4444-555555555555"
    assert ident.parse_physical_snapshot(f"0, {card}, 591.59", card) == {
        "physical_uuid": card, "driver_version": "591.59"}
    for text, mask in [
        (f"0, {card}", None),
        (f"0, {card}, N/A", None),
        (f"0, {card}, driver unknown", None),
        (f"0, {card}, 591.59\n1, {card}, 591.59", None),
        (f"0, {card}, 591.59", "0"),
    ]:
        with pytest.raises(p.PreflightError):
            ident.parse_physical_snapshot(text, mask)


def test_parent_driver_and_toolkit_distinct_and_consistent_receipts():
    from copy import deepcopy
    args = terminal_fixture()
    assert args[0]["driver_version"] == "591.59" and args[4]["gpu_backend_cuda"] == "12.8"
    assert s.validate_terminal_evidence(*args)["resource_pass"]
    for index, field, value in [
        (0, "driver_version", "N/A"),
        (4, "driver_version", "590.0"),
        (4, "gpu_backend_cuda", ""),
        (7, "driver_version", "590.0"),
        (8, "driver_version", "590.0"),
        (9, "driver_version", "590.0"),
    ]:
        bad = deepcopy(args)
        bad[index][field] = value
        with pytest.raises(p.PreflightError):
            s.validate_terminal_evidence(*bad)
    bad = deepcopy(args)
    del bad[0]["driver_version"]
    with pytest.raises(p.PreflightError):
        s.validate_terminal_evidence(*bad)


def test_worker_go_driver_must_match_parent_inventory_before_any_cuda(tmp_path):
    card = "GPU-11111111-2222-3333-4444-555555555555"
    end = (s.utc()+timedelta(seconds=30)).isoformat()
    launch = {"slot_end": end, "physical_uuid": card, "driver_version": "591.59"}
    s.write_new(tmp_path/"go.json", {"session":"synthetic","pid":os.getpid(),
          "slot_end":end,"physical_uuid":card,"driver_version":"590.0","remaining_seconds":20})
    with pytest.raises(p.PreflightError, match="parent go"):
        w._wait_go(tmp_path, "synthetic", launch)


# The official pinned checkpoint has no separate generation_config.json.
# These controls use only synthetic file bytes/runtime objects.
def test_official_generation_config_absent_snapshot_is_valid(tmp_path):
    spec = fake_snapshot(tmp_path)
    (tmp_path / "generation_config.json").unlink(missing_ok=True)
    _write(tmp_path, "config.json", {"architectures": ["Qwen3_5ForConditionalGeneration"],
           "text_config": {"max_position_embeddings": 65536, "eos_token_id": 248044}})
    result = p.fingerprint_model(tmp_path, spec=spec)
    assert "generation_config.json" not in result["files"]
    assert result["model_config_eos"] == 248044
    assert result["generation_config_source"] == "model_config_default"


def test_official_generation_config_extra_override_is_rejected(tmp_path):
    spec = fake_snapshot(tmp_path)
    _write(tmp_path, "generation_config.json", {"eos_token_id": 9})
    with pytest.raises(p.PreflightError, match="unpublished generation configuration"):
        p.fingerprint_model(tmp_path, spec=spec)


def test_official_generation_config_wrong_model_default_is_rejected(tmp_path):
    spec = fake_snapshot(tmp_path)
    _write(tmp_path, "config.json", {"architectures": ["Qwen3_5ForConditionalGeneration"],
           "text_config": {"max_position_embeddings": 65536, "eos_token_id": 248046}})
    with pytest.raises(p.PreflightError, match="model configuration EOS mismatch"):
        p.fingerprint_model(tmp_path, spec=spec)


def test_official_generation_config_missing_core_name_is_reported(tmp_path):
    spec = fake_snapshot(tmp_path)
    (tmp_path / "config.json").unlink()
    with pytest.raises(p.PreflightError, match=r"required local model artifacts missing: config\.json"):
        p.fingerprint_model(tmp_path, spec=spec)


def test_official_generation_config_parent_rejects_extra_rehashed_override():
    record = terminal_fixture()[3]
    fp = record["fingerprint"]
    fp["files"]["generation_config.json"] = {"sha256": "4"*64, "bytes": 12}
    fp["manifest_sha256"] = p._json_digest(fp["files"])
    assert not s.cpu_ready_ok(record)


def _fake_model_eos(generation_eos, tokenizer_eos, union):
    from types import SimpleNamespace as NS
    text = NS(_attn_implementation="sdpa", to_dict=lambda: {"max_position_embeddings": 65536})
    param = NS(requires_grad=False, dtype="bf16", device=NS(type="cuda"))
    tok = NS(eos_token_id=tokenizer_eos, model_max_length=65536)
    qwen = NS(net=NS(config=NS(text_config=text), training=False, parameters=lambda: iter([param]),
                     generation_config=NS(eos_token_id=generation_eos)),
              _head=NS(parameters=lambda: iter([param])), tok=tok, _eos_ids=union)
    torch = NS(bfloat16="bf16", cuda=NS(device_count=lambda: 1, current_device=lambda: 0))
    renderer = NS(tok=tok)
    return qwen, torch, {"max_position_embeddings": 65536}, renderer


def test_official_generation_config_actual_default_wrong_even_if_union_claim_correct(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    for generation, tokenizer, union in [(248046, 248046, {248044,248046}),
            (None, 248046, {248044,248046}), (248044, 248044, {248044,248046}),
            (248044, 248046, {248044,248046,9})]:
        with pytest.raises(p.PreflightError, match="actual Qwen.*configuration mismatch"):
            w._verify_actual_model(*_fake_model_eos(generation, tokenizer, union))



def test_official_generation_config_case_and_directory_override_rejected_before_reads(tmp_path, monkeypatch):
    spec = fake_snapshot(tmp_path)
    seen = []
    monkeypatch.setattr(p, "load_json", lambda *args: seen.append("json"))
    monkeypatch.setattr(p, "digest", lambda *args: seen.append("hash"))
    (tmp_path / "GENERATION_CONFIG.JSON").mkdir()
    with pytest.raises(p.PreflightError, match="unpublished generation configuration"):
        p.fingerprint_model(tmp_path, spec=spec)
    assert seen == []


def test_official_generation_config_valid_runtime_and_parent_distinguish_eos_sources(monkeypatch):
    from copy import deepcopy
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    for generation in (248044, [248044], (248044,)):
        actual = w._verify_actual_model(*_fake_model_eos(generation, 248046, {248044,248046}))
        assert actual["generation_eos"] == 248044 and actual["tokenizer_eos"] == 248046
        assert actual["eos"] == [248044,248046]
    for generation in ([], [248044,248044], [248044.0], {248044}):
        with pytest.raises(p.PreflightError, match="actual Qwen.*configuration mismatch"):
            w._verify_actual_model(*_fake_model_eos(generation, 248046, {248044,248046}))
    args = terminal_fixture()
    assert s.validate_terminal_evidence(*args)["resource_pass"]
    for field, value in [("generation_eos", 248046), ("tokenizer_eos", 248044), ("eos", [248044])]:
        bad = deepcopy(args)
        bad[4]["actual"][field] = value
        with pytest.raises(p.PreflightError, match="actual loaded model receipt mismatch"):
            s.validate_terminal_evidence(*bad)
    for field, value in [("generation_config_source", "external_override"), ("model_config_eos", 248046)]:
        bad = deepcopy(args)
        bad[3]["fingerprint"][field] = value
        assert not s.cpu_ready_ok(bad[3])
    for field in ("generation_config_source", "model_config_eos"):
        bad = deepcopy(args)
        del bad[3]["fingerprint"][field]
        assert not s.cpu_ready_ok(bad[3])


def test_official_generation_config_missing_or_conflicting_model_eos_rejected(tmp_path):
    spec = fake_snapshot(tmp_path)
    for cfg in ({}, {"text_config":{"eos_token_id":248044.0}},
                {"text_config":{"eos_token_id":248044}, "eos_token_id":248046}):
        _write(tmp_path, "config.json", {"architectures":["Qwen3_5ForConditionalGeneration"], **cfg})
        with pytest.raises(p.PreflightError, match="model configuration EOS mismatch"):
            p.fingerprint_model(tmp_path, spec=spec)
