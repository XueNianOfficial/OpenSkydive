"""Actual non-evaluation resource worker; requires owned job + parent go.

No model or GPU activity on import. Only the separately approved supervisor
may launch this child. No dataset/score/desktop access.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

from . import matched_qwen_preflight as p
from . import matched_qwen_preflight_identity as ident
from . import matched_transaction_shadow as matched
from . import transaction_ast as ast
from .matched_transaction_backend import ExistingTokenizerRenderer, ExistingQwenBackend
from .matched_qwen_preflight_supervise import (ROOT, SESSION_ENV, JOB_ENV, join_parent_job,
                                               write_new, read_if, parse_utc, utc,
                                               source_hashes, frozen_head, phase_budget)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _context_dict(config):
    # Only actual relevant context fields, never configuration paths.
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if type(config) is not dict:
        raise p.PreflightError("unverified runtime model text configuration")
    return {k: config.get(k) for k in ("max_position_embeddings", "max_sequence_length",
                                       "max_model_len", "sliding_window") if k in config}


class Guard:
    """Sticky own-worker deadline and cancellation marker, no UI/action."""

    def __init__(self, path, token, go, torch):
        self.path, self.token, self.torch = path, token, torch
        self.deadline_utc = parse_utc(go["slot_end"])
        remaining = go["remaining_seconds"]
        if type(remaining) not in (int, float) or not 0 < remaining <= p.TOTAL_SECONDS:
            raise p.PreflightError("invalid authorized remaining slot")
        self.deadline = monotonic() + remaining
        self.phase_deadline = self.deadline
        self.phase_number = 0
        self.stopped = None
        self.gpu_loaded = False

    def remaining(self):
        return min(self.deadline - monotonic(), (self.deadline_utc - utc()).total_seconds())

    def start(self, name, *, remaining_reserve=0):
        cap = phase_budget(name)
        if cap is None or self.remaining() < cap + remaining_reserve or self.cancelled():
            raise p.PreflightError("insufficient fixed phase window")
        self.phase_number += 1
        self.phase_deadline = min(self.deadline, monotonic() + cap)
        write_new(self.path / f"phase-{self.phase_number:03d}.json",
                  {"session": self.token, "pid": os.getpid(), "number": self.phase_number,
                   "phase": name, "cap_seconds": cap, "utc": utc().isoformat()})

    def cancelled(self):
        if self.stopped is not None:
            return True
        stop = read_if(self.path / "stop.json")
        if stop is not None:
            self.stopped = "parent stop" if stop.get("session") == self.token else "invalid stop receipt"
        elif self.remaining() <= 0 or monotonic() >= self.phase_deadline:
            self.stopped = "hard resource deadline"
        elif self.gpu_loaded:
            if self.torch.cuda.max_memory_reserved() / 2**20 > p.RESERVED_CAP_MIB:
                self.stopped = "allocator reserved cap"
        return self.stopped is not None

    def require(self):
        if self.cancelled():
            raise p.PreflightError(self.stopped)


def _wait_go(path, token, launch):
    deadline = min(monotonic() + p.COLD_WAIT_SECONDS + 10,
                   monotonic() + max(0, (parse_utc(launch["slot_end"]) - utc()).total_seconds()))
    while monotonic() < deadline:
        if read_if(path / "stop.json") is not None:
            raise p.PreflightError("parent stopped before GPU go")
        go = read_if(path / "go.json")
        if go is not None:
            if go.get("session") != token or go.get("pid") != os.getpid() or go.get("slot_end") != launch["slot_end"] or go.get("physical_uuid") != launch["physical_uuid"] or go.get("driver_version") != launch["driver_version"]:
                raise p.PreflightError("invalid exact parent go receipt")
            return go
        sleep(.1)
    raise p.PreflightError("no authorized GPU go before slot/admission deadline")


def _verify_actual_model(qwen, torch, config, renderer):
    runtime = getattr(qwen.net.config, "text_config", None)
    if runtime is None:
        raise p.PreflightError("missing actual model text configuration")
    context = p.effective_context(_context_dict(runtime), getattr(qwen.tok, "model_max_length", None))
    if context != p.effective_context(config, getattr(renderer.tok, "model_max_length", None)):
        raise p.PreflightError("actual runtime context disagrees with static local configuration")
    # The native Qwen greedy decoder consumes the union of these IDs. Check
    # both actual ingredients, not just the union or the absence of a file.
    generation_eos = getattr(getattr(qwen.net, "generation_config", None), "eos_token_id", None)
    generation_ids = ((generation_eos,) if type(generation_eos) is int else
                      tuple(generation_eos) if type(generation_eos) in (tuple, list) else ())
    tokenizer_eos = getattr(qwen.tok, "eos_token_id", None)
    if (torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0
            or qwen.net.training or any(x.requires_grad for x in qwen.net.parameters())
            or next(qwen._head.parameters()).dtype != torch.bfloat16
            or next(qwen._head.parameters()).device.type != "cuda"
            or getattr(runtime, "_attn_implementation", None) != "sdpa"
            or generation_ids != (p.EXPECTED_MODEL_EOS,) or any(type(x) is not int for x in generation_ids)
            or type(tokenizer_eos) is not int or tokenizer_eos != p.EXPECTED_TOKENIZER_EOS
            or qwen._eos_ids != p.EXPECTED_EOS
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("USE_HUB_KERNELS") != "0"):
        raise p.PreflightError("actual Qwen inference configuration mismatch")
    return {"context_limit": context, "dtype": "bfloat16", "attention": "sdpa",
            "training": False, "greedy": True, "single_cuda_device": True,
            "eos": sorted(qwen._eos_ids), "generation_eos": generation_ids[0],
            "tokenizer_eos": tokenizer_eos, "local_only": True, "use_kernels": False}


def _receipt(name, trace, prompt, prompt_count, torch, raw, *, padding=None, smoke=None):
    return {"name": name, "prompt": prompt, "prompt_sha256": trace.prompt_sha256, "prompt_tokens": prompt_count,
            "tokens": trace.returned_tokens, "termination": trace.termination,
            "limit": trace.limit, "cancel_seen": trace.cancel_seen, "checks": list(trace.checks),
            "first_argmax_ms": trace.first_argmax_ms, "elapsed_ms": trace.elapsed_ms,
            "error_type": trace.error_type, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "raw_sha256": _sha(raw), "raw": raw, "padding_step_tokens": padding,
            "smoke_shadow_status": smoke.status if smoke is not None else None,
            "smoke_total_ms": smoke.elapsed_ms if smoke is not None else None,
            "smoke_decode_start_ms": smoke.decode_start_ms if smoke is not None else None,
            "smoke_decode_end_ms": smoke.decode_end_ms if smoke is not None else None,
            "commit_authorized": False, "completed_utc": utc().isoformat()}


def _run_calls(backend, static_renderer, limits, planned, guard, path, token, torch):
    rows = []
    for i, (name, fixed, cap) in enumerate(p.CALLS):
        reserve = sum(x[2] for x in p.CALLS[i+1:]) + p.FINALIZATION_SECONDS
        guard.start(name, remaining_reserve=reserve)
        torch.cuda.reset_peak_memory_stats()
        ntrace = len(backend.traces)
        if name.startswith("smoke_"):
            arm = name.removeprefix("smoke_")
            t = p.smoke_turn()
            smoke = matched.ArmRunner(arm, limits).run(backend, t,
                         current=lambda: ast.CurrentStamp(t.identity, guard.cancelled()))
            if len(backend.traces) != ntrace + 1 or not smoke.model_called:
                write_new(path / f"call-{i+1:02d}-no-decode.json",
                          {"name": name, "attempt": smoke.wire(), "not_semantic_score": True})
                raise p.PreflightError("native or smoke transport did not reach actual model")
            trace = backend.traces[-1]
            raw = smoke.raw
            if raw is None or trace.prompt_sha256 != smoke.prompt_sha256 or trace.returned_tokens != smoke.generated_tokens:
                raise p.PreflightError("smoke transport receipt mismatch")
            row = _receipt(name, trace, smoke.prompt, smoke.prompt_tokens, torch, raw, smoke=smoke)
        else:
            prompt, n, padding = p.stress_prompt(backend, limits.max_prompt_tokens, long=name == "stress_long")
            # Independent static tokenizer and actual model processor must agree.
            if static_renderer.count(prompt) != n:
                raise p.PreflightError("runtime/statically fingerprinted tokenizer count mismatch")
            limit = fixed if fixed is not None else limits.max_new_tokens
            if limit > limits.max_new_tokens:
                raise p.PreflightError("fixed stress limit exceeds selected budget")
            generated = backend.generate(prompt, limit, guard.cancelled)
            if len(backend.traces) != ntrace + 1:
                raise p.PreflightError("resource call trace mismatch")
            row = _receipt(name, backend.traces[-1], prompt, n, torch, generated.raw, padding=padding)
        if any(row.get(k) != v for k, v in planned[i].items()):
            raise p.PreflightError("actual prompt receipt differs from frozen CPU plan")
        rows.append(row)
        write_new(path / f"call-{i+1:02d}.json", {**row, "session": token, "pid": os.getpid(),
                                                 "resource_only_no_semantic_score": True})
        guard.require()
        if row["termination"] not in ("eos", "length") or row["peak_reserved_mib"] > p.RESERVED_CAP_MIB:
            raise p.PreflightError("resource transport/allocator gate failed")
    return rows


def run_worker(run_id):
    token, job = os.environ.get(SESSION_ENV), os.environ.get(JOB_ENV)
    if not token or not job or not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise SystemExit("no valid parent-owned preflight launch")
    base = (ROOT / "artifacts" / "duplex" / "matched_qwen_preflight").resolve()
    path = (base / run_id).resolve(strict=True)
    if path.parent != base or not path.is_dir():
        raise SystemExit("unsafe preflight run path")
    launch = p.load_json(path / "launch.json")
    if launch.get("session") != token or not ident.valid_driver_version(launch.get("driver_version")) or utc() >= parse_utc(launch["slot_end"]):
        raise SystemExit("invalid parent receipt or expired slot")
    # A random session string alone does not prove a direct child. The parent
    # binds its exact Popen handle PID+creation time, we bind our actual OS
    # parent, own process creation and privately hashed runtime before work.
    who = ident.identity(token, os.getppid(), os.getpid(), ident.creation_ticks(), ident.runtime_identity())
    until = monotonic() + 5
    started = None
    while started is None and monotonic() < until:
        started = read_if(path / "started.json")
        if started is None:
            sleep(.05)
    if (not ident.matches_identity(started, who) or launch.get("parent_pid") != who["parent_pid"]
            or launch.get("runtime") != who["runtime"]):
        raise SystemExit("direct parent/child process identity mismatch")
    join_parent_job(job)
    write_new(path / "ready.json", {**who, "job_joined": True, "utc": utc().isoformat()})
    final = {**who, "physical_uuid": launch["physical_uuid"], "driver_version": launch["driver_version"], "resource_pass": False,
             "no_semantic_score": True, "no_action": True, "commit_authorized": False}
    qwen = backend = guard = None
    try:
        frozen_head(ROOT, launch["head"])
        if source_hashes(ROOT) != launch["expected_sources"]:
            raise p.PreflightError("source evidence changed after parent launch")
        model_directory = os.environ.get("OPENSKYDIVE_MODEL_DIR")
        if not model_directory:
            raise p.PreflightError("no authorized local checkpoint")
        fingerprint = p.fingerprint_model(model_directory)
        # Actual preflight CPU-only tokenizer sizing starts only after root
        # launch approval. No CUDA/model load before a valid parent go.
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        from transformers import AutoProcessor, __version__ as transformers_version
        processor = AutoProcessor.from_pretrained(model_directory, local_files_only=True, trust_remote_code=False)
        renderer = ExistingTokenizerRenderer(processor.tokenizer)
        text_config = _context_dict(fingerprint["text_config"])
        context = p.effective_context(text_config, getattr(renderer.tok, "model_max_length", None))
        static = p.static_canaries(renderer)
        limits = p.choose_tiers(max(x["prompt_tokens"] for x in static),
                                max(x["output_tokens"] for x in static), context)
        planned = p.planned_calls(renderer, limits)
        if not p.plan_receipts_valid(planned, limits):
            raise p.PreflightError("fixed CPU planned call receipt mismatch")
        # The fingerprint includes safe basenames/digests; do not publish source
        # absolute path or unfiltered model config.
        clean_fingerprint = {k: v for k, v in fingerprint.items() if k != "text_config"}
        write_new(path / "cpu_ready.json", {"session": token, "pid": os.getpid(), "fingerprint": clean_fingerprint,
                  "text_context_fields": text_config, "tokenizer_context_limit": getattr(renderer.tok, "model_max_length", None),
                  "context_limit": context, "static_canaries": static,
                  "limits": {"max_new_tokens": limits.max_new_tokens, "max_prompt_tokens": limits.max_prompt_tokens},
                  "planned_calls": planned,
                  "python": __import__("platform").python_version(), "torch": torch.__version__,
                  "transformers": transformers_version, "cpu_threads": torch.get_num_threads(),
                  "static_only": True})
        go = _wait_go(path, token, launch)
        guard = Guard(path, token, go, torch)
        guard.start("model_load", remaining_reserve=sum(x[2] for x in p.CALLS) + p.FINALIZATION_SECONDS)
        # Existing frozen Qwen class, local-only native model implementation.
        from ..atlas.semantic import Qwen
        physical = ident.bind_cuda(launch["physical_uuid"], torch.cuda, os.environ.get("CUDA_VISIBLE_DEVICES"))
        torch.cuda.reset_peak_memory_stats()
        qwen = Qwen()
        guard.gpu_loaded = True
        torch.cuda.synchronize()
        guard.require()
        actual = _verify_actual_model(qwen, torch, text_config, renderer)
        actual["physical_uuid"] = physical
        backend = ExistingQwenBackend(qwen)
        actual_static = p.static_canaries(backend)
        if actual_static != static or p.planned_calls(backend, limits) != planned:
            raise p.PreflightError("actual model tokenizer/template static fingerprint mismatch")
        write_new(path / "model_ready.json", {"session": token, "pid": os.getpid(), "actual": actual,
                  "gpu_name": torch.cuda.get_device_name(0), "driver_version": launch["driver_version"],
                  "gpu_backend_cuda": torch.version.cuda, "utc": utc().isoformat(),
                  "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                  "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
        rows = _run_calls(backend, renderer, limits, planned, guard, path, token, torch)
        measured = p.resource_gate(rows, limits, planned)
        ident.bind_cuda(physical, torch.cuda, os.environ.get("CUDA_VISIBLE_DEVICES"))
        guard.start("release", remaining_reserve=30)
        del backend, qwen
        backend = qwen = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        guard.gpu_loaded = False
        guard.require()
        write_new(path / "gpu_released.json", {"session": token, "pid": os.getpid(),
                                               "reserved_mib": torch.cuda.memory_reserved() / 2**20, "physical_uuid": physical,
                                               "driver_version": launch["driver_version"],
                                               "utc": utc().isoformat()})
        guard.start("postfingerprint")
        after = p.fingerprint_model(model_directory)
        if after != fingerprint or source_hashes(ROOT) != launch["expected_sources"]:
            raise p.PreflightError("postflight source/model fingerprint changed")
        guard.require()
        write_new(path / "postflight.json", {"session": token, "pid": os.getpid(), "physical_uuid": physical,
                  "driver_version": launch["driver_version"],
                  "fingerprint": clean_fingerprint, "source_hashes": launch["expected_sources"],
                  "phase_count": guard.phase_number, "utc": utc().isoformat()})
        final.update(measured)
        final["post_fingerprint_match"] = True
        final["calls"] = len(rows)
        return 0 if final["resource_pass"] else 1
    except Exception as exc:
        final["failure_type"] = type(exc).__name__
        final["failure_reason"] = str(exc) if isinstance(exc, p.PreflightError) else "worker exception"
        return 1
    finally:
        # Parent Windows job owns this process. No further GPU calls on failure.
        # Dropping references on normal worker exit releases this own allocation.
        if backend is not None:
            del backend
        if qwen is not None:
            del qwen
        write_new(path / "terminal.json", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    raise SystemExit(run_worker(args.run_id))
