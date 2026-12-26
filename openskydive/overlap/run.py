"""One workload for a fresh process started by openskydive.overlap.launch."""

import argparse
import os
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from threading import Barrier, BrokenBarrierError, get_native_id
from time import perf_counter as now

import torch
from torch.cuda import profiler

from ..atlas.semantic import SYSTEM, Qwen
from ..duplex.nvtx_roles import RoleMarkers
from ..fastdecode.graph import GraphDecoder
from ..navigation import SHARDS, TOKENIZER
from ..paired import ROOT
from ..paired.evidence import digest, load, require, run_path, write
from ..paired.hardware import Board, DeviceSpans
from ..paired.record import save_rgb
from ..paired.run import prepare
from ..relay.desk import render, sample
from ..relay.model import Vision
from . import (
    DOCS,
    MODES,
    NSYS_OPTIONS,
    OBSERVER,
    PROTOCOL,
    SCOPE,
    SEEDS,
    SUITE,
    TEXT,
    order,
)
from .proof import bind_cuda, finished


def ms(seconds):
    return round(1000 * seconds, 6)


def prompt(tok):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TEXT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def check_inputs(manifest):
    require(
        {k: v["sha256"] for k, v in manifest["shards"].items()} == SHARDS
        and all(
            manifest["sha256"].get(k) == v
            for k, v in {**TOKENIZER, "observer.pt": OBSERVER}.items()
        ),
        "unexpected Reader, Qwen or tokenizer",
    )


class NsightMarkers:
    """The Windows injector returns -1 even for nested, exported push/pop ranges.

    Preserve raw return values privately. A -1 provides no depth evidence; the
    import step must check all closed ranges on the actual threads in SQLite.
    Never accept the uninstrumented -2, errors or a change of return convention.
    """

    def __init__(self, nvtx):
        self.nvtx = nvtx
        self.records = []

    def record(self, label, value):
        self.records.append([get_native_id(), label, value])
        if type(value) is not int or value < -1:
            raise RuntimeError("unexpected NVTX backend return")
        if (value == -1) != (self.records[0][2] == -1):
            raise RuntimeError("inconsistent NVTX depth reporting")
        return None if value == -1 else value

    def push(self, label):
        return self.record(label, self.nvtx.range_push(label))

    def pop(self):
        return self.record(None, self.nvtx.range_pop())


class TaggedReplay:
    """Install only on the two completed GraphDecoder graphs after capture."""

    def __init__(self, replay, markers):
        self.submit = replay
        self.markers = markers

    def replay(self):
        with self.markers.role("qwen", graph=True):
            self.submit()


class MeasuredGraph(GraphDecoder):
    """The two captured callables remain GraphDecoder._prefill and ._step."""

    def __init__(self, model, markers):
        super().__init__(model)
        self.markers = markers
        for forward in (self.prefill, self.step):
            forward.graph = TaggedReplay(forward.graph.replay, markers)

    def stage(self, tokens):
        with self.markers.role("qwen"):
            super().stage(tokens)

    def _next(self, i):
        # Only the graph mode exists in this experiment. Keep the host copy
        # outside the graph-only role. Forward's captured branch is unchanged.
        require(self.execution == "graph", "unexpected eager forward")
        token = (self.prefill if i == 0 else self.step)(True)
        with self.markers.role("qwen"):
            value = int(token[0, 0])
        self.ids.append(value)
        return value


class Workers:
    def __init__(self, mode, markers):
        self.mode = mode
        self.markers = markers
        self.vision = Vision()
        self.model = Qwen()
        require(
            not self.model.net.training
            and not any(p.requires_grad for p in self.model.net.parameters())
            and next(self.model._head.parameters()).dtype == torch.bfloat16
            and self.model.net.config.text_config._attn_implementation == "sdpa"
            and self.model._eos_ids == {248044, 248046},
            "wrong frozen language tower",
        )
        self.prompt = prompt(self.model.tok)
        self.inputs = self.model.tok.encode(self.prompt, add_special_tokens=False)
        self.logits = []
        self.tap = None
        self.clocks = [DeviceSpans(self.vision.reader, self.vision.reader)]
        if mode == "graph":
            self.decoder = MeasuredGraph(self.model, markers)
            self.clocks.extend(
                DeviceSpans(m, m) for m in (self.decoder.prefill, self.decoder.step)
            )
            language_stream = self.decoder.stream
        else:
            self.decoder = self.model
            self.clocks.append(DeviceSpans(self.model._lm, self.model._head))
            self.tap = self.model._head.register_forward_hook(self.record)
            language_stream = torch.cuda.default_stream()
        require(self.vision.stream != language_stream, "identical CUDA streams")
        self.language_stream = language_stream

    def record(self, module, args, output):
        self.logits.append(output.detach()[0, -1])

    def close(self):
        for c in self.clocks:
            c.close()
        if self.tap:
            self.tap.remove()

    def reader(self, timer, frames):
        timer.arrive("reader")
        records = []
        for frame in frames:
            start = timer.at()
            with self.markers.role("reader"):
                v = self.vision.see(frame)
            records.append({"start": start, "end": timer.at(), "view": v})
        return records

    def language(self, timer):
        if self.mode == "native":
            require(
                torch.cuda.current_stream() == self.language_stream,
                "unexpected worker stream",
            )
        timer.arrive("qwen")
        checks = []

        def check():
            checks.append(timer.at())
            return False

        start = timer.at()
        with self.markers.role("qwen") if self.mode == "native" else nullcontext():
            raw, n = self.decoder.generate_stream_json(self.prompt, 32, None, check)
        return {
            "start": start,
            "end": timer.at(),
            "checks": checks,
            "raw": raw,
            "tokens": n,
        }

    def finish(self, timer, readings, reply):
        # All tensor materialization and event retrieval happen after capture.
        for item in readings:
            v = item.pop("view")
            item.update(scores=v.scores.tolist(), cells=v.cells.tolist())
        if self.mode == "native":
            reply["ids"] = [int(v.argmax()) for v in self.logits]
            self.logits.clear()
        else:
            reply["ids"] = list(self.decoder.ids)
        events = [c.take(timer.origin) for c in self.clocks]
        return {
            "reader": readings,
            "qwen": reply,
            "reader_cuda": events[0],
            "qwen_cuda": [v for series in events[1:] for v in series],
        }


class Clock:
    def __init__(self):
        self.threads = {}
        self.barrier = Barrier(3, action=self.begin, timeout=30)

    def begin(self):
        self.origin = now()

    def arrive(self, key):
        self.threads[key] = get_native_id()
        self.barrier.wait()

    def at(self):
        return ms(now() - self.origin)


def concurrent(workers, pools, frames, measure, drain):
    timer = Clock()

    def work(fn, *args):
        try:
            return fn(timer, *args)
        except BaseException:
            if not hasattr(timer, "origin"):
                timer.barrier.abort()
            raise

    a = pools[0].submit(work, workers.reader, frames)
    try:
        b = pools[1].submit(work, workers.language)
    except BaseException:
        timer.barrier.abort()
        wait([a])
        raise
    try:
        with measure:
            try:
                timer.arrive("coordinator")
            finally:
                # Never leave the range with outstanding roles, even when a
                # worker fails before/after crossing the barrier.
                wait([a, b])
                drain()
            end = now()
    except BaseException as exc:
        timer.barrier.abort()
        wait([a, b])
        if isinstance(exc, BrokenBarrierError):
            for future in (a, b):
                if future.exception() is not None and not isinstance(
                    future.exception(), BrokenBarrierError
                ):
                    future.result()
        raise
    require(len(set(timer.threads.values())) == 3, "overlapping thread identities")
    return timer, end, a.result(), b.result()


def collect(name, mode, traced):
    for file, h in DOCS.items():
        require(digest(ROOT / "research" / file) == h, "protocol changed")
    items = order(mode, traced)
    folder = prepare(name, SUITE, items, scope=SCOPE, order_seed=SEEDS.start)
    check_inputs(load(folder / "manifest.json"))
    logs = run_path("trace-raw-" + name)
    launch = load(logs / "launcher.json")
    require((launch["version"] is not None) == traced, "launcher mismatch")
    require(launch["mode"] == mode and launch["traced"] is traced, "wrong workload")
    physical = bind_cuda(launch, torch.cuda)
    frames = [render(sample(seed))[0] for seed in SEEDS]
    keys = [save_rgb(folder, frame) for frame in frames]
    backend = NsightMarkers(torch.cuda.nvtx) if traced else None
    marks = RoleMarkers(backend.push, backend.pop) if traced else RoleMarkers()
    with Board() as board:
        t0 = now()
        workers = Workers(mode, marks)
        torch.cuda.synchronize()
        try:
            require(torch.cuda.current_device() == 0, "unexpected CUDA ordinal")
            write(
                logs / "process.json",
                {
                    "pid": os.getpid(),
                    "device": torch.cuda.current_device(),
                    "uuid": physical,
                },
            )
            write(
                folder / "startup.json",
                {
                    "protocol": PROTOCOL,
                    "docs": DOCS,
                    "mode": mode,
                    "trace_requested": traced,
                    "collector": {
                        p.name: digest(p)
                        for p in (ROOT / "openskydive" / "overlap").glob("*.py")
                        if p.name
                        in (
                            "__init__.py",
                            "run.py",
                            "launch.py",
                            "supervise.py",
                            "proof.py",
                            "disclosure.py",
                        )
                    },
                    "nsys_version": launch["version"],
                    "options": list(NSYS_OPTIONS) if traced else [],
                    "load_ms": ms(now() - t0),
                    "rgb": keys,
                    "prompt": workers.prompt,
                    "input_ids": workers.inputs,
                    "graph": getattr(workers.decoder, "startup", None),
                    "dtype": "bfloat16",
                    "attention": "sdpa",
                },
            )
            identities = None
            with ThreadPoolExecutor(1) as visual, ThreadPoolExecutor(1) as language:
                for item in items:
                    board.check()
                    phase = item["phase"]
                    timed = phase == "measure"
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    with profiler.profile() if timed and traced else nullcontext():
                        timer, end, readings, reply = concurrent(
                            workers,
                            (visual, language),
                            frames,
                            marks.measure() if timed else nullcontext(),
                            torch.cuda.synchronize,
                        )
                    if identities is None:
                        identities = timer.threads
                    require(identities == timer.threads, "worker replaced")
                    require(
                        marks.balanced_window == (timed and traced), "marker lifecycle"
                    )
                    peak = round(torch.cuda.max_memory_allocated() / 2**20, 3)
                    row = {
                        **item,
                        **workers.finish(timer, readings, reply),
                        "drained_ms": ms(end - timer.origin),
                        "board": board.during(timer.origin, end),
                        "peak_alloc_mib": peak,
                        "marked": marks.balanced_window,
                        "same_threads": True,
                    }
                    write(folder / (phase + ".json"), row)
                    print(
                        name,
                        mode,
                        phase,
                        row["drained_ms"],
                        reply["raw"],
                        reply["ids"],
                        flush=True,
                    )
        finally:
            workers.close()
            if backend is not None:
                write(logs / "nvtx.json", backend.records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("mode", choices=MODES)
    p.add_argument("--traced-process", action="store_true")
    args = p.parse_args()
    try:
        collect(args.id, args.mode, args.traced_process)
        write(
            run_path("trace-raw-" + args.id) / "finished.json",
            finished(run_path(args.id)),
        )
    except Exception:
        if args.traced_process:
            with (run_path("trace-raw-" + args.id) / "error.log").open(
                "x", encoding="utf8"
            ) as log:
                traceback.print_exc(file=log)
        raise
