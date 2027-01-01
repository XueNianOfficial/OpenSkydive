"""Private local stdio worker. JSON events only. Never prints speech samples."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from queue import SimpleQueue
import sys
from threading import Thread
from time import perf_counter_ns as now

import numpy as np

from .audio import MODES, run
from .audio_asr import CPU, MODEL, PAD_MS, REVISION, SHA256
from .synth import RMS, WARMUP, make


def fingerprint():
    root = Path(__file__).resolve().parent
    names = ("synth.py", "synth.ps1", "audio.py", "audio_asr.py", "voice_worker.py", "voice_client.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


class Writer:
    def __init__(self):
        self.buffer = SimpleQueue()
        self.thread = Thread(target=self._write, name="speech-json", daemon=True)
        self.thread.start()

    def _write(self):
        out = sys.stdout.buffer
        while (message := self.buffer.get()) is not None:
            message["worker_sent_ns"] = now()
            out.write(json.dumps(message, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode() + b"\n")
            out.flush()

    def send(self, kind, data=None):
        self.buffer.put({"type": kind, "data": data})

    def close(self):
        self.buffer.put(None)
        self.thread.join(10)


def warmup(cpu):
    source = make(dict(voice="Huihui", text=WARMUP))
    try:
        cpu.arm()
        row = run(source, cpu, t0_ns=now(), onset_ms=0, mode="file", paced=False,
                  emit=lambda _: None)
        if row["status"] != "transcribed":
            raise RuntimeError("Offline speech warmup failed")
    finally:
        source.clear()


def serve(cpu, writer):
    started = now()
    warmup(cpu)
    writer.send("ready", dict(
        **cpu.info, warmup_ns=now()-started, model=MODEL, revision=REVISION, weights=SHA256,
        pad_ms=PAD_MS, rms=RMS, platform=platform.system(), python=platform.python_version(),
        numpy=np.__version__, files=fingerprint(),
    ))
    source = previous = None
    prepared = False
    try:
        for line in sys.stdin.buffer:
            cmd = json.loads(line)
            operation = cmd["op"]
            if operation == "close":
                break
            if operation == "prepare" and not prepared:
                if cmd["mode"] not in MODES:
                    raise ValueError("Unknown endpoint")
                item, mode = cmd["item"], cmd["mode"]
                if (set(item) - {"id", "text", "voice", "control"} or
                        not isinstance(item.get("id"), str) or not item["id"]):
                    raise ValueError("Expected a de-identified, unlabelled speech item")
                begin = now()
                reused = source is not None and item == previous
                if not reused:
                    if source is not None:
                        source.clear()
                    source = make(item)
                previous = item
                synthesis_ns = 0 if reused else now()-begin
                retain = cmd["retain"]
                prepared = True
                cpu.arm()
                writer.send("prepared")
            elif operation == "start" and prepared:
                row = run(source, cpu, t0_ns=cmd["t0_ns"], onset_ms=cmd["onset_ms"], mode=mode,
                          paced=cmd["paced"], emit=lambda event: writer.send("event", event))
                row["pcm"] = source.fingerprints()
                row["reused_pcm"] = reused
                prepared = False
                if not retain:
                    source.clear()
                    source = previous = None
                row.update(id=item["id"], voice=item.get("voice"), control=item.get("control"),
                           synthesis_ns=synthesis_ns)
                writer.send("result", row)
            else:
                raise RuntimeError("A prepared source can only be consumed once")
    finally:
        if source is not None:
            source.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.name != "nt":
        raise OSError("The synthesizer requires Windows")
    writer = Writer()
    cpu = None
    try:
        cpu = CPU(args.model_dir)
        serve(cpu, writer)
    except Exception as exc:
        # No prompt, synthesis output or process environment on the error channel.
        writer.send("error", {"type": type(exc).__name__})
        return 1
    finally:
        if cpu is not None:
            cpu.close()
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
