"""Non-blocking speech events in the controller process. No audio dependency here."""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Event, Thread
from time import perf_counter_ns as now

BASE = Path(__file__).resolve().parents[2]
M = 1_000_000


def _stamp_result(row, messages):
    if len(row["events"]) != len(messages):
        raise ValueError("Missing speech events")
    t0 = row["t0_ns"]
    for order, (event, observed) in enumerate(zip(row["events"], messages, strict=True)):
        if (event["order"] != order or any(observed[k] != v for k, v in event.items())
                or not event["computed_ns"] <= event["available_ns"] <=
                observed["worker_sent_ns"] <= observed["received_ns"]):
            raise ValueError("Reordered or noncausal speech event")
        event.update(observed)
        event["received_ms"] = (observed["received_ns"] - t0) / M if row["paced"] else None
    index = row["events"]
    for record in [row, *row["segments"]]:
        for key in ("first_text", "final", "first_nonempty_final"):
            if record.get(key) is not None:
                record[key] = index[record[key]["order"]]
        for key in ("vad", "endpoint"):
            record[key+"_received_ns"] = next(
                (x["received_ns"] for x in index if x["kind"] == key
                 and x["segment"] == record.get("segment", 0)), None)
    return row


class VoiceClient:
    """Create once per process. prepare() and get_last() block. next_event() never waits."""
    def __init__(self, engine_python, model_dir, *, timeout=120):
        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        cmd = [Path(engine_python).resolve(strict=True), "-u", "-m",
               "openskydive.speech_intent.voice_worker", "--model-dir",
               Path(model_dir).resolve(strict=True)]
        self.timeout = timeout
        self._closed = False
        self._done = Event()
        self._prepared = False
        self._running = False
        self._other = SimpleQueue()
        self._events = SimpleQueue()
        self._records = []
        self._last = None
        self._process = subprocess.Popen(
            cmd, cwd=BASE, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._reader = Thread(target=self._read, name="speech-events", daemon=True)
        self._reader.start()
        try:
            self.info = self._expect("ready", timeout)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def done(self):
        """True once the complete source and its decode queue have been drained."""
        return self._done.is_set()

    def _read(self):
        try:
            for line in self._process.stdout:
                message = json.loads(line)
                kind, value = message["type"], message["data"]
                if kind == "event":
                    value["worker_sent_ns"] = message["worker_sent_ns"]
                    value["received_ns"] = now()
                    self._records.append(value)
                    self._events.put(value.copy())
                else:
                    complete = self._done
                    self._other.put((kind, value))
                    if kind in ("result", "error"):
                        complete.set()
        finally:
            self._other.put(("closed", None))
            self._done.set()

    def _expect(self, expected, timeout):
        try:
            kind, value = self._other.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError(f"Speech worker did not return {expected}") from exc
        if kind == "error":
            raise RuntimeError(f"Speech worker failed ({value['type']})")
        if kind != expected:
            raise RuntimeError(f"Expected {expected}, received {kind}")
        return value

    def _send(self, op, **data):
        if self._closed:
            raise RuntimeError("Closed speech client")
        wire = json.dumps(dict(op=op, **data), ensure_ascii=False, allow_nan=False).encode()
        self._process.stdin.write(wire+b"\n")
        self._process.stdin.flush()

    def prepare(self, item, mode="quiet600", *, retain=False):
        if self._running or self._prepared:
            raise RuntimeError("Drain the previous utterance before preparing a new one")
        if not isinstance(item, dict) or set(item) - {"id", "text", "voice", "control"}:
            raise ValueError("Labels and scheduling fields must stay with the judge")
        self._events, self._records, self._last = SimpleQueue(), [], None
        self._done = Event()
        self._send("prepare", item=item, mode=mode, retain=bool(retain))
        self._expect("prepared", self.timeout)
        self._prepared = True

    def start(self, t0_ns, onset_ms=0, *, paced=True):
        if not self._prepared or self._running:
            raise RuntimeError("A prepared utterance is required")
        self._send("start", t0_ns=t0_ns, onset_ms=onset_ms, paced=paced)
        self._running = True
        self._prepared = False

    def next_event(self):
        try:
            return self._events.get_nowait()
        except Empty:
            return None

    def get_last(self, timeout=None):
        if self._last is not None:
            return self._last
        if not self._running:
            raise RuntimeError("No active utterance")
        row = self._expect("result", self.timeout if timeout is None else timeout)
        self._last = _stamp_result(row, self._records)
        self._running = False
        return self._last

    def close(self):
        if self._closed:
            return
        try:
            if self._process.poll() is None:
                try:
                    self._send("close")
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self._process.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    self._process.wait(timeout=10)
        finally:
            self._closed = True
            self._reader.join(5)
            self._process.stdin.close()
            self._process.stdout.close()
