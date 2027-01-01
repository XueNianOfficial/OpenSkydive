"""Causal 20 ms audio delivery and foreground activity detection."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter_ns as now, sleep

from .synth import HOP, PERIOD_MS, TAIL_MS, active, activity

M = 1_000_000
MODES = {"quiet600": 600, "quiet400": 400, "file": None}


def wait_until(target_ns):
    while (remaining := target_ns - now()) > 0:
        sleep(remaining / 1e9)


class Activity:
    """Two consecutive 10 ms RMS windows to start. Evaluate endpoints per delivery."""
    def __init__(self, mode="quiet600"):
        self.threshold = MODES[mode]
        self.run = self.quiet = self.segment = 0
        self.speaking = False

    def update(self, block, *, file_end=False):
        if self.threshold is not None and file_end:
            raise ValueError("Online endpointers cannot observe source length")
        started = False
        for window in (block[:HOP], block[HOP:]):
            if active(window):
                self.run += 1
                self.quiet = 0
                if not self.speaking and self.run >= 2:
                    self.speaking = started = True
            else:
                self.run = 0
                self.quiet += 10
        endpoint = self.speaking and (
            file_end if self.threshold is None else self.quiet >= self.threshold)
        segment = self.segment
        if endpoint:
            self.run = self.quiet = 0
            self.speaking = False
            self.segment += 1
        return segment, started, endpoint


def _relative(t, t0, paced):
    return (t-t0)/M if paced and t is not None else None


def _summary(events, delivery, last_ms, error):
    segments = []
    for start in (x for x in events if x["kind"] == "vad"):
        seq = [x for x in events if x["segment"] == start["segment"]]
        end = next((x for x in seq if x["kind"] == "endpoint"), None)
        final = next((x for x in seq if x["kind"] == "final"), None)
        first = next((x for x in seq if x.get("text")), None)
        cut = end["chunk_ms"] if end else None
        segments.append(dict(
            segment=start["segment"], vad_chunk_ms=start["chunk_ms"],
            vad_delivery_ns=delivery[start["chunk_ms"] // PERIOD_MS - 1][0],
            vad_available_ns=start["available_ns"], vad_wall_ms=start["wall_ms"],
            first_text=first, final=final, endpoint_chunk_ms=cut,
            endpoint_available_ns=end["available_ns"] if end else None,
            later_voice=bool(cut is not None and last_ms is not None and cut < last_ms),
        ))
    summary = dict(vad_chunk_ms=None, vad_delivery_ns=None, vad_available_ns=None, vad_wall_ms=None,
                   first_text=None, final=None, endpoint_chunk_ms=None, endpoint_available_ns=None,
                   later_voice=False)
    if segments:
        summary.update({k: segments[0][k] for k in summary})
    if error is not None:
        status = "asr_error"
    elif not segments:
        status = "no_voice"
    elif summary["endpoint_chunk_ms"] is None:
        status = "no_endpoint"
    elif not summary["final"] or not summary["final"]["text"].strip():
        status = "empty_asr"
    else:
        status = "transcribed"
    return dict(**summary, segments=segments, status=status)


def run(source, decoder, *, t0_ns, onset_ms, mode, paced, emit):
    """Deliver the whole fixture. Only the file control is told when the source ends.

    The host must have called decoder.arm() before this method. emit is an asynchronous
    enqueue callback. It receives only live events. No label, onset or future length
    is included. The returned retrospective trace is available only after drain.
    """
    if type(t0_ns) is not int or type(paced) is not bool or mode not in MODES:
        raise ValueError("Invalid audio clock")
    frames, eof = source.blocks(onset_ms)
    guard = Activity(mode)
    trace, delivery = [], []
    lock = Lock()

    def report(event):
        with lock:
            available = now()
            event.update(available_ns=available, wall_ms=_relative(available, t0_ns, paced),
                         order=len(trace))
            trace.append(event)
            emit(event)

    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-receiver") as receiver:
            result = receiver.submit(decoder.receive, report)
            started = now()
            try:
                for i, block in enumerate(frames, 1):
                    pos = i * PERIOD_MS
                    if paced:
                        wait_until(t0_ns + pos*M)
                    arrival = now()
                    if mode == "file":
                        segment, begin, finish = guard.update(block, file_end=(i == eof))
                    else:
                        segment, begin, finish = guard.update(block)
                    detected = now()
                    if begin or finish:
                        report(dict(kind="vad" if begin else "endpoint", segment=segment,
                                    chunk_ms=pos, delivery_ns=arrival, computed_ns=detected))
                        # A very short file can start and end in the same delivered block.
                        if begin and finish:
                            report(dict(kind="endpoint", segment=segment, chunk_ms=pos,
                                        delivery_ns=arrival, computed_ns=detected))
                    decoder.submit(pos, block, finish)
                    delivery.append([arrival, detected, now()])
            finally:
                decoder.finish()
            output = result.result(timeout=95)
        finished = now()
        # Future activity is inspected strictly after every block and result.
        hits = activity(frames.ravel())
        first_ms = hits[0]*10 if hits else None
        last_ms = (hits[-1]+1)*10 if hits else None
        summary = _summary(trace, delivery, last_ms, output["error"])
        cut = summary["endpoint_chunk_ms"]
        remaining = [t*10 for t in hits if cut is not None and t*10 >= cut]
        return dict(
            **summary, mode=mode, paced=paced, t0_ns=t0_ns, onset_ms=onset_ms,
            started_ns=started, finished_ns=finished, events=trace,
            dispatch_ns=delivery, asr_steps=output["steps"], asr_error=output["error"],
            first_delivery_ns=delivery[0][0], first_delivery_ms=_relative(delivery[0][0], t0_ns, paced),
            first_loud_ms=first_ms, first_loud_delivery_ns=(
                delivery[first_ms // PERIOD_MS][0] if hits else None),
            last_loud_audio_ms=last_ms,
            last_loud_delivery_ns=delivery[(last_ms-1)//PERIOD_MS][0] if hits else None,
            endpoint_audio_range_ms=[cut-PERIOD_MS, cut] if cut is not None else None,
            first_nonempty_final=next((e for e in trace if e["kind"] == "final" and e["text"].strip()), None),
            later_start_ms=remaining[0] if remaining else None,
            later_loud_ms=10*len(remaining), source_samples=len(source.samples),
            trimmed_samples=source.removed, source_eof_chunk_ms=eof*PERIOD_MS,
            tail_ms=TAIL_MS, period_ms=PERIOD_MS,
        )
    finally:
        frames.fill(0)
