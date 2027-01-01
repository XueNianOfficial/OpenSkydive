"""Unit tests use synthetic memory only, no device, OS synthesis or ASR installation."""
import hashlib
from queue import SimpleQueue
from time import perf_counter_ns as now

import numpy as np
import pytest

from openskydive.speech_intent import audio, synth
from openskydive.speech_intent.audio_asr import Decoder
from openskydive.speech_intent.voice_batch import audit
from openskydive.speech_intent.voice_client import _stamp_result


def tone(ms):
    return synth.silence(ms) + np.float32(.04)


class Deferred:
    """Hold recognition until all audio arrives. Never produce a usable transcript."""
    def __init__(self):
        self.queue = SimpleQueue()
        self.received = []

    def submit(self, t, block, terminal):
        self.received.append((t, bool(terminal), now()))

    def finish(self):
        self.queue.put(self.received.copy())

    def receive(self, emit):
        steps = []
        segment = 0
        for t, terminal, _ in self.queue.get(timeout=5):
            steps.append([t, now(), now(), now(), 0, 0])
            if terminal:
                emit(dict(kind="final", text="", computed_ns=now(), segment=segment, chunk_ms=t))
                segment += 1
        return dict(steps=steps, error=None)


def evaluate(source, onset=0, mode="quiet600", control=None):
    backend = Deferred()
    wire = []

    def emit(event):
        wire.append(dict(**event, worker_sent_ns=now(), received_ns=now()))

    row = audio.run(source, backend, t0_ns=now(), onset_ms=onset, mode=mode, paced=False, emit=emit)
    row.update(control=control, id="unit")
    row = _stamp_result(row, wire)
    audit(row, dict(id="unit", mode=mode, paced=False, onset_ms=onset))
    return row, backend.received


@pytest.mark.parametrize("start", [50, 150, 250, 350, 450])
def test_half_chunk_onset_and_deferred_recognizer(start):
    row, received = evaluate(synth.Source(tone(100), 0), start)
    assert row["first_loud_ms"] == start
    assert row["first_loud_delivery_ns"] == row["dispatch_ns"][start//20][0]
    assert row["vad_chunk_ms"] == start+30
    assert row["vad_available_ns"] <= received[-1][2] < row["final"]["available_ns"]
    assert row["last_loud_audio_ms"] == start+100
    assert row["last_loud_delivery_ns"] == row["dispatch_ns"][(start+99)//20][0]
    assert row["endpoint_chunk_ms"] == start+710
    assert row["first_nonempty_final"] is None
    assert row["status"] == "empty_asr"
    assert row["vad_wall_ms"] is None and row["final"]["received_ms"] is None
    assert all("text" not in x for x in row["events"] if x["kind"] == "vad")


@pytest.mark.parametrize("mode,gap,n", [
    ("quiet400", 500, 2), ("quiet600", 500, 1), ("quiet600", 700, 2), ("file", 700, 1),
])
def test_does_not_hide_a_revision_after_early_end(mode, gap, n):
    source = synth.Source(np.concatenate([tone(100), synth.silence(gap), tone(100)]), 0)
    row, received = evaluate(source, mode=mode)
    assert len(row["segments"]) == n
    assert row["later_voice"] == (n == 2)
    assert row["later_start_ms"] == (100+gap if n == 2 else None)
    assert row["later_loud_ms"] == (100 if n == 2 else 0)
    assert received[-1][0] == 1200+gap
    assert row["last_loud_audio_ms"] == 200+gap
    assert row["endpoint_chunk_ms"] == (200+gap if mode == "file" else
                                        (100 if n == 2 else 200+gap)+audio.MODES[mode])
    assert row["endpoint_audio_range_ms"] == [row["endpoint_chunk_ms"]-20, row["endpoint_chunk_ms"]]
    assert all(seg["final"] is not None for seg in row["segments"])


@pytest.mark.parametrize("kind", synth.CONTROLS)
def test_controls(kind):
    signal = synth.make(dict(control=kind))
    row, _ = evaluate(signal, onset=50, control=kind)
    assert (row["vad_chunk_ms"] is not None) == (kind == "loud")
    assert row["status"] == ("empty_asr" if kind == "loud" else "no_voice")
    assert len(signal.fingerprints()["after"]["sha256"]) == 64
    signal.clear()
    assert not signal.samples.any()


def test_online_detector_rejects_end_marker():
    with pytest.raises(ValueError):
        audio.Activity().update(tone(20), file_end=True)


def test_alignment_preserves_tail_and_fingerprint(monkeypatch):
    raw = np.concatenate([synth.silence(70), tone(140), synth.silence(170)])
    expected = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(synth, "_synth", lambda *args: [raw])
    source = synth.make(dict(voice="Huihui", text=synth.WARMUP))
    assert source.removed == 7*synth.HOP
    assert source.fingerprints()["before"][0]["sha256"] == expected
    assert len(source.samples) == 31*synth.HOP
    assert not raw.any()
    assert np.array_equal(source.samples[-17*synth.HOP:], synth.silence(170))
    assert source.fingerprints()["after"]["sha256"] != expected


def test_flush_and_reset_are_separate():
    class Stream:
        def __init__(self):
            self.sizes = []
            self.finished = False

        def accept_waveform(self, rate, block):
            assert rate == synth.RATE
            assert not self.finished
            self.sizes.append(len(block))

        def input_finished(self):
            self.finished = True

    class Net:
        def create_stream(self):
            return Stream()

        def get_result(self, st):
            return ""

        def is_ready(self, st):
            return False

    decoder = Decoder(Net())
    old = decoder.stream
    events = list(decoder.consume(20, tone(20), True))
    assert len(events) == 1 and events[0]["kind"] == "final"
    assert old.sizes == [320, 10560] and old.finished
    assert decoder.stream is not old and not decoder.stream.finished


def test_identical_prefix_never_depends_on_unseen_continuation():
    short = synth.Source(tone(100), 0)
    longer = synth.Source(np.concatenate((tone(100), synth.silence(500), tone(200))), 0)
    a, _ = evaluate(short)
    b, _ = evaluate(longer)
    assert a["vad_chunk_ms"] == b["vad_chunk_ms"]
    assert a["endpoint_chunk_ms"] == 700 and b["endpoint_chunk_ms"] == 1400
    for t in (0, 20, 40, 200, 580, 600):
        assert [(e["kind"], e["chunk_ms"]) for e in a["events"] if e["chunk_ms"] <= t] == [
            (e["kind"], e["chunk_ms"]) for e in b["events"] if e["chunk_ms"] <= t]
