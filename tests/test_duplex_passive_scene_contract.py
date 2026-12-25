"""CPU-only independent passive scene protocol review (no Tk/window/capture I/O)."""
from __future__ import annotations

import heapq
import itertools
from collections import deque

import pytest


class FakeClock:
    """Single-thread fake Tk.after scheduler with monotonic seconds."""
    def __init__(self):
        self.t = 10.0
        self.queue = []
        self.counter = itertools.count()
        self.invoked = 0

    def now(self):
        return self.t

    def after(self, delay_ms, callback):
        assert delay_ms >= 0
        heapq.heappush(self.queue, (self.t + delay_ms / 1000, next(self.counter), callback))

    def run_until(self, done, limit=100_000):
        while not done():
            assert self.queue, "scheduler stopped without completion/abort"
            assert self.invoked < limit, "nonblocking protocol failed to terminate"
            due, _, cb = heapq.heappop(self.queue)
            assert due >= self.t
            self.t = due
            self.invoked += 1
            cb()

    def drain(self, max_callbacks=10):
        for _ in range(max_callbacks):
            if not self.queue:
                return
            due, _, cb = heapq.heappop(self.queue)
            self.t = due
            self.invoked += 1
            cb()

from dataclasses import replace
from hashlib import sha256

import numpy as np

from openskydive.duplex.passive_scene_runner import (
    ARENA_H, ARENA_W, FULL_H, WITNESS_H, WITNESS_CELL_W, WITNESS_ZERO, WITNESS_ONE,
    CaptureAck, CaptureFailure, LayoutPending, PassiveController, SceneOracle,
    TargetBox, decode_visual_witness, frame_ref, manifest_scenes, scene_digest,
    witness_bits,
)


class FakeRenderer:
    """Own synthetic canvas pixels in memory, not screen pixels."""
    def __init__(self, clock, *, unstable=False, pending=False):
        self.clock = clock
        self.current = None
        self.applied = []
        self.oracle_reads = []
        self.marker_bits = None
        self.unstable = unstable
        self.pending = pending

    def apply(self, spec):
        self.current = spec
        self.applied.append((spec, self.clock.now()))
        self.marker_bits = None

    def box(self, spec, change=0):
        x = 20 + spec.seed % 700 + change
        y = 20 + spec.seed % 350
        return TargetBox("app_calc", (float(x), float(y), float(x+25), float(y+25)))

    def oracle(self, spec):
        assert self.current is spec
        if self.pending:
            raise LayoutPending("fixture layout not stabilized")
        self.oracle_reads.append((spec.scene_id, self.clock.now()))
        read_count = sum(s == spec.scene_id for s, _ in self.oracle_reads)
        box = self.box(spec, 1 if self.unstable and read_count > 1 else 0)
        return SceneOracle(spec.scene_id, spec.app, spec.state, spec.page,
                           spec.layout_family, spec.font_family, (box,))

    def witness(self, bits):
        assert self.current is not None
        self.marker_bits = tuple(bits)

    def pixels(self):
        # Independently paint captured pixels according to currently rendered
        # scene + marker. The worker cannot decode a witness from READY metadata.
        rgb = np.zeros((FULL_H, ARENA_W, 3), dtype=np.uint8)
        for cell, bit in enumerate(self.marker_bits):
            rgb[:WITNESS_H, cell*WITNESS_CELL_W:(cell+1)*WITNESS_CELL_W] = (
                WITNESS_ONE if bit else WITNESS_ZERO)
        box = self.box(self.current)
        x0, y0, x1, y1 = map(int, box.xyxy)
        rgb[WITNESS_H+y0:WITNESS_H+y1, x0:x1] = (12, 170, 42)
        return rgb


class Fixture:
    """Nonblocking fake scene queue + delayed capture worker ACK."""
    def __init__(self, scenes, *, delay_ms=25, ack_mode="good", unstable=False,
                 pending=False, render_timeout_s=.3, capture_timeout_s=.3):
        self.clock = FakeClock()
        self.renderer = FakeRenderer(self.clock, unstable=unstable, pending=pending)
        self.scenes = scenes
        self.messages = deque()
        self.ready_log = []
        self.capture_log = []
        self.results = []
        self.alive = True
        self.delay_ms = delay_ms
        self.ack_mode = ack_mode
        self.previous_ack = None
        self.beats = 0
        self.controller = PassiveController(
            scenes, self.clock.after, self.clock.now, self.renderer,
            self.publish, self.take_ack, lambda: self.alive, self.results.append,
            settle_ms=40, poll_ms=10, render_timeout_s=render_timeout_s,
            capture_timeout_s=capture_timeout_s)

    def heartbeat(self):
        self.beats += 1
        if not self.results:
            self.clock.after(5, self.heartbeat)

    def publish(self, ready):
        # At most one in flight. A subsequent READY cannot appear without the
        # prior one having been accepted (not merely capture queued).
        assert len(self.ready_log) == len(self.controller.accepted)
        assert ready.spec is self.renderer.current
        assert ready.scene_digest == scene_digest(ready.spec, ready.oracle)
        self.ready_log.append(ready)
        if self.ack_mode == "drop":
            return
        self.clock.after(self.delay_ms, lambda: self.begin_capture(ready))

    def take_ack(self):
        if not self.messages:
            return None
        msg = self.messages.popleft()
        if self.ack_mode == "user_before_accept":
            self.alive = False
        return msg

    def begin_capture(self, ready):
        if self.ack_mode == "failure":
            self.messages.append(CaptureFailure(ready.generation, "fixture writer failed"))
            return
        capture_start = self.clock.now()
        before_generation = self.controller.generation
        actual_id = self.renderer.current.scene_id
        rgb = self.renderer.pixels()
        if self.ack_mode == "bad_visual":
            # Flip the first digest bit while keeping magic/generation canonical.
            cell = 24
            rgb[:WITNESS_H, cell*WITNESS_CELL_W:(cell+1)*WITNESS_CELL_W] = (
                WITNESS_ZERO if self.renderer.marker_bits[cell] else WITNESS_ONE)
        decoded = decode_visual_witness(rgb[:WITNESS_H])
        content_hash = sha256(rgb[WITNESS_H:].tobytes()).hexdigest()
        self.clock.after(3, lambda: self.end_capture(
            ready, capture_start, before_generation, actual_id, decoded, content_hash))

    def end_capture(self, ready, start, before, actual_id, decoded, content_hash):
        end = self.clock.now()
        ack = CaptureAck(ready.generation, ready.scene_digest, decoded,
                         frame_ref(ready.generation), content_hash, "a"*64,
                         start, end, end, before, self.controller.generation)
        mode = self.ack_mode
        if mode == "out_of_order":
            ack = replace(ack, generation=ack.generation+1)
        elif mode == "wrong_digest":
            ack = replace(ack, scene_digest="b"*64)
        elif mode == "wrong_frame_ref":
            ack = replace(ack, frame_ref="../foreign.npz")
        elif mode == "wrong_file_hash":
            ack = replace(ack, file_sha256="not-a-hash")
        elif mode == "before_generation":
            ack = replace(ack, before_generation=ack.generation-1)
        elif mode == "after_generation":
            ack = replace(ack, after_generation=ack.generation+1)
        elif mode == "early_capture":
            ack = replace(ack, capture_start=ready.published_at-.01)
        elif mode == "invalid_interval":
            ack = replace(ack, capture_end=ack.capture_start)
        elif mode == "future_persist":
            ack = replace(ack, persisted_at=end+1)
        elif mode == "stale_second" and self.previous_ack is not None:
            ack = self.previous_ack
        self.capture_log.append((ready.generation, actual_id, decoded, content_hash))
        self.messages.append(ack)
        if mode == "duplicate":
            self.messages.append(ack)
        self.previous_ack = ack

    def run(self):
        self.clock.after(0, self.heartbeat)
        self.controller.start()
        self.clock.run_until(lambda: bool(self.results))
        assert len(self.results) == 1
        return self.results[0]


def test_100_generations_exact_one_to_one_scene_witness_and_pixel_oracle_binding():
    manifest = manifest_scenes(50, 50)
    f = Fixture(manifest)
    result = f.run()
    assert result.complete, result.reason
    assert len(f.ready_log) == len(f.capture_log) == len(result.accepted) == 100
    assert len(f.renderer.applied) == 100
    assert len(f.renderer.oracle_reads) == 200
    assert f.beats > 100  # virtual independent GUI scheduler kept servicing ticks
    assert f.clock.invoked < 10_000
    for generation, (spec, accepted, observed) in enumerate(
        zip(manifest, result.accepted, f.capture_log), 1):
        ready, ack = accepted.ready, accepted.ack
        assert ready.generation == ack.generation == generation
        assert ready.spec is spec
        assert observed == (generation, spec.scene_id, ready.witness_hex, ack.rgb_sha256)
        assert ack.scene_digest == ready.scene_digest
        assert ready.published_at <= ack.capture_start < ack.capture_end <= ack.persisted_at <= accepted.accepted_at < ready.deadline
        assert ack.frame_ref == frame_ref(generation)
        # Layout-derived target was the exact one actually painted in fake RGB.
        assert ready.oracle.targets == (f.renderer.box(spec),)
        reads = [t for s, t in f.renderer.oracle_reads if s == spec.scene_id]
        assert len(reads) == 2 and reads[1]-reads[0] >= .039
        assert reads[1] <= ready.published_at
        if generation < len(manifest):
            assert accepted.accepted_at < f.renderer.applied[generation][1]
    assert len({a.ready.witness_hex for a in result.accepted}) == 100
    train = [s for s in manifest if s.split == "train"]
    val = [s for s in manifest if s.split == "val"]
    for field in ("scene_id", "seed", "layout_family", "font_family"):
        assert {getattr(s,field) for s in train}.isdisjoint({getattr(s,field) for s in val})


@pytest.mark.parametrize("mode", [
    "bad_visual", "out_of_order", "wrong_digest", "wrong_frame_ref", "wrong_file_hash",
    "before_generation", "after_generation", "early_capture", "invalid_interval", "future_persist",
    "failure",
])
def test_invalid_worker_receipt_aborts_without_advancing(mode):
    f = Fixture(manifest_scenes(2,2), ack_mode=mode)
    result = f.run()
    assert not result.complete
    assert not result.accepted
    assert len(f.ready_log) == len(f.renderer.applied) == 1


def test_stale_previous_generation_and_duplicate_ack_never_accept_new_labels():
    f = Fixture(manifest_scenes(2,2), ack_mode="stale_second")
    result = f.run()
    assert not result.complete and len(result.accepted) == 1
    assert result.accepted[0].ready.generation == 1
    assert len(f.ready_log) == 2
    for scenes in (manifest_scenes(2,2), manifest_scenes(1,1)[:1]):
        f = Fixture(scenes, ack_mode="duplicate")
        result = f.run()
        assert not result.complete and len(result.accepted) == 1
        assert len(f.ready_log) == len(f.renderer.applied) == 1


def test_no_ack_and_late_ack_have_bounded_sticky_abort():
    for mode, delay in (("drop", 25), ("good", 450)):
        f = Fixture(manifest_scenes(2,2), ack_mode=mode, delay_ms=delay, capture_timeout_s=.2)
        result = f.run()
        assert not result.complete and not result.accepted
        assert "deadline" in result.reason.lower()
        assert f.clock.now() <= f.ready_log[0].deadline + .02
        assert len(f.ready_log) == 1
        f.clock.drain(20)
        assert len(f.results) == 1 and not f.controller.accepted


def test_layout_pending_timeout_and_oracle_instability_never_publish_ready():
    f = Fixture(manifest_scenes(2,2), pending=True, render_timeout_s=.2)
    result = f.run()
    assert not result.complete and not result.accepted and not f.ready_log
    assert "deadline" in result.reason.lower()
    assert f.clock.now() <= f.renderer.applied[0][1]+.22
    f = Fixture(manifest_scenes(2,2), unstable=True)
    result = f.run()
    assert not result.complete and not result.accepted and not f.ready_log
    assert "oracle changed" in result.reason.lower()


def test_user_activity_before_render_during_capture_and_at_ack_is_fail_closed():
    f = Fixture(manifest_scenes(2,2))
    f.alive = False
    result = f.run()
    assert not result.complete and not result.accepted and not f.renderer.applied
    f = Fixture(manifest_scenes(2,2), delay_ms=25)
    # READY occurs ~80ms after starting; new human input before capture/ACK.
    f.clock.after(95, lambda: setattr(f, "alive", False))
    result = f.run()
    assert not result.complete and not result.accepted
    assert len(f.ready_log) == 1
    f = Fixture(manifest_scenes(2,2), ack_mode="user_before_accept")
    result = f.run()
    assert not result.complete and not result.accepted
    assert len(f.capture_log) == 1
    assert "user input" in result.reason.lower()


def test_visual_witness_requires_actual_all_pixel_patch_not_alias_sample():
    f = Fixture(manifest_scenes(1,1))
    f.controller.start()
    f.clock.run_until(lambda: bool(f.ready_log))
    header = f.renderer.pixels()[:WITNESS_H]
    expected = f.ready_log[0].witness_hex
    assert decode_visual_witness(header) == expected
    assert witness_bits(expected) == f.renderer.marker_bits
    # A single bad pixel in the 8x8 validation patch must fail, rather than
    # taking the requested generation or center-pixel echo.
    header[8, 6] = (0, 0, 0)
    with pytest.raises(ValueError, match="witness"):
        decode_visual_witness(header)


def ready_fixture():
    f = Fixture(manifest_scenes(1,1))
    f.controller.start()
    f.clock.run_until(lambda: bool(f.ready_log))
    return f, f.ready_log[0]


def test_fake_pixel_writer_persists_actual_cropped_rgb_and_oracle_not_header(tmp_path):
    from threading import Event
    from openskydive.duplex.passive_scene_capture import prepare_output, persist_ready, write_result
    from openskydive.duplex.passive_scene_runner import AcceptedScene, CollectionResult, oracle_arrays
    f, ready = ready_fixture()
    out = tmp_path/"fixture-run"
    prepare_output(out, "cpu-fixture", f.scenes)
    stopped = Event()
    # Clock advances during fake capture without touching real desktop.
    def capture():
        f.clock.t += .002
        return f.renderer.pixels()
    live_checks = []
    ack = persist_ready(ready, out, "cpu-fixture", capture,
                        lambda: live_checks.append(f.clock.now()), stopped, now=f.clock.now)
    path = out / ack.frame_ref
    assert ack.file_sha256 == sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as persisted:
        assert persisted["rgb"].shape == (ARENA_H, ARENA_W, 3)
        assert persisted["witness_rgb"].shape == (WITNESS_H, ARENA_W, 3)
        assert sha256(persisted["rgb"].tobytes()).hexdigest() == ack.rgb_sha256
        assert decode_visual_witness(persisted["witness_rgb"]) == ready.witness_hex
        expected = oracle_arrays(ready.oracle)
        assert all(np.array_equal(persisted[k], v) for k,v in expected.items())
    assert len(live_checks) >= 4
    # A persisted file alone is not a dataset row; a partially accepted GUI
    # manifest lists only ACKed records. Explicitly exclude unacknowledged files.
    unacked = CollectionResult(False,"fixture abort",(),())
    data = write_result(out, "cpu-fixture", f.scenes, unacked)
    assert data["accepted_count"] == 0 and data["causal_transition_pairs"] == 0
    assert path.exists()


def test_fake_writer_rejects_mismatched_visual_marker_without_persisting(tmp_path):
    from threading import Event
    from openskydive.duplex.passive_scene_capture import prepare_output, persist_ready
    f, ready = ready_fixture()
    out = tmp_path/"bad-marker"
    prepare_output(out, "cpu-fixture", f.scenes)
    def capture():
        f.clock.t += .002
        rgb = f.renderer.pixels()
        cell = 24
        rgb[:WITNESS_H,cell*WITNESS_CELL_W:(cell+1)*WITNESS_CELL_W] = (
            WITNESS_ZERO if f.renderer.marker_bits[cell] else WITNESS_ONE)
        return rgb
    with pytest.raises(ValueError, match="witness"):
        persist_ready(ready, out, "cpu-fixture", capture, lambda: None, Event(), now=f.clock.now)
    assert list((out/"frames").iterdir()) == []


def test_fake_writer_late_or_interrupt_during_capture_does_not_persist(tmp_path):
    from threading import Event
    from openskydive.duplex.passive_scene_capture import prepare_output, persist_ready
    for mode in ("deadline","input"):
        f, ready = ready_fixture()
        out = tmp_path/mode
        prepare_output(out, "cpu-fixture", f.scenes)
        stopped = Event()
        def capture():
            if mode == "deadline":
                f.clock.t = ready.deadline+.01
            else:
                f.clock.t += .002
                stopped.set()
            return f.renderer.pixels()
        with pytest.raises(TimeoutError):
            persist_ready(ready, out, "cpu-fixture", capture, lambda:None, stopped, now=f.clock.now)
        assert list((out/"frames").iterdir()) == []
