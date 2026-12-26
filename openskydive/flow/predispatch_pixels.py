"""Hypothetical 162 ms region sample, without assuming a new desktop present.

The simulated delay includes the read. No real display, capture or input APIs
are used. Only a new sample of the target region can refresh target evidence.
"""

import gzip
import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from . import cancel
from .cancel_gate import Pending
from .servo_control import on_target
from .servo_pixels import Point, read_pointer, read_target, render

PROBE = 162_000
KINDS = ("desktop", "pointer", "reread", "unrelated", "timeout")
ARCHIVE_SHA = "51e6f40e0b8b5185b9b277220c1a50f97ca3c9461b4f99a58535731f2158e142"


@dataclass(frozen=True)
class Sample:
    sampled: int
    region: int
    pointer: int
    pixels: np.ndarray


def samples(p, scene, kind, moved: Point | None = None):
    """Synthetic source. Region and pointer timestamps describe actual updates."""
    first = render(cancel.world(p, scene, cancel.FRAME), p.pointer, "hotspot")
    prior = Sample(cancel.FRAME, cancel.FRAME, cancel.FRAME, first)
    if kind == "timeout":
        return (prior,)
    if kind == "desktop":
        current = render(cancel.world(p, scene, PROBE), p.pointer, "hotspot")
        return prior, Sample(PROBE, PROBE, PROBE, current)
    if kind == "pointer":
        current = first.copy()
        current[..., 3] = render(None, moved or p.pointer, "hotspot")[..., 3]
        return prior, Sample(PROBE, cancel.FRAME, PROBE, current)
    if kind not in ("reread", "unrelated"):
        raise ValueError("unknown sample kind")
    current = first.copy()
    if kind == "unrelated":
        current[0, 0, :3] = 255
    return prior, Sample(PROBE, cancel.FRAME, cancel.FRAME, current)


def decide(frames, lag, tail, *, inclusive=True, channel="hotspot"):
    """Use the original live gate. Return decision and separate evidence times."""
    _, cutoff, _ = cancel.schedule("live", lag, tail, True)
    gate = Pending(
        epoch=1, proposed=cancel.PROPOSED, source=144_000, cutoff=cutoff, mode="live"
    )
    region = pointer = 144_000
    target = hotspot = None
    pointer_veto = False
    for frame in frames:
        arrival = frame.sampled + lag * 1000
        if arrival > cutoff or (not inclusive and arrival == cutoff):
            break
        if max(frame.region, frame.pointer) > frame.sampled:
            raise ValueError("future sample")
        new_pointer = frame.pointer > pointer
        if new_pointer:
            pointer = frame.pointer
            hotspot = read_pointer(frame.pixels, channel)
        if frame.region > region:
            region = frame.region
            # First read is full-screen. A second read checks just the 17x17
            # crop around the last observed center, without labels or a search.
            if frame.region == cancel.FRAME or target is not None:
                target = read_target(frame.pixels, target)
            valid = hotspot is not None and on_target(hotspot, target)
            gate.observe(arrival, region, valid)
        elif new_pointer and (hotspot is None or not on_target(hotspot, target)):
            # A pointer-only event can veto, never provide new target evidence.
            pointer_veto = True
    verdict = gate.finish()
    return ("visual" if pointer_veto else verdict), region, pointer


def experiment():
    """Score every frozen prefix under identical clocks and a fixed dispatch."""
    raw = cancel.BASE.with_name("cancel.json.gz").read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("changed cancellation archive")
    archive = json.loads(gzip.decompress(raw))
    rows = cancel.proposals()
    if archive["indices"] != [p.index for p in rows]:
        raise ValueError("proposal order changed")
    table = {}
    for scene in ("stable", "hidden"):
        for kind in KINDS:
            streams = [samples(p, scene, kind) for p in rows]
            for lag in cancel.LAGS:
                for tail in cancel.TAILS:
                    old = archive["groups"][f"{scene}/{lag}/{tail}/live"]
                    decisions = [decide(frames, lag, tail) for frames in streams]
                    codes = "".join(
                        cancel.score(p, scene, verdict, cancel.NORMAL)
                        for p, (verdict, _, _) in zip(rows, decisions, strict=True)
                    )
                    if kind == "timeout" and codes != old["outcomes"]:
                        raise ValueError("baseline replay mismatch")
                    table[scene, kind, lag, tail] = (
                        codes,
                        sum(t == PROBE for _, t, _ in decisions),
                        sum(t == PROBE for _, _, t in decisions),
                    )
    return table


def main():
    table = experiment()
    print("Hypothetical 162 ms sample. Fixed dispatch 164 ms. 96 pairs per cell.")
    print(
        "kind lag_ms tail_ms new_region new_pointer stable_hit hidden_miss hidden_veto"
    )
    for kind in KINDS:
        for lag in cancel.LAGS:
            for tail in cancel.TAILS:
                stable, region, pointer = table["stable", kind, lag, tail]
                hidden = table["hidden", kind, lag, tail][0]
                print(
                    kind,
                    lag,
                    tail,
                    region,
                    pointer,
                    stable.count("H"),
                    hidden.count("M"),
                    hidden.count("V"),
                )


if __name__ == "__main__":
    main()
