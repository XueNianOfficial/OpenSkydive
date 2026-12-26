"""Timing-only schedules for offline replay of the two archived Flow video arms.

The source is the page draw timestamp. Reader completion was already converted
to the page clock by benchmark.trial. These are estimates at microsecond
resolution, not measurements of physical presentation or action execution.
"""

import gzip
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from . import metrics

DATA = Path(__file__).resolve().parents[2] / "research" / "flow"
HORIZON_US = 128 * 16_000
ARCHIVES = {
    "one": "5ac024d2219d4c9f109033ccbf30dff9b32381b194d3f55b730e218a80cfdf13",
    "four": "7e332bee24ba9c30f1a1bbeb6cf8d45a53e25b1aa13d9a8398f3452a3bb86e77",
}
Track = list[tuple[int, int]]


def _timings(trial) -> Track:
    """Strip all content from a validated trial, keeping late completions."""
    log = trial["log"]
    paint = log["paint"]
    # Event zero is the warm-up. Frame IDs in this archive are one-based.
    origin = Decimal(str(paint[log["events"][1]["first"] - 1]))

    def relative(ms):
        us = (Decimal(str(ms)) - origin) * 1000
        return int(us.to_integral_value(rounding=ROUND_HALF_UP))

    result = []
    for row in trial["rows"]:
        source = relative(paint[row["id"] - 1])
        if 0 <= source < HORIZON_US:
            delivered = relative(row["end"])
            metrics.require(delivered >= source, "completion before source frame")
            result.append((source, delivered))
    return result


def _validated(record, summary) -> list[Track]:
    # summarize consumes changes() for every trial, including the control
    # arms, and checks pairing, sequence, clock and transport accounting.
    metrics.require(metrics.summarize(record) == summary, "Flow summary mismatch")
    trials = [t for t in record["trials"] if t["mode"] == "video"]
    metrics.require(
        [t["seed"] for t in trials] == list(range(27501, 27509)),
        "expected eight matched video layouts",
    )
    return [_timings(t) for t in trials]


def _read(name) -> list[Track]:
    folder = DATA / name
    payload = (folder / "video.json.gz").read_bytes()
    metrics.require(
        hashlib.sha256(payload).hexdigest() == ARCHIVES[name], "Flow archive digest"
    )
    record = json.loads(gzip.decompress(payload))
    return _validated(record, json.loads((folder / "summary.json").read_bytes()))


def _reorder(track: Track) -> Track:
    """Perturb one-based delivery ordinals, always relative to the original."""
    result = []
    for i, (source, delivered) in enumerate(track, 1):
        result.append((source, delivered + (80_000 if i % 5 == 0 else 0)))
        if i % 7 == 0:
            result.append((source, delivered + 120_000))
    return sorted(result, key=lambda event: event[1])


def schedules() -> dict[str, list[Track]]:
    """Eight seed-aligned, delivery-ordered (source_us, delivered_us) tracks per arm."""
    one = _read("one")
    four = _read("four")
    return {
        "one": one,
        "four": four,
        "reordered": [_reorder(track) for track in four],
    }
