"""Compare the small reader port with locked synthetic sequences from the cloud study.

Uses only rendered arrays. No runtime captures, timers, labels or input dispatch.
"""

import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import band_stream, mask_stream
from .band_study import encode_hits, encode_stream, read_stream
from .source_memory import Hit
from .source_status_scene import SCENES
from .source_study import encode
from .tile_reader import BandReader, StripeReader

ARCHIVES = Path(__file__).resolve().parents[2] / "research" / "flow"
PIN = {
    "band": "c73547409d406702538d1cd1a6c8ad0686eda4f68500c8153e60f8bd1de5aad1",
    "mask": "a235136be36aceed4f35265aba5bea24ee3d50e9a8122f29a28995b44c9dacf3",
}
ACTIONS = {"full": "F", "markers": "M", "same": "S", "reuse": "R"}


class StudyReader:
    """Keep the study's exact immutable Hit type at the Frame boundary."""

    def __init__(self, mode):
        self.reader = {"halo": BandReader, "stripe": StripeReader}[mode]()

    def read(self, rgb):
        return tuple(Hit(h.target, h.x, h.y) for h in self.reader.read(rgb))


def work(adapter):
    reader = adapter.reader
    if isinstance(reader, BandReader):
        return sum(1 << i for i in reader.updated)
    return ACTIONS[reader.action]


def evaluate(commands, stream, reference, label):
    for mode in ("halo", "stripe"):
        results, decisions, updates, _ = read_stream(
            commands, stream, mode, factory=StudyReader, trace=work
        )
        hits = [encode_hits(x) for x in results]
        proposals = encode_stream(stream, decisions)
        if sha256(encode(hits)).hexdigest() != reference["dense"][
            "hit_sha256"
        ] or encode(proposals) != encode(reference["dense"]["timeline"]):
            raise ValueError(f"hit or proposal mismatch for {label} {mode}")
        if mode == "halo":
            if "updated" in reference[mode]:
                if bytes(updates).hex() != reference[mode]["updated"]:
                    raise ValueError(f"band update mismatch for {label}")
                continue
            trace = "".join("F" if m == 63 else "P" if m else "S" for m in updates)
        elif mode in reference:
            trace = "".join(updates)
        else:
            # No stripe control in the earlier band archive.
            continue
        if trace != reference[mode]["work"]:
            raise ValueError(f"reader work mismatch for {label} {mode}")
    return len(reference["dense"]["timeline"])


def replay(name):
    inputs = {"band": band_stream, "mask": mask_stream}[name]
    raw = gzip.decompress((ARCHIVES / f"{name}_study.json.gz").read_bytes())
    if sha256(raw).hexdigest() != PIN[name]:
        raise ValueError("input digest mismatch")
    rows = {}
    for row in json.loads(raw)["episodes"]:
        address = tuple(
            row[k] for k in ("split", "index", "scene", "background", "link")
        )
        if address in rows:
            raise ValueError("duplicate frozen trajectory")
        rows[address] = row
    counts = Counter()
    for case in inputs.design():
        for scene in SCENES:
            for background in inputs.BACKGROUNDS:
                images = inputs.paint(case, scene, background)
                for link in band_stream.LINKS:
                    key = case.layout.split, case.layout.index, scene, background, link
                    row = rows.pop(key)
                    gate, stream = band_stream.prepare(case.timing, link, images)
                    if (
                        encode(gate) != encode(row["gate"])
                        or band_stream.rgb_digest(stream) != row["rgb_sha256"]
                    ):
                        raise ValueError(f"input mismatch for {key}")
                    counts["proposals"] += evaluate(
                        case.timing.commands, stream, row["arms"], key
                    )
                    counts["frames"] += len(stream)
                    counts["episodes"] += 1
    if rows:
        raise ValueError("unconsumed frozen trajectories")
    return dict(counts)


if __name__ == "__main__":
    for name in PIN:
        print(name, replay(name), flush=True)
