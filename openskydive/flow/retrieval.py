"""One-shot target retrieval under changing layouts, stale pixels and collisions."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import retrieval_model as model
from . import retrieval_scene as sim
from .retrieval_gate import select

SEEDS = (5191, 5192, 5193)
RULES = ("first", "margin", "confirm", "identity")
ARMS = ("distance", "stack", "flat")


def match(net, cues, images, arm):
    """Use only the cue sequence and observed, pre-segmented grayscale patches."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    q = sim.query(cues, "flat" if arm == "flat" else "stack")
    b, t, n = images.shape[:3]
    if arm == "distance":
        # Eight bit flips at the threshold. The fixed affine scale is a
        # similarity score, with no probabilistic calibration.
        h = ((q[:, None, None] >= 0.5) != (images >= 0.5)).sum((-2, -1))
        return np.maximum(0, 1 - h / 16).astype(np.float32)
    scores = model.scores(net, q, images.reshape(b, t * n, 8, 8))
    return scores.reshape(b, t, n)


def score(scene, choices):
    """Look up object identity only after dispatch coordinates are frozen."""
    b, t, n = scene.images.shape[:3]
    if choices.shape != (b, 2) or choices.dtype != np.int64:
        raise ValueError("expected one integer decision per episode")
    j, slot = choices.T
    used = (j >= 0) & (j < t) & (slot >= 0) & (slot < n)
    if not (used | ((j == -1) & (slot == -1))).all():
        raise ValueError("invalid decision")
    i = np.flatnonzero(used)
    source = scene.sources[i, j[i]]
    pos = slot[i]
    target = scene.target[i]
    source_hit = scene.objects[i, source, pos] == target
    # Source frames arrive after a hypothetical 12 ms. At 8 ms additional
    # dispatch lag the scene has advanced by one 16 ms frame.
    issued = scene.objects[i, source + 1]
    correct = issued[np.arange(len(i)), pos] == target
    live = (issued == target[:, None]).any(1)
    on = (scene.objects == scene.target[:, None, None]).any(-1)
    first = on.argmax(1)[i]
    delay = (source - first) * 16 + 20
    return {
        "proposals": len(i),
        "abstain": b - len(i),
        "source_correct": int(source_hit.sum()),
        "correct": int(correct.sum()),
        "wrong_target": int((live & ~correct).sum()),
        "hidden": int((~live).sum()),
        "lost_after_source": int((source_hit & ~correct).sum()),
        "accidental": int((~source_hit & correct).sum()),
        "within_30ms": int((correct & (delay >= 0) & (delay <= 30)).sum()),
    }


def fingerprint(scene):
    h = sha256()
    for arr in (scene.cues, scene.images, scene.sources, scene.objects, scene.target):
        h.update(arr.astype("<f4" if arr.dtype.kind == "f" else "<i8").tobytes())
    return h.hexdigest()


def run(saved=None):
    """Default replay rebuilds scenes and scores. A fresh fit also tests predictions."""
    torch.set_num_threads(1)
    trials = []
    for k, seed in enumerate(SEEDS):
        net = model.fit(seed) if saved is None else None
        trial = {"seed": seed, "scenes": {}}
        for condition in sim.SCENES:
            for count in sim.COUNTS:
                tag = f"{condition}/{count}"
                scene = sim.scene(count, condition)
                outcomes = {}
                for arm in ARMS:
                    if net is not None:
                        values = match(net, scene.cues, scene.images, arm)
                    for rule in RULES:
                        key = f"{arm}/{rule}"
                        if net is not None:
                            picks = select(values, rule, scene.images)
                        else:
                            prior = saved[k]["scenes"][tag]["runs"][key]["decisions"]
                            picks = np.asarray(prior)
                            if picks.dtype.kind != "i":
                                raise ValueError("expected integer choices")
                            picks = picks.astype(np.int64)
                        if condition == "twins" and not np.array_equal(
                            picks[::2], picks[1::2]
                        ):
                            raise ValueError(
                                "indistinguishable prefixes produced different decisions"
                            )
                        outcomes[key] = {
                            "decisions": picks.tolist(),
                            "metrics": score(scene, picks),
                        }
                trial["scenes"][tag] = {"sha256": fingerprint(scene), "runs": outcomes}
        trials.append(trial)
        if net is not None:
            print("Evaluated", seed, flush=True)
    return trials


def verify(trials, refit=False):
    expected = run(None if refit else trials)
    if expected != trials:
        raise ValueError("retrieval replay differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", type=Path)
    group.add_argument("--output", type=Path, default=OUT / "retrieval.json.gz")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as f:
            verify(json.load(f), args.refit)
        print("Verified", args.verify)
    elif args.refit:
        parser.error("--refit requires --verify")
    else:
        trials = run()
        payload = json.dumps(trials, separators=(",", ":"), allow_nan=False).encode()
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as f:
            f.write(gzip.compress(payload, mtime=0))
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
