"""Independent local CPU replay, including discarded candidates and the original RGB."""

import argparse
import copy
from collections import Counter
from functools import lru_cache
from hashlib import sha256

import cv2
import numpy as np
import torch

from ..paired.evidence import require, run_path
from ..recall import COMMANDS, Session
from .archive import archived
from .models import cpu_models


def compare(actual, stored, name):
    require(np.allclose(actual, stored, rtol=1e-5, atol=1e-5), f"{name} output changed")


@torch.inference_mode()
def candidates(row, nets):
    """Recover the pre-revision state for a candidate that never entered live history."""
    readings = {o["seq"]: o for o in row["readings"]}

    def scores(seq):
        return torch.tensor(readings[readings[seq]["source"]]["scores"])

    events = [(c["start"], c) for c in row["commands"] if c["purpose"] != "receipt"]
    events.extend(
        (t["delivery"]["worker_start"], t)
        for t in row["transactions"]
        if t["delivery"] and "worker_start" in t["delivery"]
    )
    state = Session(nets["delta"], readonly_idle=True)
    count = Counter()
    for _, event in sorted(events, key=lambda x: x[0]):
        if "purpose" in event:
            out = state.advance(scores(event["seq"]), COMMANDS[event["event"]])
            compare(out, event["logits"], "live command")
            count["commands"] += 1
        else:
            delivery = event["delivery"]
            terminal = row["actions"][event["ordinal"]]["checks"][-1]
            p = scores(terminal["seq"])
            compare(nets["gate"](p), delivery["gate_logits"], "visual gate")
            candidate = copy.copy(state)
            compare(
                candidate.advance(p, COMMANDS[1]),
                delivery["candidate_logits"],
                "candidate",
            )
            if delivery["result"] == "committed":
                state = candidate
                count["committed_candidates"] += 1
            else:
                count["discarded_candidates"] += 1
    require(state.tick == row["ticks"], "policy tick count")
    return count


@torch.inference_mode()
def verify(name, models, *, pixels=True):
    meta, rows, _ = archived(name, models)
    counts = Counter()
    folder = run_path(name) / "images"

    @lru_cache(maxsize=12)
    def rgb(key):
        frame = cv2.imread(str(folder / (key + ".png")), cv2.IMREAD_COLOR)
        require(frame is not None, "missing local RGB")
        image = np.ascontiguousarray(frame[:, :, ::-1])
        require(sha256(image).hexdigest() == key, "changed local RGB")
        return image

    @lru_cache(maxsize=512)
    def predict(key):
        return models.vision.see(rgb(key))

    for row in rows:
        counts.update(candidates(row, models.nets))
        counts["shadow_outputs"] += sum(map(len, row["shadow"].values()))
        if not pixels:
            continue
        hashes = {f["seq"]: f["rgb"] for f in row["captures"]}
        views = {}
        for reading in row["readings"]:
            seq = reading["seq"]
            if seq == reading["source"]:
                view = predict(hashes[seq])
                compare(view.scores, reading["scores"], "Reader confidence")
                require(view.cells.tolist() == reading["cells"], "Reader cells changed")
                counts["predictions"] += 1
                views[seq] = view
            else:
                views[seq] = views[reading["source"]]
        for a in row["actions"]:
            before = a.get("draft_seq", a["seq"])
            for c in a["checks"]:
                after = c["seq"]
                _, p = models.vision.judge(
                    views[before], views[after], a["goal"], a["kind"]
                )
                compare(p, c["raw"], "Effect")
                counts["effects"] += 1
                if "mismatch" in c:
                    predicted = models.vision.receipt.changed(
                        rgb(hashes[before]), rgb(hashes[after])
                    )
                    compare(predicted, c["mismatch"], "Receipt")
                    counts["comparisons"] += 1
    require(not torch.cuda.is_initialized(), "unexpected CUDA context")
    return {
        "archive": name,
        "sessions": meta["postflight"]["sessions"],
        "reader_forwards": predict.cache_info().misses,
        **counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument(
        "--scores-only",
        action="store_true",
        help="use published Reader scores when the local RGB is unavailable",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = cpu_models()
    for name in args.ids:
        print(verify(name, models, pixels=not args.scores_only))
