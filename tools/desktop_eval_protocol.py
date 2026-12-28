"""Desktop V1 blind protocol. Registration reads only the data team's metadata receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKING = "91578fb94231b511beca54c3ac3a0f0f6b93c28fc0fafc33d77fb20f4b197d49"
AUDIT = "ee4954db9ce228f2c335fbf3e59d7cc5d32cc3cf29d72555b7864936a802fac7"
CLASSES = ("click", "double_click", "right_click", "drag", "scroll", "type", "key", "move", "stop")
COORDINATE = frozenset(("click", "double_click", "right_click", "drag", "scroll", "move"))
SIZES = ("small", "medium", "large")
MODES = ("plain", "mixed")
SEEDS = (51271, 51272)
SPLITS = ("train", "dev", "test")
BUNDLES = ("agentnet", "video")
SHAPE = (224, 384, 3)
GRID = (14, 24)
AGENT = ("full", "black", "shuffle", "no_history", "no_previous", "stale")
VIDEO = ("full", "swap", "copy_current", "fixed_dt")
KEYS = tuple(f"desktop-v1-{seed}-{size}-{m}" for seed in SEEDS for size in SIZES for m in MODES)
DRAWS, BOOT_SEED = 2048, 851272
BATCH, HOT = 32, 34
PROTOCOL = {
    "schema": "desktop_eval_v1",
    "data": WORKING,
    "audit": AUDIT,
    "population": "immutable existing splits; include all test rows and all strict video triplets",
    "cohort": list(KEYS),
    "selection": "all 12 last steps of one formally registered equal update budget, no selection",
    "constraints": [
        "No execution of corpus contents. No score-driven tuning or resplit.",
        "Test only after approval, data and model receipts frozen. Dev and synthetic checks only before.",
        "IDs, groups, applications, OS, box, labels, next frame and future interval never enter the network.",
        "Preserve large source component intact. Report source mix and train baselines without it.",
    ],
    "agent": {
        "modes": list(AGENT),
        "classes": list(CLASSES),
        "inputs": [
            "RGB uint8 current and only immediate prior within trajectory. Missing prior zero/invalid. dt=0.",
            "Sanitized task UTF8 complete prefix <=256 bytes +1. Up to 8 strictly prior actions.",
            "Unknown previous actions masked as zero. Raw action history can include unavailable images.",
        ],
        "slices": ["all", "has/without previous image", "unknown/known/empty history",
                   "visible/masked instruction", "OS", "true action", "trajectory mean"],
        "metrics": [
            "Accuracy, macro recall and F1 over true classes with support. Full confusion matrix.",
            "Coordinate targets only. Mean absolute x,y error on normalized padded canvas.",
            "Euclidean hit <=.05 and <=.1. Joint hits additionally require correct argmax action.",
            "No execution, no exact keys, drag pickup only. No claim of task success.",
        ],
        "baselines": [
            "Training majority with center (.5,.5) and training modal 48x28 cell center",
            "Repeat last action, or predict via training transition mode given previous action",
            "Continue latest valid historical coordinate. Missing last action/point falls back to majority/hotspot.",
            "No output masking. Ties broken by ascending label index or row-major cell.",
        ],
        "diagnostics": [
            "black both RGBs; cyclic derangement of unique nonempty visible prompts; clear action prefix;",
            "invalidate and clear previous; stale substitutes prior for current, scored only if adjacent",
        ],
    },
    "video": {
        "modes": list(VIDEO),
        "inputs": "consecutive t-1,t same recording, dt=(PTS_t-PTS_prev)*1000. No instruction or action.",
        "labels": "14x24 image grid of channelwise |RGB_t+1 - RGB_t| averaged over 16x16x3 /255",
        "metrics": [
            "All-triple frame-weighted mean absolute grid error and nonstatic MAE.",
            "Nonstatic iff channelwise RGB absolute difference over entire canvas averages >=2/255.",
            "Nonstatic localization: predicted peak belongs to top 34/336 truth cells, fractional for both ties.",
            "Per-video, per-app and macro recording means. Report true future PTS gaps for analysis only.",
        ],
        "baselines": ["copy last image = zero", "repeat last absolute change", "train mean change map"],
        "diagnostics": ["swap t-1,t", "show t twice", "replace past gap with 1000ms"],
    },
    "statistics": {
        "unit": "joint source component across both corpora, sampled within benchmark; seeds matched",
        "draws": DRAWS, "seed": BOOT_SEED,
        "interval": "paired 95% percentiles, descriptive, no multiplicity adjustment or seed extrapolation",
        "contrasts": ["mixed - plain", "medium - small", "large - medium", "full - intervention",
                      "full - simple baselines"],
    },
    "latency": {
        "batch": 1, "sample": "fixed 256 dev rows, hash order, 64 prior warmups per checkpoint",
        "protocol": "serialized forward. CUDA events per stage in separate instrumented pass. Wall total synchronized.",
        "stages": ["visual (both images)", "language", "memory", "heads", "total"],
        "percentiles": [50, 95], "excludes": "loading, CPU encoding, H2D/D2H, capture and actual input",
    },
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def write(path, value):
    b = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False).encode("utf-8") + b"\n"
    with Path(path).open("xb") as f:
        f.write(b)


def registered(root):
    data = root / "data-reports"
    check(sha(data / "working-set.json") == WORKING and sha(data / "audit.json") == AUDIT,
          "changed corpus metadata")
    check(read(data / "audit.json")["passed"] is True, "unaccepted corpus")
    work = read(data / "working-set.json")
    return dict(**PROTOCOL, files={k: work[k]["sha256"] for k in BUNDLES},
                largest_component=work["largest_component_rows"][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    path = root / "eval/desktop-v1.json"
    path.parent.mkdir(exist_ok=True)
    write(path, registered(root))
    print("registered", sha(path))


if __name__ == "__main__":
    main()
