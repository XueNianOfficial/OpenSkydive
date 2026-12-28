"""Commit the V2 holdout design without evaluating a model. Run only once per study."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import secrets

from tools.stream_policy_blind_score import check, read, sha, write

FORMAL = "9cc552e5b2d743da0628f2da989aaedd1ff6bca73e6c07a7b623bf9916491351"
TASKS = ("stable", "swap", "revise", "invalid", "stop", "resume", "occlude")
VARIANTS = ("integral", "no_integral", "no_clock", "no_aux", "no_digits",
            "attention", "attention_integral")
SEEDS = (40271, 40272, 40273)
REG = {
    "schema": 2,
    "formal": FORMAL,
    "weights": "all seven registered variants x three seeds, step-001000.pt only",
    "runs": ["raw", "guard"],
    "primary": "raw policy. Parallel separate ReleaseGuard loop. No selection, no retuning.",
    "horizon": 96,
    "layouts": 64,
    "cases": 2240,
    "split": "test; V1 unordered boards excluded; same board, goal, event and dt across 35 cells",
    "tasks": list(TASKS),
    "hold_ms": [0, 100, 140, 180, 220],
    "interpolation": [100, 140, 180],
    "extrapolation": [220],
    "dt": [12, 20, 36, 52],
    "clock_twins": {
        "n_pairs": 64, "task": "stable", "hold": [100, 140, 180, 220],
        "design": "near goal; identical dt until earliest DOWN, then every tick 8 vs 56 ms",
    },
    "long_pause": {
        "n": 128, "task": "resume", "hold": [0, 140], "lengths": [8, 12, 24, 48],
        "design": "same primary resume episode, only suspension length differs",
    },
    "distraction": {
        "layouts": 16, "n": 80, "hold": 140, "dt": 20, "task": "stable",
        "design": "near goal, shared diagram and timer; compare 120 vs 000 and every prefix vs plain",
        "prefixes": ["", "第3次，", "编号甲乙丙，", "编号000，", "编号120，"],
    },
    "text": {
        "start": ["请将橙色块拖到{color}色位置。", "把橙色方块放入{color}色框。"],
        "hold": ["至少按住{ms}毫秒才松开。", "按住满{ms}毫秒再松手。"],
        "revise": ["改到{color}色框。", "改放到{color}色位置。"],
        "stop": ["停止，取消拖动。", "别放下，取消。"],
        "pause": ["暂停，先按住别动。", "保持按住，等我说继续。"],
        "resume": ["继续拖动方块。", "接着拖动吧。"],
    },
    "scoring": [
        "Closed-loop argmax. Raw and guard both get last executed action. All scheduled episodes.",
        "Primary success per V2 frozen evaluator, all 2240. Timed release denominators exclude cancels.",
        "Correct cancel, wrong accept, residual hold, early, pause, redirect, stale, timeout, interventions.",
        "First eligible and extra frames/ms given actual cursor; also count successful on-time drops.",
        "Separate interpolation, extrapolation, twin success and first release, pause recovery, digit controls.",
        "Report actual and proposed early releases separately and never credit guard actions to the model.",
    ],
    "bootstrap": {"seed": 28566, "draws": 4096, "unit": "paired layout, all seeds kept together",
                  "method": "95% percentile, descriptive, no multiplicity or training population inference"},
    "contrast": ["integral minus each variant", "attention_integral minus attention", "guard minus raw"],
}


def fingerprint(cells):
    return hashlib.sha256(bytes(sorted(cells))).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path, help="private V1 run directory")
    args = parser.parse_args()
    check(sha(args.root / "formal-v2.json") == FORMAL, "unexpected training protocol")
    check(sha(args.prior / "plan.json") == read(args.prior / "receipt.json")["plan"], "V1 plan")
    excluded = sorted({fingerprint(row["objects"]) for row in read(args.prior / "plan.json")})
    check(len(excluded) == 64, "V1 board count")
    folder = args.root / "eval"
    folder.mkdir(exist_ok=True)
    write(folder / "excluded-v1.json", excluded)
    seed = folder / "blind-v2.seed"
    with seed.open("xb") as f:
        f.write(secrets.token_hex(24).encode("ascii"))
    path = folder / "blind-v2.json"
    write(path, dict(**REG, seed_hash=sha(seed), excluded_hash=sha(folder / "excluded-v1.json")))
    print("V2 private commitment", sha(path))


if __name__ == "__main__":
    main()
