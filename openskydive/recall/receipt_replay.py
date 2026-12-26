"""Recompute memory proposals from recorded features, without sending events."""

import argparse
import json
from pathlib import Path

import torch

from ..atlas import NAMES
from ..relay import APPS
from . import COMMANDS, OUT, Session
from .receipt_probe import load_policy
from .train import digest


def proposals(trial, net, gate):
    trace = trial["trace"]
    a = trace["actions"][0]
    check = a["checks"][-1] if a["checks"] else None
    # Only the benchmark's on-demand frames are used here. Paired journal
    # observations may be cached and must go through verified.validate().
    scores = {r["seq"]: torch.tensor(r["scores"]) for r in trace["readings"]}
    terminal = scores[check["seq"]] if check else None
    results = {}
    # Keep the observations and network identical. Change only write eligibility.
    count = {
        "visual_twice": 2,
        "visual_once": 1,
        "accept_once": int(check is not None and check["verdict"] == "accept"),
        "verified": int(trial["decision"] == "committed"),
    }
    for arm, repeats in count.items():
        memory = Session(net, readonly_idle=True, save_gate=gate)
        for i, cmd in enumerate((1, 2, 3, 5), start=1):
            memory.advance(scores[i], COMMANDS[cmd])
        for _ in range(repeats if terminal is not None else 0):
            memory.advance(terminal, "")
        logits = memory.advance(scores[max(scores)], COMMANDS[6])
        results[arm] = logits.argmax().item()
        if arm in ("visual_twice", "verified"):
            recorded = trial["arms"]["visual" if arm == "visual_twice" else "verified"]
            torch.testing.assert_close(
                logits, torch.tensor(recorded["logits"]), atol=1e-5, rtol=1e-5
            )
    return results


def analyze(report, net, gate):
    summary = {}
    records = []
    for trial in report["trials"]:
        pred = proposals(trial, net, gate)
        records.append({"run": trial["trace"]["run"], "predictions": pred})
        stats = summary.setdefault(trial["condition"], dict.fromkeys(pred, 0))
        for k, v in pred.items():
            stats[k] += int(v == APPS.index(trial["expected"]))
    return {"summary": summary, "records": records}


def export(report, folder):
    for trial in report["trials"]:
        trace = trial["trace"]
        for image in trace["captures"]:
            path = folder / trace["run"] / f"{image['seq']}.jpg"
            if not path.is_file():
                raise FileNotFoundError(path)
    template = (
        Path(__file__).with_name("receipt_viewer.html").read_text(encoding="utf8")
    )
    packed = json.dumps(
        {"names": [*NAMES, "等待"], "trials": report["trials"]},
        ensure_ascii=False,
        allow_nan=False,
    )
    (folder / "index.html").write_text(
        template.replace("/*DATA*/", packed.replace("<", "\\u003c")), encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-eight", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    prefix = "receipt-eight" if args.legacy_eight else "receipt-probe"
    report = json.loads((OUT / f"{prefix}.json").read_text(encoding="utf8"))
    for key, path in (("policy", "hybrid.pt"), ("gate", "gate.pt")):
        if digest(OUT / path) != report["weights"][key]:
            raise ValueError("weights differ from the recorded run")
    result = analyze(report, *load_policy())
    print(result["summary"])
    (OUT / f"{prefix}-ablation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    if not args.legacy_eight:
        export(report, OUT / "receipts")


if __name__ == "__main__":
    main()
