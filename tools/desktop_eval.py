"""Single-stage CLI. No implicit training, GPU jobs or test access when locking tools."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from tools import (
    desktop_eval_audit as audit,
    desktop_eval_capture as capture,
    desktop_eval_history as history,
    desktop_eval_latency as latency,
    desktop_eval_score as score,
)
from tools.desktop_eval_protocol import ROOT, check, read, sha, write


def lock():
    paths = sorted(p for pattern in ("tools/desktop_eval*.py", "tests/test_desktop_eval*.py",
                                      "research/DESKTOP_EVAL.md", "research/DESKTOP_EVAL_HISTORY_v1.json") for p in ROOT.glob(pattern)
                   if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def invoke(module, *args):
    original = sys.argv
    try:
        sys.argv = [module.__name__, *map(str, args)]
        module.main()
    finally:
        sys.argv = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "check", "seal", "audit", "capture", "score",
                                    "recount", "history-capture", "history-score", "latency"))
    p.add_argument("root", type=Path)
    p.add_argument("--report-sha256")
    p.add_argument("--name", default="desktop-v1")
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "run name")
    base = args.root / "eval"
    run = base / args.name
    proof = base / "desktop-tools-v1.json"
    if args.stage == "lock":
        audit.check_registration(args.root)
        write(proof, lock())
        print("tools", sha(proof))
        return
    check(read(proof) == lock(), "evaluation tools changed")
    target = [args.root, "--name", args.name]
    if args.stage == "check":
        print("verified", sha(proof))
    elif args.stage in ("seal", "capture"):
        report = args.report_sha256 if args.stage == "seal" else read(run / "seal.json")["report"]
        check(report is not None, "verified report hash required")
        invoke(capture, args.stage, *target, "--formal-sha256", capture.FORMAL, "--report-sha256", report)
    elif args.stage == "audit":
        invoke(audit, *target)
    elif args.stage == "latency":
        invoke(latency, *target)
    elif args.stage.startswith("history-"):
        invoke(history, args.stage.split("-")[1], *target)
    elif args.stage == "score":
        invoke(score, run)
    else:
        invoke(score, run, "--out", run / "recount")
        for file, expected in read(run / "scores/checksums.json").items():
            check(expected == sha(run / "scores" / file) == sha(run / "recount" / file),
                  "recount differs")
        print("independent recount matches byte-for-byte")


if __name__ == "__main__":
    main()
