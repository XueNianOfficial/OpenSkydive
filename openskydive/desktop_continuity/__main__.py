"""Perform one offline V2 preparation, publication or audit phase."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main():
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "publish", "audit"))
    parser.add_argument("root", type=Path, help="local public study root containing sources and continuity")
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=4)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.phase == "prepare":
        from .pipeline import prepare

        prepare(root, args.jobs)
    elif args.phase == "publish":
        from .pipeline import publish

        publish(root)
    else:
        from .audit import audit

        audit(root)


if __name__ == "__main__":
    main()
