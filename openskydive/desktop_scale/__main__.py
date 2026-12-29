"""Local-only entry points. A lock and the preceding stage's externally recorded digest are mandatory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

START = datetime.now(timezone.utc)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan").add_argument("--out", type=Path, required=True)
    sub.add_parser("status").add_argument("--out", type=Path, required=True)
    for name in ("synthetic", "pilot", "train", "evaluate", "bench", "all", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--lock", type=Path, required=True)
        p.add_argument("--sha256", required=True)
        if name not in ("synthetic", "report"):
            p.add_argument("--root", type=Path, required=True)
            p.add_argument("--until", required=True)
            p.add_argument("--exclusive", action="store_true", required=True,
                           help="Confirm externally scheduled exclusive GPU time")
        if name == "pilot":
            p.add_argument("--synthetic", type=Path, required=True)
            p.add_argument("--synthetic-sha256", required=True)
        if name in ("train", "all"):
            p.add_argument("--pilot", type=Path, required=True)
            p.add_argument("--pilot-sha256", required=True)
        if name in ("evaluate", "bench", "report"):
            p.add_argument("--train-sha256", required=True)
        if name == "report":
            p.add_argument("--evaluate-sha256", required=True)
            p.add_argument("--bench-sha256", required=True)
    return parser.parse_args()


def synthetic(args):
    import pytest
    import torch
    from .protocol import SCHEMA, fingerprint, protocol, require, save
    from .evidence import utc

    class Cases:
        """Reject empty, skipped, deselected or collection-only runs, even on exit code zero."""
        def __init__(self):
            self.selected, self.passed = [], []
            self.deselected = 0

        def pytest_collection_finish(self, session):
            self.selected = [item.nodeid for item in session.items]

        def pytest_deselected(self, items):
            self.deselected += len(items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed.append(report.nodeid)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    tests = sorted((Path(__file__).resolve().parents[2] / "tests").glob("test_desktop_scale*.py"))
    require(len(tests) > 0, "missing synthetic tests")
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ.pop("PYTEST_ADDOPTS", None)
    cases = Cases()
    rc = pytest.main(["-p", "no:cacheprovider", "-q", "--noconftest", "-o", "addopts=",
                      "--basetemp", str(out / "fixtures"), *(str(t) for t in tests)], plugins=[cases])
    if not rc and (not cases.selected or cases.deselected or cases.selected != cases.passed):
        rc = 1
    summary = dict(schema=SCHEMA, stage="synthetic", plan=args.sha256, exit_code=int(rc),
                   cases=cases.passed, count=len(cases.passed), torch=str(torch.__version__),
                   device="cpu", threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                   started_utc=START.isoformat(), finished_utc=utc().isoformat())
    if rc:
        save(out / "failure.json", dict(**summary, status="failed"))
        raise SystemExit(rc)
    require(fingerprint(protocol()) == args.sha256, "changed code during tests")
    print("synthetic", save(out / "result.json", dict(**summary, status="complete")), flush=True)


def pilot(args, until):
    from .evidence import Budget, Stage, configure
    from .protocol import SCHEMA, read_verified, require
    from .train import train_stage

    previous = read_verified(args.synthetic / "result.json", args.synthetic_sha256)
    require(previous["schema"] == SCHEMA and previous["stage"] == "synthetic"
            and previous["plan"] == args.sha256 and previous["status"] == "complete"
            and len(previous["cases"]) == previous["count"] > 0 and previous["device"] == "cpu"
            and previous["threads"] == previous["interop"] == 1
            and previous["exit_code"] == 0, "no matching successful synthetic run")
    env = configure()
    budget = Budget(START, until, pilot=True)
    with Stage(args.out, "pilot", args.sha256, budget, args.synthetic_sha256, env) as stage:
        summary = train_stage(stage, args.root, pilot=True)
        stage.complete(summary)
        print("projected seconds", round(summary["projection"]["projected_seconds"], 1),
              "admitted", summary["projection"]["admitted"], flush=True)


def train(args, until):
    from .checkpoints import verify_training
    from .evidence import Budget, Stage, configure, receipt
    from .protocol import require
    from .train import train_stage

    prior = receipt(args.pilot, args.pilot_sha256, "pilot", args.sha256)
    verify_training(args.pilot, prior, pilot=True)
    estimated = prior["summary"]["projection"]
    require(estimated["admitted"] is True and estimated["projected_seconds"] <= (until-START).total_seconds(),
            "re-register before training: insufficient budget")
    env = configure()
    require(env == prior["environment"], "environment drift since pilot")
    budget = Budget(START, until)
    args.out.mkdir(parents=True, exist_ok=False)
    with Stage(args.out / "train", "train", args.sha256, budget, args.pilot_sha256, env) as stage:
        return stage.complete(train_stage(stage, args.root, pilot=False))


def score(args, until, name, upstream):
    import torch
    from .bench import bench_stage
    from .checkpoints import verify_training
    from .evaluate import evaluate_stage
    from .evidence import Budget, Stage, configure, parse_time, receipt
    from .protocol import require

    path = args.out / "train"
    previous = receipt(path, upstream, "train", args.sha256)
    verify_training(path, previous)
    torch.cuda.empty_cache()
    env = configure()
    require(env == previous["environment"], "environment drift since training")
    budget = Budget(parse_time(previous["session_start"]), min(until, parse_time(previous["deadline_utc"])))
    run = evaluate_stage if name == "evaluate" else bench_stage
    with Stage(args.out / name, name, args.sha256, budget, upstream, env) as stage:
        return stage.complete(run(stage, args.root, previous))


def report(args, trained, evaluated, timed):
    from .checkpoints import verify_training
    from .evidence import parse_time, receipt
    from .protocol import SCHEMA, require, save

    ids = {"train": trained, "evaluate": evaluated, "bench": timed}
    records = {k: receipt(args.out / k, v, k, args.sha256) for k, v in ids.items()}
    baseline = records["train"]
    verify_training(args.out / "train", baseline)
    for name in ("evaluate", "bench"):
        stage = records[name]
        require(stage["upstream"] == trained and stage["session_start"] == baseline["session_start"]
                and stage["environment"] == baseline["environment"]
                and set(stage["summary"]["models"]) == set(baseline["summary"]["arms"]),
                "mixed study evidence")
    for name, arm in baseline["summary"]["arms"].items():
        models = records["evaluate"]["summary"]["models"][name]
        expected = {step: item["sha256"] for step, item in arm["checkpoints"].items()}
        require({s: m["checkpoint"] for s, m in models.items()} == expected
                and records["bench"]["summary"]["models"][name]["checkpoint"]
                == expected[max(expected, key=int)], "unmatched scoring checkpoint")
        for step, model in models.items():
            folder = f"{name}/{step}/"
            files = records["evaluate"]["files"]
            require(model["scores"] == files[folder + "scores.json"]["sha256"]
                    and all(files[folder + k + ".npz"] == v for k, v in model["files"].items()),
                    "changed scoring evidence")
        require(records["bench"]["summary"]["models"][name]["trace"]
                == records["bench"]["files"][name + ".npz"], "changed timing trace")
    sequence = sorted(records.values(), key=lambda r: parse_time(r["started_utc"]))
    require(sequence[0]["stage"] == "train" and all(parse_time(a["finished_utc"]) <= parse_time(b["started_utc"])
            for a, b in zip(sequence, sequence[1:])), "overlapping or out of order stages")
    end = parse_time(sequence[-1]["finished_utc"])
    require(end <= parse_time(baseline["deadline_utc"]), "over budget")
    record = dict(schema=SCHEMA, status="complete", plan=args.sha256, stage_receipts=ids,
                  elapsed_seconds=(end-parse_time(baseline["session_start"])).total_seconds(),
                  contrasts=records["evaluate"]["summary"]["contrasts"],
                  timing=records["bench"]["summary"]["models"])
    print("study", save(args.out / "study.json", record), flush=True)


def main():
    args = parse_args()
    sys.dont_write_bytecode = True
    if args.command in ("synthetic", "plan", "status", "report"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from .evidence import check_plan, parse_time, stage_state, utc
    from .protocol import protocol, require, save

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.command == "plan":
        print("plan", save(args.out, protocol()), flush=True)
        return
    if args.command == "status":
        for name in ("train", "evaluate", "bench"):
            print(name, stage_state(args.out / name))
        return
    check_plan(args.lock, args.sha256)
    if args.command == "synthetic":
        return synthetic(args)
    if args.command == "report":
        return report(args, args.train_sha256, args.evaluate_sha256, args.bench_sha256)
    until = parse_time(args.until)
    require(utc() < until and args.root.is_dir(), "expired deadline or missing input")
    if args.command == "pilot":
        return pilot(args, until)
    if args.command in ("train", "all"):
        trained = train(args, until)
        if args.command == "all":
            evaluated = score(args, until, "evaluate", trained)
            timed = score(args, until, "bench", trained)
            report(args, trained, evaluated, timed)
    else:
        score(args, until, args.command, args.train_sha256)


if __name__ == "__main__":
    main()
