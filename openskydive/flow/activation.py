"""Event-triggered dual-rate GRU evaluation over frozen arrival streams."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import activation_timing as timing
from . import deadlines, delivery, evidence_policy
from .activation_stream import MODES, ActivationStream
from .deadline_score import STEP_US, _windows, score
from .deadline_stream import build
from .resume_model import ResumeStream


class RawStream:
    reused = False
    executed = True

    def __init__(self, net):
        self.stream = ResumeStream(net)

    def step(self, obs, now, source):
        return self.stream.step(obs)


ARCHIVE = Path(__file__).resolve().parents[2] / "research/flow/deadlines.json.gz"
PARENT = "b7d439e97182ff98cbd271523d1c0c180452c786e085b41d015ab0d87c7cb4e7"
LAG = 8000
LIMITS = {"refresh16": 16000, "refresh32": 32000, "refresh64": 64000}
ARMS = (*MODES, *LIMITS)


def episodes(data, times, sources):
    """Slice away padding. No model gets a sequence length or future frame."""
    frames = torch.from_numpy(data)
    return [
        [
            (frames[i, j], int(t), int(sources[i, j]))
            for j, t in enumerate(row)
            if t >= 0
        ]
        for i, row in enumerate(times)
    ]


def state_equal(a, b):
    if len(a.parents) != len(b.parents):
        return False
    return all(
        l is r or (l is not None and r is not None and torch.equal(l, r))
        for l, r in zip(
            (a.fast, a.slow, a.active, *a.parents),
            (b.fast, b.slow, b.active, *b.parents),
            strict=True,
        )
    )


def streams(net):
    return {
        **{name: ActivationStream(net, name) for name in MODES},
        **{
            name: ActivationStream(net, "skip", max_reuse_us=limit)
            for name, limit in LIMITS.items()
        },
    }


@torch.inference_mode()
def infer(net, batch):
    """Check the compute-and-discard control on every transition."""
    result = {name: [] for name in ARMS}
    diagnostics = Counter()
    for episode in batch:
        agents = streams(net)
        codes = {name: bytearray() for name in ARMS}
        diverged = False
        for obs, now, source in episode:
            pred = {k: a.step(obs, now, source) for k, a in agents.items()}
            if not torch.equal(pred["masked"], pred["skip"]) or not state_equal(
                agents["masked"].stream, agents["skip"].stream
            ):
                raise ValueError("masked and skipped trajectories differ")
            if not torch.equal(agents["skip"].stream.fast, agents["full"].stream.fast):
                diagnostics["different_fast_steps"] += 1
                if not diverged:
                    diagnostics["episodes_with_different_fast"] += 1
                    diverged = True
            for name, agent in agents.items():
                codes[name].append(
                    int(pred[name].argmax()) + 8 * agent.reused + 16 * agent.executed
                )
        for name, raw in codes.items():
            result[name].append(raw.hex())
    return {"steps": result, "diagnostics": dict(diagnostics)}


def validate_codes(data, times, sources, records):
    """Reconstruct routing from inputs only, independently of the recurrent API."""
    if set(records) != set(ARMS):
        raise ValueError("incomplete controls")
    valid = times >= 0
    pulse = data[:, :, 8:].any(-1)
    same = np.zeros_like(valid)
    same[:, 1:] = np.all(data[:, 1:, :4] == data[:, :-1, :4], axis=2)
    eligible = same & (~pulse) & (sources >= 0)
    eligible[:, 1:] &= sources[:, :-1] >= 0
    actions = {}
    masks = {}
    for name in ARMS:
        raw = np.zeros(times.shape, dtype=np.uint8)
        for i, (row, code) in enumerate(zip(valid, records[name], strict=True)):
            record = np.frombuffer(bytes.fromhex(code), np.uint8)
            if (
                len(record) != row.sum()
                or (record >= 32).any()
                or ((record & 7) > 4).any()
            ):
                raise ValueError("invalid action stream")
            raw[i, row] = record
        reuse = (raw & 8) > 0
        expected = (same if name == "blind" else eligible) & valid
        if name == "ignore_command":
            expected = same & valid & (sources >= 0)
            expected[:, 1:] &= sources[:, :-1] >= 0
        if name == "ignore_source":
            expected = same & valid & (~pulse)
        if name == "full":
            expected[:] = False
        if name in LIMITS:
            last = np.full(len(data), -1, dtype=np.int64)
            for j in range(times.shape[1]):
                expected[:, j] &= (times[:, j] - last) < LIMITS[name]
                update = valid[:, j] & ~expected[:, j]
                last[update] = times[update, j]
        execute = valid if name == "masked" else valid & ~reuse
        if not np.array_equal(reuse, expected) or not np.array_equal(
            (raw & 16) != 0, execute
        ):
            raise ValueError("unexpected activation flag")
        action = raw & 7
        if np.any(reuse[:, 1:] & (action[:, 1:] != action[:, :-1])):
            raise ValueError("reused logits changed action")
        actions[name] = action
        masks[name] = (reuse, execute)
    if not np.array_equal(actions["skip"], actions["masked"]):
        raise ValueError("masked control mismatch")
    return actions, masks


def complete_counts(x, y, items):
    """All windows vs all actual opportunities with no errors, per episode."""
    windows = _windows(x, y)
    total = np.zeros(len(x), dtype=int)
    possible = total.copy()
    correct = total.copy()
    unsafe = total.copy()
    for (i, _), (_, first) in windows.items():
        total[i] += 1
        possible[i] += int(first is not None)
    for i, start, at, _, action in items:
        due = at + LAG
        if due >= windows[i, start][0]:
            continue
        if y[i, due // STEP_US] == action:
            correct[i] += 1
        else:
            unsafe[i] += 1
    return {
        "episodes": len(x),
        "all_resumes": int((correct == total).sum()),
        "all_opportunities": int(((correct == possible) & (unsafe == 0)).sum()),
        "empty": int((possible == 0).sum()),
    }


def evaluate(x, y, packed, records, baseline):
    data, times, sources = packed
    actions, masks = validate_codes(*packed, records)
    valid = times >= 0
    for row, mask, frozen in zip(
        actions["full"], valid, baseline["arrival_actions"], strict=True
    ):
        if "".join(".ABCD"[v] for v in row[mask]) != frozen[: int(mask.sum())]:
            raise ValueError("full path differs from frozen actions")
    scores = {}
    for name, action in actions.items():
        items = deadlines.proposals(data, times, sources, action, "arrival")
        metrics = score(x, y, items, LAG)
        if name == "full" and (
            items != baseline["arrival"]["proposals"]
            or metrics != baseline["arrival"]["scores"][str(LAG)]
        ):
            raise ValueError("arrival baseline discrepancy")
        reuse, execute = masks[name]
        scores[name] = {
            "scores": metrics,
            "proposals": items,
            "counts": {
                **complete_counts(x, y, items),
                "decisions": int(valid.sum()),
                "executed": int(execute.sum()),
                "reused": int(reuse.sum()),
                "reused_age_over_30ms": int(
                    (reuse & ((times - sources) > 30000) & (sources >= 0)).sum()
                ),
                "missed_commands": int((reuse & data[:, :, 8:].any(-1)).sum()),
                "action_changes": int((action != actions["full"]).sum()),
            },
        }
    return scores


def groups(seed, visual, schedules, parent, net=None, stored=None):
    result = {}
    benchmark = []
    for world, x, y in delivery.worlds():
        obs = delivery.visual(x, visual)
        for name, track in schedules.items():
            key = f"{world}/{name}"
            packed = build(obs, track, "arrival")
            if net is not None:
                batch = episodes(*packed)
                if seed == 5191:
                    benchmark.extend(batch[:2])
                run = infer(net, batch)
            else:
                run = {k: stored[key][k] for k in ("steps", "diagnostics")}
            run["metrics"] = evaluate(x, y, packed, run["steps"], parent[key])
            result[key] = run
    return result, benchmark


def execute(saved=None, refit=False):
    raw = ARCHIVE.read_bytes()
    if sha256(raw).hexdigest() != PARENT:
        raise ValueError("wrong baseline")
    torch.set_num_threads(1)
    runs = []
    reference = json.loads(gzip.decompress(raw))["runs"]
    for i, ((seed, visual, _, clocks), parent) in enumerate(
        zip(deadlines.experiments(), reference, strict=True)
    ):
        if parent["seed"] != seed:
            raise ValueError("wrong baseline seed")
        old = None if saved is None else saved["runs"][i]["groups"]
        net = evidence_policy.fit(seed, True) if saved is None or refit else None
        result, benchmark = groups(seed, visual, clocks, parent["groups"], net, old)
        runs.append({"seed": seed, "groups": result})
        print("Completed", seed, flush=True)
        if i == 0 and net is not None:
            measure_inputs = benchmark
            main_net = net
    report = {"schema": 1, "prior": PARENT, "runs": runs}
    if saved is not None and encode(saved) != encode(report):
        raise ValueError("changed replay")
    if saved is None or refit:
        return report, measure_inputs, main_net
    return report, None, None


def totals(trial):
    result = {m: Counter() for m in ARMS}
    for group in trial["groups"].values():
        for name, row in group["metrics"].items():
            result[name].update(row["counts"])
            result[name].update(
                {k: v for k, v in row["scores"].items() if type(v) is int}
            )
    return result


def encode(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def load(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def save(file, obj):
    with file.open("xb") as f:
        f.write(gzip.compress(encode(obj), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument("--measure", type=Path)
    clock.add_argument("--report", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    saved = load(args.verify) if args.verify else None
    data, sample, net = execute(saved, args.refit or args.measure or args.report)
    if args.output:
        save(args.output, data)
    for trial in data["runs"]:
        print(
            trial["seed"],
            "executed changed correct false wrong cancelled within30 all_opportunities",
        )
        for name, m in totals(trial).items():
            print(
                name,
                *(
                    m[k]
                    for k in (
                        "executed",
                        "action_changes",
                        "correct",
                        "false_actions",
                        "wrong_target",
                        "cancelled",
                        "within_30ms",
                        "all_opportunities",
                    )
                ),
            )
    if args.measure or args.report:

        def factory(mode):
            if mode == "raw":
                return RawStream(net)
            if mode in LIMITS:
                return ActivationStream(net, "skip", max_reuse_us=LIMITS[mode])
            return ActivationStream(net, mode)

        if args.measure:
            traces = timing.measure(sample, factory)
            save(args.measure, traces)
        else:
            traces = load(args.report)
        print(timing.report(sample, factory, traces))


if __name__ == "__main__":
    main()
