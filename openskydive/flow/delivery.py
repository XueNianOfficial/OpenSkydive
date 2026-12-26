"""Replay measured video delivery clocks against a synthetic, independently timed task."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import affordance as af
from . import delivery_model as dm
from . import evidence as ev
from .delivery_trace import schedules

PRIOR = ev.DATA / "reconfirm.json.gz"


def worlds():
    x, y = af.histories()["warm"]
    yield "rapid", x, y
    for i, name in enumerate(dm.WORLDS[1:]):
        inputs = dm.render(958234 + i, x, name)
        yield name, inputs, np.stack([ev.resume_cases._targets(row) for row in inputs])


def visual(x, trial):
    # Fixed pre-roll reference, then use the local illumination challenge.
    table = af.unpack(trial["results"]["local"]["band"]["bits"])
    first = af.unpack(trial["results"]["opaque"]["band"]["bits"])
    obs = ev.render_history(x, table)
    obs[:, 0] = ev.render_history(x[:, :1], first)[:, 0]
    return obs


def measures(x, y, actions):
    s = ev.resume_cases.score(x, y, actions)
    fields = (
        "exact",
        "correct_frames",
        "false_actions",
        "missed_actions",
        "wrong_target",
        "resume_false_actions",
        "resume_hidden_total",
        "first_visible_correct",
        "first_visible_total",
    )
    return {
        **{k: s[k] for k in fields},
        "required_actions": int((y != 0).sum()),
        "cost": dm.WEIGHT * (s["false_actions"] + s["wrong_target"])
        + s["missed_actions"],
    }


def prior_runs():
    with gzip.open(PRIOR, "rt") as f:
        return json.load(f)["runs"]


def encode(bits):
    return np.packbits(bits.astype(bool)).tobytes().hex()


def decode(s, shape):
    a = np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))
    if a.size != np.prod(shape):
        raise ValueError("wrong visual bit count")
    return a.reshape(shape).astype(np.float32)


def run():
    torch.set_num_threads(1)
    traces = schedules()
    report = {"visual_archive": ev.sha256(PRIOR.read_bytes()).hexdigest(), "runs": []}
    for seed, prior in zip(ev.mr.TRAIN_SEEDS, prior_runs(), strict=True):
        model = ev.policy.fit(seed, True)
        heads = {k: dm.train(seed, k == "timed") for k in ("gru", "timed")}
        trial = {"seed": seed, "worlds": {}}
        report["runs"].append(trial)
        for name, x, y in worlds():
            obs = visual(x, prior)
            group = {}
            for key, trace in traces.items():
                rules = {}
                for rule in dm.RULES:
                    bits = dm.available(obs, trace, rule, heads)
                    data = obs.copy()
                    data[:, :, :4] = bits
                    actions = ev.infer(model, data)
                    rules[rule] = {
                        "bits": encode(bits),
                        "actions": ev.mr.codes(actions),
                        "score": measures(x, y, actions),
                    }
                group[key] = rules
                print(
                    seed,
                    name,
                    key,
                    [v["score"]["cost"] for v in rules.values()],
                    flush=True,
                )
            trial["worlds"][name] = group
    return report


def verify(report, retrain=False):
    if report["visual_archive"] != ev.sha256(PRIOR.read_bytes()).hexdigest():
        raise ValueError("visual archive changed")
    traces = schedules()
    for seed, trial, prior in zip(
        ev.mr.TRAIN_SEEDS, report["runs"], prior_runs(), strict=True
    ):
        if (
            seed != trial["seed"]
            or seed != prior["seed"]
            or set(trial["worlds"]) != set(dm.WORLDS)
        ):
            raise ValueError("unmatched trial")
        matched = {}
        for name, x, y in worlds():
            obs = visual(x, prior)
            group = trial["worlds"][name]
            if set(group) != set(traces):
                raise ValueError("trace set changed")
            for key, track in traces.items():
                entries = group[key]
                if set(entries) != set(dm.RULES):
                    raise ValueError("missing filter")
                newest = dm.available(obs, track, "newest", {})
                for rule, record in entries.items():
                    bits = decode(record["bits"], newest.shape)
                    if rule in ("timed", "gru"):
                        if np.any(bits > newest):
                            raise ValueError("unobserved positive bit")
                    elif not np.array_equal(bits, dm.available(obs, track, rule, {})):
                        raise ValueError("incorrect clock control")
                    data = obs.copy()
                    data[:, :, :4] = bits
                    actions = ev.control.decisions(record["actions"])
                    if record["score"] != measures(x, y, actions):
                        raise ValueError("wrong score")
                    for sequence, row in zip(data, record["actions"], strict=True):
                        if matched.setdefault(sequence.tobytes(), row) != row:
                            raise ValueError(
                                "different decisions on identical observations"
                            )
    if retrain and run() != report:
        raise ValueError("complete refit differs from archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "delivery.json.gz")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as f:
            verify(json.load(f), args.refit)
        print("Verified clocks, scores and visual controls")
        return
    if args.refit or args.output.resolve() == PRIOR.resolve():
        parser.error("use --refit with --verify, and keep inputs separate")
    report = run()
    verify(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
