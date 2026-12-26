"""Causal contrast compensation and reacquisition on simulated Flow histories."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import affordance as af
from . import affordance_model as am
from . import evidence as ev
from . import reconfirm_gap as gaps

SHIFT = ev.DATA / "shift.json"
SCENES = (*af.SCENARIOS, "global", "local", "light")
RULES = ("paired", "screen", "band")
LOSSES = ("hold", "wait", "confirm")


def features(reference, current, span_ref, span, rule):
    """Use scene pixels to estimate gain, without calibration metadata."""
    if rule == "paired":
        return am.inputs("paired", reference, current)
    column = {"screen": 0, "band": 1}[rule]
    before = span_ref[..., column]
    now = span[..., column]
    ok = (before > 0) & (now > 0)
    ratio = np.divide(before, now, out=np.ones_like(now), where=ok)
    corrected = current * np.clip(ratio[..., None], 0.5, 2.0)
    return am.inputs("paired", reference, corrected)


@torch.inference_mode()
def tables_for(head, data, fold):
    tables = {}
    for name in SCENES:
        cold = name == "cold"
        style = "unseen_disabled" if cold else name
        frames, spans = data[style]
        ref, ref_spans = data[style if cold else "opaque"]
        pos = 0 if cold else -1
        now = am.contrast(frames[fold])
        anchor = np.broadcast_to(am.contrast(ref[fold, pos])[:, None], now.shape)
        before = ref_spans[fold, pos][:, None]
        tables[name] = {}
        for rule in RULES:
            x = features(anchor, now, before, spans[fold], rule)
            tables[name][rule] = head(torch.from_numpy(x)).squeeze(-1).numpy() >= 0
    return tables


def crossfit(data, seed):
    tables = {name: {} for name in SCENES}
    patches = {k: data[k][0] for k in am.TRAIN_STYLES}
    for i in range(2):
        test = slice(16 * i, 16 * (1 + i))
        train = slice(16 * (1 - i), 16 * (2 - i))
        _, heads = am.fit_fold(patches, seed, train)
        results = tables_for(heads["paired"], data, test)
        for name, group in results.items():
            for rule, chunk in group.items():
                tables[name].setdefault(rule, np.zeros((32, 16, 4), bool))[test] = chunk
    return tables


def history(x, tables, name, rule):
    obs = ev.render_history(x, tables[name][rule])
    if name in ("drift", "faint", "global", "local", "light"):
        obs[:, 0] = ev.render_history(x[:, :1], tables["opaque"][rule])[:, 0]
    return obs


def cases(suites, tables):
    for name in SCENES:
        x, y = suites["cold" if name == "cold" else "warm"]
        for rule in RULES:
            obs = history(x, tables, name, rule)
            yield name, rule, x, y, obs, None
        if name in ("unseen_disabled", "global", "local", "light"):
            missing = gaps.lost(x)
            obs = history(x, tables, name, "band")
            for rule in LOSSES:
                yield name, rule, x, y, gaps.observe(obs, missing, rule), missing


def score(x, y, actions, obs, missing):
    if missing is not None:
        return gaps.score(x, y, actions, missing)
    return ev.assess(x, y, obs, actions)["raw"]


def run(extra):
    from . import reconfirm_scale

    torch.set_num_threads(1)
    data = reconfirm_scale.load(af.ORIGINAL, SHIFT, extra)
    report = {"banks": [ev.digest(p) for p in (af.ORIGINAL, SHIFT, extra)], "runs": []}
    suites = af.histories()
    for seed in ev.mr.TRAIN_SEEDS:
        tables = crossfit(data, seed)
        model = ev.policy.fit(seed, True)
        result = {name: {} for name in SCENES}
        for name, rule, x, y, obs, missing in cases(suites, tables):
            actions = ev.infer(model, obs)
            row = {
                "proposals": ev.mr.codes(actions),
                "score": score(x, y, actions, obs, missing),
            }
            if rule in RULES:
                row["bits"] = af.pack(tables[name][rule])
            result[name][rule] = row
        report["runs"].append({"seed": seed, "results": result})
        print(
            seed,
            {k: [g[m]["score"]["exact"] for m in RULES] for k, g in result.items()},
            flush=True,
        )
    return report


def verify(report, extra):
    if report["banks"] != [ev.digest(p) for p in (af.ORIGINAL, SHIFT, extra)]:
        raise ValueError("observation bank changed")
    suites = af.histories()
    with gzip.open(ev.DATA / "affordance.json.gz", "rt") as f:
        prior = json.load(f)["runs"]
    for seed, trial, previous in zip(
        ev.mr.TRAIN_SEEDS, report["runs"], prior, strict=True
    ):
        result = trial["results"]
        if (
            trial["seed"] != seed
            or previous["seed"] != seed
            or set(result) != set(SCENES)
        ):
            raise ValueError("mismatched runs")
        tables = {
            name: {rule: af.unpack(group[rule]["bits"]) for rule in RULES}
            for name, group in result.items()
        }
        for name in af.SCENARIOS:
            older = previous["results"][name]["paired"]
            if any(
                older[k] != result[name]["paired"][k] for k in ("bits", "proposals")
            ):
                raise ValueError("prior policy did not reproduce")
        checked = set()
        seen = {}
        for name, rule, x, y, obs, missing in cases(suites, tables):
            row = result[name][rule]
            checked.add((name, rule))
            actions = ev.control.decisions(row["proposals"])
            if row["score"] != score(x, y, actions, obs, missing):
                raise ValueError("incorrect score")
            for sequence, output in zip(obs, row["proposals"], strict=True):
                if seen.setdefault(sequence.tobytes(), output) != output:
                    raise ValueError("different decisions on identical inputs")
        if checked != {(k, r) for k, g in result.items() for r in g}:
            raise ValueError("unknown condition")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra", type=Path, default=OUT / "reconfirm_bank.json")
    p.add_argument("--verify", type=Path)
    p.add_argument("--output", type=Path, default=OUT / "reconfirm.json.gz")
    args = p.parse_args()
    if args.verify:
        with gzip.open(args.verify, "rt") as f:
            verify(json.load(f), args.extra)
        print("Reproduced scores and prior paired controls")
        return
    if args.output.resolve() in (
        args.extra.resolve(),
        SHIFT.resolve(),
        af.ORIGINAL.resolve(),
    ):
        p.error("choose an output different from the observation banks")
    report = run(args.extra)
    verify(report, args.extra)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
