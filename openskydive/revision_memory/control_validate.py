"""Lock & verify dev controls. Optional original TRAIN source replay requires exact pinned bytes."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import train_control
from .control import VARIANTS, load_controller
from .control_dev import Case, evaluate, prefix, run_chunk
from .control_double import load_double_controller
from .scenario import HORIZON, TICK_MS
from .train_control import digest


INITIAL = "f5eca89fc71f5e5bf159923fa86b76aefc1480ec5cd464d46b73b715ecf46c03"
SEEDS = (731229, 731230, 731231)


def data_digests():
    tensors = train_control.build_training_data()
    return {name: hashlib.sha256(getattr(tensors, name).numpy().tobytes()).hexdigest()
            for name in ("inputs", "recorded", "actions", "labels")}


def reproduce(folder, original):
    if digest(original) != INITIAL:
        raise ValueError("Unexpected historical source file")
    spec = importlib.util.spec_from_file_location("openskydive.revision_memory._train_snapshot", original)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    try:
        spec.loader.exec_module(old)
        with patch.object(train_control, "Episode", old.Episode), patch.object(train_control, "make_prefix", old.make_prefix):
            earlier = data_digests()
    finally:
        del sys.modules[spec.name]
    assert earlier == data_digests()
    a, b = folder/"dev1_731229", folder/"locked_731229"
    old_log = json.loads((a/"train.json").read_text(encoding="utf8"))
    new_log = json.loads((b/"train.json").read_text(encoding="utf8"))
    assert old_log["data"] == new_log["data"]
    assert old_log["sources"]["scenario.py"] == INITIAL
    hashes = {}
    for before, after in zip(old_log["arms"], new_log["arms"], strict=True):
        for key in ("loss_first_40", "loss_last_40", "sha256", "variant", "parameters"):
            assert before[key] == after[key]
        name = before["variant"]+".pt"
        assert digest(a/name) == digest(b/name) == after["sha256"]
        state = [torch.load(directory/name, map_location="cpu", weights_only=True)["state_dict"] for directory in (a,b)]
        assert state[0].keys() == state[1].keys()
        assert all(torch.equal(v, state[1][k]) for k,v in state[0].items())
        hashes[name] = after["sha256"]
    return dict(tensor_sha256=earlier, weights=hashes, old_train_source=INITIAL,
                first_last_losses_equal=True, state_dicts_equal=True)


def scalar_batch(factory):
    examples = [Case(i, 1+i%2, bool(i%2), 0, (2,4)[i%2], 1+i%3) for i in range(6)]
    reference = list(run_chunk(examples, factory))
    checks = []
    for case, env, issued, proposed, result in reference:
        # The scalar path gets the same two scores via a real call of the memory adapter.
        class Probe:
            calls = 0
            def read(self, f, times, rgb):
                self.calls += 1
                assert np.array_equal(rgb, local.p.current)
                return np.eye(2, dtype=np.float32)[list(env.p.sides)]
        reader = Probe()
        factory.memory = reader
        local = train_control.Episode(prefix(case.seed,case.history), case.initial, case.swap)
        c = factory(local.p.frames[:2], local.p.times_ms[:2], case.initial)
        prev = 0
        for t in range(HORIZON):
            if t == case.tick:
                c.revise(case.edit)
                local.revise(case.edit)
            prev = c(local.rgb(), t*TICK_MS, prev)
            assert (prev, c.last_proposal) == (int(issued[t]), int(proposed[t]))
            local.step(prev)
        assert local.finish().as_dict()==result.as_dict() and reader.calls==1
        factory.memory = None
        checks.append(dict(tick=case.tick, request=case.edit,
                           proposed=proposed.tolist(), sent=issued.tolist(),
                           effect_tick=result.effect_tick, success=result.success))
    return checks


def check(root, seed, reference):
    folder = root/f"locked_{seed}"
    info = json.loads((folder/"train.json").read_text(encoding="utf8"))
    extra = json.loads((folder/"double.json").read_text(encoding="utf8"))
    home = Path(__file__).resolve().parent
    for file, fingerprint in info["sources"].items():
        assert digest(home/file)==fingerprint
    assert digest(home/"control_double.py")==extra["source"]
    weights = {item["variant"]: item["sha256"] for item in info["arms"]}
    weights["double"] = extra["sha256"]
    report = dict(seed=seed, split="dev", neural_input="oracle original-side logits",
                  weights=weights, traces={}, methods={}, sources={k:digest(home/k) for k in (
                      "scenario.py","benchmark.py","control.py","control_dev.py","train_control.py",
                      "control_double.py","control_validate.py")})
    for method in (*VARIANTS, "double", "raw"):
        name = "full" if method=="raw" else method
        path = folder/f"{name}.pt"
        assert digest(path)==weights[name]
        loader = load_double_controller if method=="double" else load_controller
        factory = loader(path, mode="raw" if method=="raw" else "neural")
        report["traces"][method] = scalar_batch(factory)
        result = evaluate(factory)
        report["methods"][method] = result
        print(seed, method, result["counts"]["base"]["success"], result["all_four"],
              result["all_sixteen"], result["counts"]["revision"]["success"], flush=True)
    report["methods"]["pixel"] = reference
    original = root/"dev1_731229"/"development.json"
    if seed==731229 and original.is_file():
        old = json.loads(original.read_text(encoding="utf8"))["methods"]
        assert all(report["methods"][k]==old[k] for k in old)
        report["same_dev_counts_as_initial"] = True
    with (folder/"development.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/control"))
    parser.add_argument("--original", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.original is not None:
        replay = reproduce(args.root, args.original)
        with (args.root/"reproduction.json").open("x", encoding="utf8") as f:
            json.dump(replay, f, indent=2)
            f.write("\n")
        print("Training features, commands, labels, loss summaries and tensors reproduced", flush=True)
    baseline = evaluate(None)
    for seed in SEEDS:
        check(args.root, seed, baseline)


if __name__=="__main__":
    main()
