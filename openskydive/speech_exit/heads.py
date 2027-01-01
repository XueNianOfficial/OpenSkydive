"""A development-only, veto-only early exit. No training input enters the GPU runner."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from ..revision_memory.time_worker import LABELS
from ..speech_intent.probe import Probes, SEEDS, scores, train_head, veto
from ..speech_intent.train_data import OUT as PROBE, ROOT, check_policies, fixed_hash, load_corpus, serialize
from ..speech_intent.train_store import atomic_write, read_json, tensors, write_json

OUT = ROOT / "artifacts/voice/exit"
DEPTHS = (8, 16)
PROTOCOL = "47198aeccc047896c560e80a2aa1dc6b1413c0955c7dd7f855d75542cf5b1a8c"
VERSION = "speech-exit-dev-1"


def registration():
    check_policies()
    body = (ROOT / "research/SPEECH_EXIT_DESIGN.md").read_text(encoding="utf8")
    if hashlib.sha256(body.encode()).hexdigest() != PROTOCOL:
        raise ValueError("Unexpected exit registration")


def one_layer(x: torch.Tensor):
    """The frozen E trainer's 'final' selector reads only the last slice.

    Present three views of the *same* layer, with no access to deeper states.
    This is a zero-stride view. No additional parameters or copies are required.
    """
    if x.ndim != 3 or x.shape[1] != 2:
        raise ValueError("Expected a single layer and two token positions")
    return x[:, None].expand(-1, 3, -1, -1)


def fit(x, target, depth):
    if depth not in DEPTHS:
        raise ValueError("Unexpected early layer")
    state = train_head(one_layer(x), target, "final", SEEDS[0])
    state["depth"] = depth
    return state


def score(state, representation):
    """Use the same FP32 single-row dot product in cache replay and in service."""
    if representation.ndim != 2 or representation.device.type != "cpu":
        raise ValueError("Expected a host representation of a single input")
    value = scores(state, one_layer(representation[None]))
    return float(value.item())


def thresholds(values, explicit):
    if len(values) != len(explicit):
        raise ValueError("Unaligned calibration input")
    known = sorted((v for v, keep in zip(values, explicit, strict=True) if keep), reverse=True)
    if len(known) < 6 or not all(0 <= v <= 1 for v in known):
        raise ValueError("Missing or invalid calibration scores")
    return {"strict": known[0], "sensitivity": known[5]}


def exits(value, cutoff):
    if not 0 <= value <= 1 or not 0 <= cutoff <= 1:
        raise ValueError("Invalid exit score or threshold")
    return value > cutoff


def decision(values, cutoffs, full):
    if full not in LABELS:
        raise ValueError("Invalid full-depth action")
    for depth in DEPTHS:
        if exits(values[depth], cutoffs[depth]):
            return depth, "unsure"
    return 32, full


def summarize(records):
    if not records:
        raise ValueError("Missing cached trial")
    report = dict(total=len(records), explicit=0, ambiguous=0, by_depth={},
                  changed=0, earlier_clear_rejections=0, new_clear_rejections=0,
                  correct_explicit_lost=0, prior_raw_unsure=0, prior_multi_veto=0,
                  removed_unapproved=0, needed_layers=0)
    for depth in (*DEPTHS, 32):
        report["by_depth"][str(depth)] = dict(reached=0, stopped=0, continued=0,
                                               valid_early_rejection=0, clear_early_rejection=0)
    for r in records:
        d, action, full = r["depth"], r["decision"], r["full"]
        if d not in (*DEPTHS, 32) or action != ("unsure" if d < 32 else full):
            raise ValueError("An early path attempted to authorize or substitute an action")
        explicit = r["label"] != "unsure"
        report["explicit" if explicit else "ambiguous"] += 1
        report["changed"] += int(full != action)
        report["needed_layers"] += d
        for layer in (*DEPTHS, 32):
            c = report["by_depth"][str(layer)]
            c["reached"] += int(d >= layer)
            c["stopped"] += int(d == layer)
            c["continued"] += int(d > layer)
        if d == 32:
            continue
        c = report["by_depth"][str(d)]
        if explicit:
            c["clear_early_rejection"] += 1
            if full == "unsure":
                report["earlier_clear_rejections"] += 1
                report["prior_raw_unsure" if r["raw"] == "unsure" else "prior_multi_veto"] += 1
            else:
                report["new_clear_rejections"] += 1
                report["correct_explicit_lost"] += int(full == r["label"])
        else:
            c["valid_early_rejection"] += 1
            report["removed_unapproved"] += int(full != "unsure")
    report["average_layers"] = report["needed_layers"]/len(records)
    return report


@torch.inference_mode()
def replay(rows, x, logits, baseline, models, limits):
    out = {key: [] for key in limits}
    for index, row in enumerate(rows):
        raw = LABELS[int(logits[index].argmax())]
        permission = float(scores(baseline, x[index:index+1]).item())
        full = veto(raw, permission, baseline["threshold"])
        values = {d: score(models[d], x[index, i]) for i, d in enumerate(DEPTHS)}
        for name, cutoffs in limits.items():
            depth, action = decision(values, cutoffs, full)
            out[name].append(dict(index=index, label=row.label, scores=values, depth=depth,
                                  raw=raw, full=full, permission=permission, decision=action))
    return out


def train(directory, out):
    registration()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if out.exists():
        raise FileExistsError("Use a fresh exit-training directory")
    corpus, features = directory / "corpus", directory / "features"
    if read_json(features / "complete.json")["route"] != "prefix":
        raise ValueError("This diagnostic requires the original prefix extraction")
    trained = directory / "trained"
    e = read_json(trained / "summary.json")
    if read_json(trained / "lock.json")["features_sha256"] != fixed_hash(features / "complete.json"):
        raise ValueError("The E feature manifest has changed")
    baseline = Probes.from_path(trained / "probes.pt", e["weights_sha256"]).states[SEEDS[0]]["multi"]
    train_rows = load_corpus(corpus, "train")
    x, _ = tensors(features, "train", train_rows)
    y = torch.tensor([row.label == "unsure" for row in train_rows], dtype=torch.float32)
    models = {}
    for i, depth in enumerate(DEPTHS):
        models[depth] = fit(x[:, i], y, depth)
        print(f"Fitted veto at layer {depth}", flush=True)
    del x
    calibration = load_corpus(corpus, "cal")
    explicit = [r.label != "unsure" for r in calibration]
    if sum(explicit) != 2300:
        raise ValueError("Unexpected explicit calibration denominator")
    cal, cal_logits = tensors(features, "cal", calibration)
    limits = {"strict": {}, "sensitivity": {}}
    for i, depth in enumerate(DEPTHS):
        values = [score(models[depth], row[i]) for row in cal]
        for name, t in thresholds(values, explicit).items():
            limits[name][depth] = t
    # Freeze only the strict limits inside the executable checkpoint.
    path = out / "heads.pt"
    atomic_write(path, lambda p: torch.save(dict(version=VERSION, models=models, limits=limits["strict"]), p))
    report = dict(version=VERSION, protocol=PROTOCOL, corpus_sha256=fixed_hash(corpus / "manifest.json"),
                  features_sha256=fixed_hash(features / "complete.json"), baseline_sha256=e["weights_sha256"],
                  weights_sha256=fixed_hash(path), thresholds=limits, seed=SEEDS[0],
                  training={d: dict(losses=m["losses"], parameters=m["weight"].numel()+1)
                            for d, m in models.items()})
    for split in ("cal", "dev"):
        if split == "cal":
            records = replay(calibration, cal, cal_logits, baseline, models, limits)
        else:
            rows = load_corpus(corpus, "dev")
            dev, dev_logits = tensors(features, "dev", rows)
            records = replay(rows, dev, dev_logits, baseline, models, limits)
        report[split] = {name: summarize(values) for name, values in records.items()}
        if split == "cal":
            for name, max_n in (("strict", 0), ("sensitivity", 10)):
                n = report[split][name]
                if n["new_clear_rejections"] + n["earlier_clear_rejections"] > max_n:
                    raise RuntimeError("Exceeded registered calibration rejection limit")
        local = out / f"{split}_cache.jsonl"
        with local.open("x", encoding="utf8", newline="\n") as f:
            for i in range(len(records["strict"])):
                f.write(serialize({name: data[i] for name, data in records.items()}))
        report[split+"_sha256"] = fixed_hash(local)
    write_json(out / "summary.json", report)
    print("Frozen strict heads", report["weights_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=PROBE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    train(args.directory, args.out)
