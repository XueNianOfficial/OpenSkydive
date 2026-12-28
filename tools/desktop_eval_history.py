"""Sensitivity to predicted versus human histories on fixed human observations.

This appendix never executes actions. It does not simulate how a screen would
respond to a predicted event. Both arms reset at each gap and observe identical
recorded RGB inputs. No prior model or human events cross a chain boundary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools.desktop_eval_audit import check_frames, frame_store
from tools.desktop_eval_capture import DEVICE, evidence, load_net, predict, setup, source_batches, timestamp
from tools.desktop_eval_data import COMMITMENT, NCLASS, observation, rows, text_ids, valid_pairs
from tools.desktop_eval_metrics import Cluster, group_totals, number, ratio
from tools.desktop_eval_protocol import (
    CLASSES, COORDINATE, KEYS, MODES, ROOT, SEEDS, SIZES, check, read, registered, sha, write,
)
from tools.desktop_eval_score import verified_assets

APPENDIX = "863a878235ec346cfac56833b8908e097c1386f25c5074cbd5cf7d31f31cdf8a"
SPATIAL = np.array([name in COORDINATE for name in CLASSES])
BANDS = ("1", "2", "3+")
METRICS = ("agreement", "predicted_point_drift", "human_acc", "self_acc", "delta_acc",
           "human_joint05", "self_joint05", "delta_joint05",
           "human_joint10", "self_joint10", "delta_joint10")


def segments(ref):
    prior, source, index = ref["has_previous"], ref["source"], ref["index"]
    check(not prior[0], "initial gap required")
    continuation = (source[1:] == source[:-1]) & (index[1:] == index[:-1] + 1)
    check((~prior[1:] | continuation).all(), "chain crosses source boundary")
    start = np.flatnonzero(~prior)
    length = np.diff(np.r_[start, len(index)])
    depth = np.arange(len(index)) - np.repeat(start, length)
    depth[np.repeat(length == 1, length)] = -1
    return start, length, depth


def coverage(ref):
    start, length, depth = segments(ref)
    masks = {"1": depth == 1, "2": depth == 2, "3+": depth >= 3}
    strata = {}
    for name, mask in masks.items():
        n = int(mask.sum())
        points = int(ref["valid"][mask].sum())
        components = len(np.unique(ref["group"][mask]))
        strata[name] = dict(n=n, components=components, points=points,
                            sufficient=n >= 30 and components >= 10)
    return masks, dict(all_rows=len(depth), segments=len(start), singletons=int((length == 1).sum()),
                       retained=int((depth >= 0).sum()), max_length=int(length.max()), depth=strata)


def encode_event(label, point):
    check(np.issubdtype(label.dtype, np.integer) and (label >= 0).all()
          and (label < NCLASS).all(), "invalid previous event")
    a = np.zeros((len(label), 4), np.float32)
    a[:, 0] = 1 + label
    valid = SPATIAL[label]
    a[valid, 1:3] = point[valid]
    a[valid, 3] = 1.
    return a


def fixed_observations(batch, ref):
    valid_pairs(batch, "agentnet")
    idx = np.array([r["index"] for r in batch])
    prior = np.array([r["previous_index"] for r in batch])
    check(np.array_equal(idx, ref["index"]) and np.array_equal(prior >= 0, ref["has_previous"]),
          "chain set mismatch")
    return dict(index=idx, prior=prior, tokens=text_ids([r["instruction"] for r in batch]),
                history=np.zeros((len(batch), 8, 4), dtype=np.float32))


def capture_pairs(frames, obs, ref, forward):
    start, length, depth = segments(ref)
    n = len(depth)
    logits = np.zeros((n, 2, NCLASS), np.float32)
    point = np.zeros((n, 2, 2), np.float32)
    seen = np.zeros((n, 2, 8, 4), np.float32)
    memory = np.zeros((len(start), 2, 8, 4), np.float32)
    for d in range(int(length.max())):
        active = np.flatnonzero(length > max(1, d))
        for slots in source_batches(ref["source"][start[active]]):
            chains = active[slots]
            rows_now = start[chains] + d
            rgb, text, _, prior, valid, dt = observation(frames, obs, rows_now, "full")
            seen[rows_now] = memory[chains]
            for role in (0, 1):
                history = seen[rows_now, role].copy()
                result = forward((rgb, text, history, prior, valid, dt))
                logits[rows_now, role] = result["logits"]
                point[rows_now, role] = result["point"]
            # Only after all same-depth outputs have been produced can the human
            # reference event enter the NEXT observation. No such event enters arm 1.
            human = encode_event(ref["label"][rows_now], ref["point"][rows_now])
            own = encode_event(logits[rows_now, 1].argmax(1), point[rows_now, 1])
            memory[chains, :, :-1] = seen[rows_now, :, 1:]
            memory[chains, 0, -1] = human
            memory[chains, 1, -1] = own
    return dict(index=ref["index"], depth=depth, logits=logits, point=point, seen=seen)


def verify_inputs(ref, trace):
    _, _, depth = segments(ref)
    check(np.array_equal(trace["index"], ref["index"]) and np.array_equal(trace["depth"], depth),
          "misaligned trace")
    n = len(depth)
    z, point = trace["logits"], trace["point"]
    check(z.shape == (n, 2, NCLASS) and np.isfinite(z).all()
          and point.shape == (n, 2, 2) and np.isfinite(point).all()
          and point.min() >= 0 and point.max() <= 1, "invalid prediction")
    for array in (z, point):
        check(np.array_equal(array[depth == 0, 0], array[depth == 0, 1]), "different initialization")
    y = z.argmax(-1)
    human = encode_event(ref["label"], ref["point"])
    self_events = encode_event(y[:, 1], point[:, 1])
    check((ref["valid"] == SPATIAL[ref["label"]]).all(), "human point validity")
    expected = np.zeros((n, 2, 8, 4), np.float32)
    for lag in range(1, 9):
        now = np.flatnonzero(depth >= lag)
        expected[now, 0, -lag] = human[now - lag]
        expected[now, 1, -lag] = self_events[now - lag]
    check(np.array_equal(expected, trace["seen"]), "future, missing or cross-gap history")
    return y, point


def divergence(ref, different):
    start, length, depth = segments(ref)
    first = np.full(len(start), len(depth) + 1, np.int64)
    diff = np.flatnonzero(different & (depth > 0))
    np.minimum.at(first, np.searchsorted(start, diff, side="right") - 1, depth[diff])
    by_depth = {}
    for d in range(1, int(length.max())):
        by_depth[str(d)] = dict(available=int((length > d).sum()),
                                at_risk=int(((length > d) & (first >= d)).sum()),
                                first=int((first == d).sum()))
    return dict(by_depth=by_depth, never=int(((length > 1) & (first >= length)).sum()),
                segments=int((length > 1).sum()))


def metrics(ref, labels, point):
    same = labels[:, 0] == labels[:, 1]
    drift = np.linalg.norm(point[:, 0].astype(np.float64) - point[:, 1], axis=1)
    spatial = SPATIAL[labels].all(1)
    valid = ref["valid"]
    right = labels == ref["label"][:, None]
    dist = np.linalg.norm(point.astype(np.float64) - ref["point"][:, None], axis=2)
    rows = np.column_stack((np.ones(len(labels)), valid, spatial, same,
                            spatial * drift, right,
                            right & (dist <= .05) & valid[:, None],
                            right & (dist <= .10) & valid[:, None]))
    crossed = dict(output=divergence(ref, ~same | (spatial & (drift > 1e-6))),
                   action=divergence(ref, ~same))
    return rows, crossed


def scores(values, boot):
    totals = group_totals(len(boot.ids), boot.inverse, values)
    sums = boot.weights @ totals
    n, valid, spatial = sums[:, :3].T
    result = [ratio(sums[:, 3], n), ratio(sums[:, 4], spatial)]
    if spatial[0] < 10:
        result[1].fill(np.nan)
    for start, denom in ((5, n), (7, valid), (9, valid)):
        pair = ratio(sums[:, start:start + 2], denom[:, None])
        if denom[0] < 10:
            pair.fill(np.nan)
        result.extend((pair[:, 0], pair[:, 1], pair[:, 1] - pair[:, 0]))
    return np.stack(result, axis=1)


def intervals(draws):
    result = {}
    for key, v in zip(METRICS, draws.T, strict=True):
        sample = v[1:][np.isfinite(v[1:])]
        result[key] = dict(estimate=number(v[0]), draws=len(sample))
        if len(sample):
            result[key].update(lower=float(np.percentile(sample, 2.5)),
                               upper=float(np.percentile(sample, 97.5)))
    return result


def evaluate(ref, directory, log):
    masks, counts = coverage(ref)
    result = dict(coverage=counts, by_run={}, combined={})
    clusters = {k: Cluster("agentnet", ref["group"][mask]) for k, mask in masks.items()
                if counts["depth"][k]["sufficient"]}
    if not clusters:
        check(not log["files"], "partial trial disclosure")
        return result
    check(set(log["files"]) == set(KEYS), "incomplete cohort")
    for size in SIZES:
        for mode in MODES:
            pooled = {name: [] for name in clusters}
            for seed in SEEDS:
                key = f"desktop-v1-{seed}-{size}-{mode}"
                path = directory / (key + ".npz")
                check(sha(path) == log["files"][key], "changed appendix prediction")
                with np.load(path, allow_pickle=False) as z:
                    labels, point = verify_inputs(ref, z)
                features, first = metrics(ref, labels, point)
                by_depth = {}
                for band, boot in clusters.items():
                    selected = features[masks[band]]
                    observed = scores(selected, boot)
                    by_depth[band] = dict(paired_spatial=int(selected[:, 2].sum()),
                                          metrics=intervals(observed))
                    pooled[band].append(observed)
                result["by_run"][key] = dict(first_divergence=first, depth=by_depth)
            result["combined"][size + "-" + mode] = {
                k: intervals(np.mean(v, axis=0)) for k, v in pooled.items()}
    return result


def capture(root, folder, seal, ref):
    ledger = {}
    if not any(x["sufficient"] for x in coverage(ref)[1]["depth"].values()):
        return {"files": ledger, "runtime": None}
    import torch

    runtime = setup()
    path = root / "processed/agentnet/test.jsonl"
    check(sha(path) == registered(root)["files"]["agentnet"]["test.jsonl"], "agent ledger")
    obs = fixed_observations(list(rows(path)), ref)
    frames = frame_store(root, "agentnet")
    check_frames(root, "agentnet", frames, obs["index"], obs["prior"])
    with torch.inference_mode():
        for key in KEYS:
            net = load_net(root, key, seal["models"][key])
            trace = capture_pairs(frames, obs, ref, lambda feed: predict(net, feed, True))
            verify_inputs(ref, trace)
            output = folder / (key + ".npz")
            with output.open("xb") as f:
                np.savez_compressed(f, **trace)
            ledger[key] = sha(output)
            del net
            print("paired", key, flush=True)
    torch.cuda.synchronize(DEVICE)
    runtime["peak_reserved_mb"] = torch.cuda.max_memory_reserved(DEVICE) // 2**20
    return {"files": ledger, "runtime": runtime}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("capture", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("--name", default="desktop-v1")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "invalid run directory")
    run = args.root / "eval" / args.name
    folder = run / "history"
    study = args.root / "eval/desktop-history-v1.json"
    check(sha(study) == APPENDIX == sha(ROOT / "research/DESKTOP_EVAL_HISTORY_v1.json")
          and read(study)["main_sha256"] == COMMITMENT, "registration")
    audit, _ = verified_assets(run)
    lock = dict(registration=APPENDIX, script=sha(__file__), main=audit["seal"],
                reference=audit["agentnet"]["reference"])
    with np.load(run / "agentnet-reference.npz", allow_pickle=False) as z:
        ref = {k: z[k] for k in ("index", "source", "group", "label", "point",
                                  "valid", "has_previous")}
    if args.stage == "capture":
        seal = read(run / "seal.json")
        check(evidence(args.root, seal["formal"], seal["report"]) == seal, "changed models")
        folder.mkdir(exist_ok=False)
        write(folder / "seal.json", lock)
        started = timestamp()
        receipt = capture(args.root, folder, seal, ref)
        write(folder / "receipt.json", dict(seal=sha(folder / "seal.json"),
                                            started=started, ended=timestamp(), **receipt))
        print("history capture", sha(folder / "receipt.json"))
        return
    log = read(folder / "receipt.json")
    check(log["seal"] == sha(folder / "seal.json") and read(folder / "seal.json") == lock,
          "history seal changed")
    result = evaluate(ref, folder, log)
    output = args.out or folder / "summary.json"
    write(output, dict(receipt=sha(folder / "receipt.json"), **result))
    print("history score", sha(output))


if __name__ == "__main__":
    main()
