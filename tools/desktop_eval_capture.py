"""Verify all registered final steps, then run the approved holdout once.

No OS input, execution of corpus text, retry, correction or test-based selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import heapq
import os
from pathlib import Path
import sys
import time

import numpy as np

from tools.desktop_eval_audit import check_frames, check_registration, frame_store
from tools.desktop_eval_data import (
    COMMITMENT, NCLASS, agent_inputs, observation, rows, video_inputs, video_triples,
)
from tools.desktop_eval_protocol import (
    AGENT, BATCH, BUNDLES, CLASSES, GRID, KEYS, ROOT, VIDEO, check, read,
    registered, sha, write,
)

DEVICE = "cuda:0"
FORMAL = "2dca5c0458177608c9cd210f45d936f8ce7abbee39c996a99afec9b885b719be"
TOOLS = ("protocol", "audit", "data", "capture", "metrics", "score", "latency")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def evaluator_hashes():
    folder = ROOT / "tools"
    return {k: sha(folder / f"desktop_eval_{k}.py") for k in TOOLS}


def evidence(root, formal_hash, report_hash):
    check_registration(root)
    base = root / "policy"
    check(sha(base / "formal-v1.json") == formal_hash == FORMAL
          and sha(base / "report-v1.json") == report_hash,
          "unverified training receipts")
    spec = read(base / "formal-v1.json")
    summary = read(base / "report-v1.json")
    check(summary["registration"] == formal_hash and summary["scope"] == "primary"
          and summary["source"] == spec["source_sha256"] == sha(base / "source-v1.json")
          and {r["key"] for r in spec["runs"]} == set(KEYS), "unrelated training report")
    package = ROOT / "openskydive"
    source = read(base / "source-v1.json")
    allowed = {f"{d}/{f}.py" for d, files in {
        "desktop_data": ("__init__", "common", "actions"),
        "desktop_policy": ("__init__", "model", "data", "loss", "train"),
    }.items() for f in files}
    check(set(source) == allowed and all(sha(package / k) == v for k, v in source.items()),
          "training code and local checkout disagree")
    steps = spec["training"]["steps"]
    check(isinstance(steps, int) and steps > 0, "registered budget")
    file = f"step-{steps:06d}.pt"
    manifest = registered(root)
    models, orders = {}, {}
    for run in summary["runs"]:
        key, size, mode, seed = (run[k] for k in ("key", "size", "mode", "seed"))
        check(key == f"desktop-v1-{seed}-{size}-{mode}" and key in KEYS and key not in models,
              "unexpected or repeated model")
        folder = base / key
        checkpoint = folder / file
        meta, result = read(folder / "run.json"), read(folder / "result.json")
        end = read(base / (key + ".exit.json"))
        args, last = meta["arguments"], result["model_hashes"][-1]
        check(meta["source"] == source and meta["classes"] == list(CLASSES)
              and meta["parameters"] == spec["parameters"][size] == result["parameters_with_grad"]
              and all(args[k] == v for k, v in spec["training"].items()), "training contract")
        check((args["size"], args["seed"], args["mode"]) == (size, seed, mode)
              and end["registration"] == formal_hash and end["key"] == key
              and end["step"] == steps and (end["size"], end["seed"], end["mode"]) == (size, seed, mode)
              and end["code"] == 0 and end["eligible"] and result["complete"]
              and result["stop_reason"] is None, "incomplete training")
        check(sha(folder / "run.json") == result["manifest"]
              and sha(folder / "curve.jsonl") == result["curve_sha256"], "training record")
        check(run["file"] == last["file"] == file and args["steps"] == last["step"]
              == run["step"] == steps and checkpoint.stat().st_size == last["bytes"]
              and sha(checkpoint) == last["sha256"] == run["sha256"] == end["sha256"],
              "checkpoint identity")
        check(meta["agent"]["sidecar"] == manifest["files"]["agentnet"]["train.jsonl"],
              "unregistered AgentNet training data")
        check(orders.setdefault(f"agent-{seed}", meta["agent_order"]) == meta["agent_order"],
              "unpaired AgentNet schedule")
        if mode == "mixed":
            check(meta["video"]["sidecar"] == manifest["files"]["video"]["train.jsonl"]
                  and orders.setdefault(f"video-{seed}", meta["video_order"]) == meta["video_order"],
                  "unpaired video schedule")
        else:
            check(meta["video"] is None and meta["video_order"] is None, "unexpected video source")
        models[key] = dict(size=size, mode=mode, seed=seed, step=steps, file=file, sha256=run["sha256"],
                           parameters=meta["parameters"], manifest=result["manifest"],
                           result=sha(folder / "result.json"), exit=sha(base / (key + ".exit.json")))
    check(set(models) == set(KEYS) and len(set(v["sha256"] for v in models.values())) == len(KEYS),
          "cohort mismatch")
    return dict(schema=1, registration=COMMITMENT, source=source, tools=evaluator_hashes(),
                formal=formal_hash, report=report_hash, models=models, paired=orders,
                python=sys.version, numpy=np.__version__, device=DEVICE, batch=BATCH,
                precision="FP32 weights, high matmul precision, no autocast")


def setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(DEVICE)
    free, capacity = torch.cuda.mem_get_info(DEVICE)
    check(free > 20 * 2**30, "insufficient available GPU memory")
    torch.cuda.set_per_process_memory_fraction(18 * 2**30 / capacity, DEVICE)
    return dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(DEVICE),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), free_mb=free // 2**20)


def load_net(root, key, record):
    import torch
    from openskydive.desktop_policy import model

    check(Path(model.__file__).resolve() == ROOT / "openskydive/desktop_policy/model.py",
          "unexpected import root")
    path = root / "policy" / key / record["file"]
    check(sha(path) == record["sha256"], "checkpoint changed")
    # Verify internal metadata without loading the weights into GPU memory.
    meta = torch.load(path, map_location="meta", weights_only=True)
    check(all(meta[k] == record[k] for k in ("size", "mode", "seed", "step", "manifest")),
          "embedded checkpoint metadata")
    net = model.load_policy(path, DEVICE)
    check(not net.training and net.size == record["size"]
          and sum(p.numel() for p in net.parameters()) == record["parameters"], "network identity")
    return net


def source_batches(sources, limit=BATCH):
    """A row and any neighboring frames never share a forward batch."""
    check(limit > 0, "batch size")
    pending = defaultdict(deque)
    for i, source in enumerate(sources):
        pending[source].append(i)
    priority = [(-len(q), k) for k, q in pending.items()]
    heapq.heapify(priority)
    while priority:
        selected = [heapq.heappop(priority)[1] for _ in range(min(limit, len(priority)))]
        indices = np.asarray([pending[k].popleft() for k in selected])
        for k in selected:
            if pending[k]:
                heapq.heappush(priority, (-len(pending[k]), k))
        yield indices


def inputs(root, kind, run, audit):
    folder = root / "processed" / kind
    path = folder / "test.jsonl"
    check(sha(path) == registered(root)["files"][kind]["test.jsonl"], "test ledger changed")
    batch = list(rows(path))
    if kind == "agentnet":
        x = agent_inputs(batch)
        sources = [r["trajectory"] for r in batch]
    else:
        x = video_inputs(batch)
        sources = [batch[i]["video"] for i in video_triples(batch)]
    ref = run / (kind + "-reference.npz")
    check(sha(ref) == audit[kind]["reference"], "changed reference")
    with np.load(ref, allow_pickle=False) as z:
        check(np.array_equal(x["index"], z["index"]), "observation/reference identity")
    groups = list(source_batches(sources))
    check(np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(sources))),
          "sampled rows differ from full holdout")
    frames = frame_store(root, kind)
    check_frames(root, kind, frames, x["index"], x["prior"])
    return x, groups, frames


def predict(net, feed, agent):
    import torch

    out = net(*(torch.as_tensor(x, device=DEVICE) for x in feed))
    if not agent:
        return {"change": out["change"].float().cpu().numpy()}
    cells = out["heatmap"].flatten(1).argmax(1)
    index = cells[:, None, None].expand(-1, 2, 1)
    offset = out["offsets"].flatten(2).gather(2, index).squeeze(-1)
    packed = torch.cat((out["action"], out["xy"], offset, cells[:, None]), -1).float().cpu().numpy()
    return dict(logits=packed[:, :NCLASS], point=packed[:, NCLASS:NCLASS+2],
                offset=packed[:, -3:-1], cell=packed[:, -1].astype(np.int16))


def record(kind, observations, prediction):
    x, batches, frames = observations
    agent = kind == "agentnet"
    n = len(x["index"])
    dims = (dict(logits=(NCLASS,), point=(2,), offset=(2,), cell=()) if agent
            else dict(change=GRID))
    modes = AGENT if agent else VIDEO
    data = {f"{m}/{k}": np.empty((n, *shape), np.int16 if k == "cell" else np.float32)
            for m in modes for k, shape in dims.items()}
    for indices in batches:
        for m in modes:
            output = prediction(observation(frames, x, indices, m), agent)
            check(set(output) == set(dims), "record fields")
            for k, v in output.items():
                check(v.shape == (len(indices), *dims[k]) and np.isfinite(v).all(), "bad model output")
                data[f"{m}/{k}"][indices] = v
    return dict(index=x["index"], **data)


def capture(root, run, seal):
    import torch

    audit = read(run / "audit.json")
    check(audit["seal"] == sha(run / "seal.json"), "independent audit mismatch")
    ready = {k: inputs(root, k, run, audit) for k in BUNDLES}
    timings = {}
    files = {}
    for key in KEYS:
        started = time.monotonic()
        net = load_net(root, key, seal["models"][key])
        with torch.inference_mode():
            for name, obs in ready.items():
                data = record(name, obs, lambda x, agent: predict(net, x, agent))
                file = f"{key}-{name}.npz"
                with (run / file).open("xb") as f:
                    np.savez(f, **data)
                files[file] = sha(run / file)
                del data
        del net
        torch.cuda.synchronize(DEVICE)
        timings[key] = round(time.monotonic() - started, 3)
        print("complete", key, timings[key], flush=True)
    check(evidence(root, seal["formal"], seal["report"]) == seal, "seal changed")
    return dict(seal=audit["seal"], audit=sha(run / "audit.json"), files=files,
                peak_reserved_mb=torch.cuda.max_memory_reserved(DEVICE) // 2**20,
                capture_seconds=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("--formal-sha256", required=True)
    p.add_argument("--report-sha256", required=True)
    p.add_argument("--name", default="desktop-v1")
    args = p.parse_args()
    check(args.name.replace("-", "_").isidentifier(), "bad run name")
    run = args.root / "eval" / args.name
    seal = evidence(args.root, args.formal_sha256, args.report_sha256)
    if args.stage == "seal":
        run.mkdir(exist_ok=False)
        write(run / "seal.json", seal)
        print("sealed", len(seal["models"]), sha(run / "seal.json"))
        return
    check(read(run / "seal.json") == seal and not (run / "receipt.json").exists(),
          "missing seal or completed run")
    started = timestamp()
    runtime = setup()
    receipt = capture(args.root, run, seal)
    write(run / "receipt.json", dict(started=started, ended=timestamp(), runtime=runtime, **receipt))
    print("captured", len(receipt["files"]), sha(run / "receipt.json"))


if __name__ == "__main__":
    main()
