"""Portable model outputs and host measurements. Device traces stay private."""

import argparse
import gzip
import json
from datetime import UTC, datetime
from hashlib import sha256
from itertools import pairwise
from math import isfinite

from ..duplex.device_overlap_audit import intersection, typed_equal
from ..fastdecode.archive import tokenizer
from ..navigation.routes import Template
from ..paired import ROOT
from ..paired.audit import latency
from ..paired.evidence import digest, require, run_path, write
from ..paired.hardware import Board
from ..paired.record import verify_rgb
from ..relay import CLASSES, HEIGHT, STRIDE, WIDTH
from . import DOCS, NSYS_OPTIONS, PHASES, PROTOCOL, SCOPE, SEEDS, SUITE, order
from .disclosure import fields, fingerprint, public_fields, strict_json
from .proof import HISTORY, private, uuid_text, verify_completion
from .run import check_inputs, prompt

FORMAT = "openskydive.overlap-host.v1"
RESULTS = ROOT / "research" / "overlap"
SEQUENCE = (("graph", False), ("graph", True), ("native", True), ("native", False))
INPUT_HASH = "92ddbf857e080be4a000d1d766a6c545843a4423a43e71e7e456e060fbe6e417"
RGB_HASH = "5b957e0dadb7ec28fe324d63ffc6cb1a2b1f22fc26d3389a0df20a37bc539dba"
COLLECTOR = {
    "launch.py": "2de607a27964f1fa0ba147f64d839ec4a8a509f0851f78490e8832338d5d0ea1",
    "run.py": "7f59899b00a603a43d5d03a393a1a90de3583e6fcdab93865ad766d5941f16e8",
    "__init__.py": "750f5b34f0427c69a390a428ae8fd5fb58964e9fbfb06fcaf98fe20698131eb7",
}
WITH_NATIVE_RETURNS = {
    **COLLECTOR,
    "run.py": "11474fc32973649cbc56b429c5bf333535aee118f12108cffeab86a90884c19a",
}
SUPERVISED = {
    "__init__.py": COLLECTOR["__init__.py"],
    "disclosure.py": "ae39a512adf3b668d2642231dd9c0ba2277625d6b61f805dd09c71ae11a29060",
    "launch.py": "f56c45b4bcf4d9440c483402148bb05ab1aa24b9ecc40a8255a908bc7c2a76ec",
    "proof.py": "a6fa196bbb0d9d1155b8d962c157f28d076034bcdb8f5259f0c2e48ce3220470",
    "run.py": "7e750980ae8a2b3c7999cb026409097cc7f2072045600d2f17a3bbf1db37588e",
    "supervise.py": "b8296677dfb3db11b5968601fd3a8714bc7b21fc29020081e44c1a11e1926651",
}
SOURCES = {
    "atlas/semantic.py": "e03ace17f909a4c1962521943e949d55ebcb5c3ba6712aa943aba42a3120b6e7",
    "duplex/nvtx_roles.py": "d60d9bc4b108203f7162831bda5f306fc4d72e266d08ca63d6e04054bc91171a",
    "fastdecode/graph.py": "85130797ca209c9770f18b9229707c6fbaeec5c8d326ab9c7f32c933b933f075",
    "paired/hardware.py": "f30bb793ca6a3a0bc3fd0452907fc844eba0bce507e86d0a0107ba38a66eb155",
    "relay/desk.py": "62051e4e8e9068a1e0413ec8abf89608c043463e2f360dc6f349ca32fb4a05c9",
    "relay/model.py": "046c3bb6396e087f15b82c002cd80aa58ea977069b80b3fde23a315fdc793927",
}


def vector_hash(v):
    return sha256(
        json.dumps(v, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def check_event(event, start, end):
    # CUDA event host stamps have 3 fractional ms digits; workers have 6.
    require(
        set(event) == {"start", "submitted", "cuda_ms"}
        and all(finite(x) for x in event.values())
        and start - 0.000501 <= event["start"] <= event["submitted"] <= end + 0.000501
        and event["cuda_ms"] > 0,
        "CUDA host submission outside call",
    )


def check_phase(row, item, tok=None):
    require(
        set(row)
        == set(item)
        | {
            "reader",
            "qwen",
            "reader_cuda",
            "qwen_cuda",
            "drained_ms",
            "board",
            "peak_alloc_mib",
            "marked",
            "same_threads",
        }
        and typed_equal({k: row[k] for k in item}, item)
        and row["trace_requested"] is item["trace_requested"]
        and row["marked"] is (item["trace_requested"] and item["phase"] == "measure")
        and row["same_threads"] is True,
        "invalid phase or worker evidence",
    )
    end = row["drained_ms"]
    samples = row["board"]
    require(
        finite(end)
        and end > 0
        and finite(row["peak_alloc_mib"])
        and row["peak_alloc_mib"] > 0
        and samples
        and all(
            len(s) == 6
            and all(finite(n) for n in s)
            and s[0] <= end
            and 0 <= s[1] <= 100
            and min(s[2:]) >= 0
            for s in samples
        )
        and samples[0][0] <= 0
        and all(0 <= b[0] and a[0] <= b[0] for a, b in pairwise(samples)),
        "incomplete device drain or telemetry",
    )
    prior = 0
    require(len(row["reader"]) == len(SEEDS), "wrong frame count")
    for view, event in zip(row["reader"], row["reader_cuda"], strict=True):
        require(
            set(view) == {"start", "end", "scores", "cells"}
            and finite(view["start"])
            and finite(view["end"])
            and prior <= view["start"] < view["end"] <= end
            and len(view["scores"]) == len(view["cells"]) == CLASSES - 1
            and all(finite(x) and 0 <= x <= 1 for x in view["scores"])
            and all(
                type(x) is int and 0 <= x < (WIDTH // STRIDE) * (HEIGHT // STRIDE)
                for x in view["cells"]
            ),
            "invalid Reader evidence",
        )
        check_event(event, view["start"], view["end"])
        prior = view["end"]
    d = row["qwen"]
    ids, n, t = d["ids"], d["tokens"], d["checks"]
    eos = {248044, 248046}
    step = 2 if item["mode"] == "graph" else 1
    require(
        set(d) == {"start", "end", "ids", "raw", "tokens", "checks"}
        and type(n) is int
        and 0 <= n <= 32
        and type(d["raw"]) is str
        and all(type(v) is int and 0 <= v < 248320 for v in ids)
        and not eos.intersection(ids[:n])
        and (len(ids) == n if n == 32 else len(ids) == n + 1 and ids[-1] in eos)
        and len(row["qwen_cuda"]) == len(ids)
        and len(t) == 1 + step * len(ids)
        and all(finite(x) for x in (d["start"], *t, d["end"]))
        and 0 <= d["start"] <= t[0] <= t[-1] <= d["end"] <= end
        and all(x <= y for x, y in pairwise(t)),
        "invalid Qwen evidence",
    )
    for i, event in enumerate(row["qwen_cuda"], 1):
        check_event(event, t[step * i - 1], t[step * i])
    if tok is not None:
        require(tok.decode(ids[:n], skip_special_tokens=True) == d["raw"], "output IDs")


def _verify_startup(run, mode, traced, tok, *, earlier_collector=False):
    run_path(run["id"])
    historical = run["id"] in HISTORY or earlier_collector
    public_fields(run, historical, earlier_collector)
    require(earlier_collector or run["id"] != "window02", "incomplete attempt")
    if run["id"] in HISTORY:
        require(fingerprint(run) == HISTORY[run["id"]], "changed historical evidence")
    launch = run["startup"]
    m = run["manifest"]
    jobs = order(mode, traced)
    check_inputs(m)
    idle = m["idle"]
    admitted = datetime.fromisoformat(m["admitted_utc"])
    require(admitted.tzinfo == UTC, "expected UTC time")
    allowed_collectors = [WITH_NATIVE_RETURNS] if historical else [SUPERVISED]
    if historical and (not traced or earlier_collector):
        allowed_collectors.append(COLLECTOR)
    require(
        m["suite"] == SUITE
        and m["scope"] == SCOPE
        and typed_equal(m["order_seed"], SEEDS.start)
        and typed_equal(m["order"], jobs)
        and m["board_fields"]
        == ["ms", "gpu_util_pct", "used_mib", "free_mib", "temp_c", "power_w"]
        and all(m["sources"].get("openskydive/" + k) == v for k, v in SOURCES.items())
        and len(idle) >= 7
        and all(
            finite(t)
            and type(busy) is type(free) is int
            and 0 <= busy <= 100
            and free >= 0
            for t, busy, free in idle
        )
        and idle[-7][0] <= -30
        and idle[-1][0] == 0
        and all(a[0] < b[0] for a, b in pairwise(idle))
        and all(0 <= busy <= 15 and free >= 20480 for _, busy, free in idle[-7:]),
        "wrong schedule, frozen components or admission",
    )
    require(
        launch["protocol"] == PROTOCOL
        and launch["docs"] == DOCS
        and launch["mode"] == mode
        and launch["trace_requested"] is traced
        and launch["collector"] in allowed_collectors
        and launch["options"] == (list(NSYS_OPTIONS) if traced else [])
        and (
            isinstance(launch["nsys_version"], str)
            and launch["nsys_version"].startswith("NVIDIA Nsight Systems version ")
            if traced
            else launch["nsys_version"] is None
        )
        and finite(launch["load_ms"])
        and launch["load_ms"] > 0
        and launch["dtype"] == "bfloat16"
        and launch["attention"] == "sdpa"
        and vector_hash(launch["rgb"]) == RGB_HASH
        and vector_hash(launch["input_ids"]) == INPUT_HASH
        and launch["prompt"] == prompt(Template()),
        "unexpected measurement startup",
    )
    graph = launch["graph"]
    if mode == "native":
        require(graph is None, "graph enabled on native run")
    else:
        require(
            isinstance(graph, dict)
            and set(graph) == {"prefill_capture_ms", "step_capture_ms", "warm_ms"}
            and all(finite(v) and v > 0 for v in graph.values()),
            "missing graph setup",
        )
    if tok is not None:
        require(
            tok.encode(launch["prompt"], add_special_tokens=False)
            == launch["input_ids"],
            "input IDs",
        )
    return jobs


def verify_trial(run, mode, traced, tok=None):
    for row, item in zip(
        run["rows"], _verify_startup(run, mode, traced, tok), strict=True
    ):
        check_phase(row, item, tok)


def host_intersection(reader, qwen):
    def brackets(items):
        return [(round(x["start"] * 1e6), round(x["submitted"] * 1e6)) for x in items]

    return intersection(brackets(reader), brackets(qwen))


def summary(row):
    q = row["qwen"]
    r = row["reader"]
    first = q["checks"][2 if row["mode"] == "graph" else 1]
    return {
        "drained_ms": row["drained_ms"],
        "reader_host_ms": latency(v["end"] - v["start"] for v in r),
        "reader_span_ms": round(r[-1]["end"] - r[0]["start"], 6),
        "reader_stream_ms": latency(x["cuda_ms"] for x in row["reader_cuda"]),
        "qwen_ms": round(q["end"] - q["start"], 6),
        "first_id_ms": round(first - q["start"], 6),
        "qwen_stream_ms": [x["cuda_ms"] for x in row["qwen_cuda"]],
        "ids": q["ids"],
        "raw": q["raw"],
        "pressure": any(Board.under_pressure(s) for s in row["board"]),
        "host_submission_intersection_ns": host_intersection(
            row["reader_cuda"], row["qwen_cuda"]
        ),
    }


def agreement(a, b):
    delta = [
        max(abs(i - j) for i, j in zip(x["scores"], y["scores"], strict=True))
        for x, y in zip(a["reader"], b["reader"], strict=True)
    ]
    return {
        "same_ids": a["qwen"]["ids"] == b["qwen"]["ids"],
        "same_raw": a["qwen"]["raw"] == b["qwen"]["raw"],
        "same_cells": sum(
            x["cells"] == y["cells"]
            for x, y in zip(a["reader"], b["reader"], strict=True)
        ),
        "same_scores": delta.count(0),
        "max_abs_score_delta": max(delta),
    }


def report(data, tok=None):
    fields(data, {"runs", "format"})
    runs = data["runs"]
    require(
        data["format"] == FORMAT
        and type(runs) is list
        and len({r["id"] in HISTORY for r in runs}) == 1
        and len({r["id"] for r in runs}) == len(SEQUENCE) == len(runs)
        and all(
            datetime.fromisoformat(a["manifest"]["admitted_utc"])
            < datetime.fromisoformat(b["manifest"]["admitted_utc"])
            for a, b in pairwise(runs)
        ),
        "duplicate, absent or reordered process",
    )
    samples = {}
    indexes = {}
    for r, (mode, traced) in zip(runs, SEQUENCE, strict=True):
        verify_trial(r, mode, traced, tok)
        require(
            all(
                r["manifest"][k] == runs[0]["manifest"][k]
                for k in [
                    "gpu_driver",
                    "shards",
                    "sha256",
                    "packages",
                    "python",
                    "backbone",
                ]
            ),
            "machine or model changed",
        )
        samples[r["id"]] = [summary(row) for row in r["rows"]]
        indexes[mode, traced] = r
    pairs = {}
    for mode in ("graph", "native"):
        base, test = (indexes[mode, t] for t in [False, True])
        a, b = (samples[k["id"]][-1] for k in (base, test))
        pairs[mode] = {
            "control": base["id"],
            "traced": test["id"],
            "traced_minus_control_ms": {
                k: round(b[k] - a[k], 6)
                for k in ("drained_ms", "reader_span_ms", "qwen_ms", "first_id_ms")
            },
            "agreement": agreement(base["rows"][-1], test["rows"][-1]),
        }
    return {"host": samples, "pairs": pairs}


def _collect(name, *, sealing):
    path = run_path(name)
    logs = run_path("trace-raw-" + name)
    s = private(path / "startup.json")
    run = {
        "id": name,
        "startup": s,
        "manifest": private(path / "manifest.json"),
        "rows": [private(path / (phase + ".json")) for phase in PHASES],
    }
    verify_trial(run, s["mode"], s["trace_requested"])
    receipt = verify_completion(path, logs, run, sealing=sealing)
    for key in s["rgb"]:
        verify_rgb(path / "images" / (key + ".png"), key)
    if sealing:
        write(logs / "completion.json", receipt)
    return run


def seal(name):
    """Called once by the launcher, after it observes profiler termination."""
    _collect(name, sealing=True)


def gather(name):
    return _collect(name, sealing=False)


def same_board(runs):
    """Compare privately, only after gathering a completely supervised set."""
    if all(r["id"] in HISTORY for r in runs):
        return
    devices = set()
    for r in runs:
        require(r["id"] not in HISTORY, "inconsistent study generation")
        logs = run_path("trace-raw-" + r["id"])
        seal = private(logs / "completion.json")
        raw = (logs / "process.json").read_bytes()
        require(
            fingerprint(r) == seal["evidence"]
            and sha256(raw).hexdigest() == seal["private"]["process.json"],
            "device evidence changed after gathering",
        )
        devices.add(uuid_text(strict_json(raw)["uuid"]))
    require(len(devices) == 1, "workloads ran on different physical devices")


def export(name, names, tok=None):
    run_path(name)
    data = {"format": FORMAT, "runs": [gather(i) for i in names]}
    same_board(data["runs"])
    summary = report(data, tok if tok is not None else tokenizer())
    RESULTS.mkdir(exist_ok=True)
    result = RESULTS / (name + ".json")
    path = RESULTS / (name + ".json.gz")
    if result.exists() or path.exists():
        raise FileExistsError("preserve previous results")
    with path.open("xb") as out:
        out.write(
            gzip.compress(
                json.dumps(
                    data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode(),
                mtime=0,
            )
        )
    write(result, {"sha256": digest(path), **summary})


def archived(name, tok=None):
    run_path(name)
    path = RESULTS / (name + ".json.gz")
    saved = private(RESULTS / (name + ".json"))
    require(digest(path) == saved["sha256"], "host archive digest")
    data = strict_json(gzip.decompress(path.read_bytes()))
    actual = report(data, tok)
    require(
        typed_equal({"sha256": saved["sha256"], **actual}, saved),
        "changed host measurements",
    )
    return data, actual


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument(
        "--export",
        nargs=4,
        metavar=("CONTROL_GRAPH", "TRACE_GRAPH", "TRACE_NATIVE", "CONTROL_NATIVE"),
    )
    p.add_argument("--tokens", action="store_true")
    args = p.parse_args()
    tok = tokenizer() if args.tokens else None
    if args.export:
        export(args.name, args.export, tok)
    _, out = archived(args.name, tok)
    print(json.dumps(out["pairs"], indent=2))
