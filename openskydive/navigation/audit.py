"""Check actual calls, transport and binding using the original routes on CPU."""

import json
from itertools import pairwise
from math import isfinite

from ..paired.evidence import load, require
from . import DOCS, FIXTURES, PROTOCOL, RESEARCH, WARM, check_manifest, inputs, plan
from .routes import Reply, request, route
from .run import warmups

COLLECTOR = {
    "__init__.py": "9d8c9438658cff81fef96e3c879ec8a4c14d0ecbc623fa977fb538483b7d429b",
    "routes.py": "027292e1dc2440077f8c16221d57c8615b17a39814cf59d1de244b1090e76ef9",
    "run.py": "18fc1d73302866e466867733aa2ec7a968ab95900b9ec48ced9e508e5fb59ff0",
}
EOS = {248044, 248046}
FORMAT = "openskydive.navigation.v1"


def number(x):
    return type(x) in (float, int) and isfinite(x)


def exact(first, second):
    # Python considers True, 1 and 1.0 equal, including inside dataclasses'
    # serialized session, version and timestamp fields.
    return json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )


def check_decode(d, wall, tok=None):
    ids, src, steps, n = d["ids"], d["input_ids"], d["cuda"], d["tokens"]
    require(
        set(d)
        == {
            "prompt",
            "limit",
            "start",
            "checks",
            "raw",
            "tokens",
            "end",
            "cuda",
            "input_ids",
            "ids",
        }
        and type(n) is int
        and type(d["limit"]) is int
        and type(d["raw"]) is str
        and 0 <= n <= d["limit"]
        and len(src) > 0
        and len(ids) == len(steps) == len(d["checks"]) - 1
        and all(type(v) is int and 0 <= v < 248320 for v in ids + src)
        and not EOS.intersection(ids[:n])
        and (
            (len(ids) == n + 1 and ids[-1] in EOS) if n < d["limit"] else len(ids) == n
        ),
        "invalid greedy token count or EOS",
    )
    require(
        all(number(v) for v in (d["start"], *d["checks"], d["end"]))
        and 0 <= d["start"] <= d["checks"][0] <= d["checks"][-1] <= d["end"] <= wall,
        "decode bounds",
    )
    for i, step in enumerate(steps):
        require(
            set(step) == {"start", "submitted", "cuda_ms"}
            and all(number(v) for v in step.values())
            and d["checks"][i]
            <= step["start"]
            <= step["submitted"]
            <= d["checks"][i + 1]
            and step["cuda_ms"] > 0,
            "invalid forward timing",
        )
    if tok is not None:
        require(
            src == tok.encode(d["prompt"], add_special_tokens=False)
            and tok.decode(ids[:n], skip_special_tokens=True) == d["raw"],
            "tokenizer mismatch",
        )


def check_row(row, item, source, tok=None):
    require(
        set(row)
        == set(item)
        | {"request", "decode", "result", "wall_ms", "peak_alloc_mib", "board"}
        and all(row[k] == v for k, v in item.items())
        and exact(row["request"], request(source)),
        "wrong request",
    )
    wall = row["wall_ms"]
    require(
        type(wall) is float
        and isfinite(wall)
        and wall >= 0
        and type(row["peak_alloc_mib"]) is float
        and isfinite(row["peak_alloc_mib"])
        and row["peak_alloc_mib"] > 0,
        "invalid host evidence",
    )
    board = row["board"]
    require(
        board
        and all(
            len(b) == 6
            and all(number(v) for v in b)
            and b[0] <= wall
            and 0 <= b[1] <= 100
            and all(v >= 0 for v in b[2:])
            for b in board
        )
        and -3001 <= board[0][0] <= 0
        and all(b[0] >= 0 for b in board[1:])
        and all(a[0] <= b[0] for a, b in pairwise(board)),
        "board evidence",
    )
    d = row["decode"]
    model = Reply(d["raw"], d["tokens"]) if d is not None else Reply("")
    if tok is not None:
        model.tok = tok
    out = route(item["arm"], model, source)
    require((d is None) == (model.call is None), "fabricated or missing decode")
    if d is not None:
        require(
            model.call == {"prompt": d["prompt"], "limit": d["limit"]},
            "wrong prompt or limit",
        )
        check_decode(d, wall, tok)
    require(
        exact(row["result"], out) and bool(out["steps"]) == (out["status"] == "ready"),
        "binding mismatch",
    )


def verify(meta, rows, tok=None):
    require(
        set(meta) == {"format", "manifest", "startup", "warmups", "finish"}
        and meta["format"] == FORMAT,
        "unknown language archive",
    )
    manifest = meta["manifest"]
    check_manifest(manifest)
    require(
        manifest["backbone"] == load(RESEARCH / "backbone.json")
        and manifest["idle_fields"]
        == ["seconds_relative_to_admission", "gpu_util_pct", "free_mib"]
        and manifest["board_fields"]
        == ["ms", "gpu_util_pct", "used_mib", "free_mib", "temp_c", "power_w"],
        "wrong backbone or telemetry units",
    )
    idle = manifest["idle"]
    require(
        len(idle) >= 7
        and all(
            len(s) == 3 and all(number(v) for v in s) and 0 <= s[1] <= 100 and s[2] >= 0
            for s in idle
        )
        and idle[-1][0] == 0
        and idle[-7][0] <= -30
        and all(0 <= busy <= 15 and free >= 20480 for _, busy, free in idle[-7:])
        and all(a[0] < b[0] for a, b in pairwise(idle)),
        "continuous idle admission",
    )
    start = meta["startup"]
    require(
        start["protocol"] == PROTOCOL
        and start["collector"] == COLLECTOR
        and start["docs"] == DOCS
        and start["inputs"] == dict(FIXTURES.values())
        and number(start["load_ms"])
        and start["load_ms"] > 0
        and start["dtype"] == "bfloat16"
        and start["attention"] == "sdpa"
        and start["eos"] == sorted(EOS)
        and start["greedy"] is True
        and start["prefix_callback"] is False,
        "wrong navigation startup",
    )
    for item, row in zip(warmups(), meta["warmups"], strict=True):
        check_row(row, item, WARM, tok)
    sources = inputs()
    for item, row in zip(plan(), rows, strict=True):
        check_row(row, item, sources[item["cohort"], item["id"]], tok)
    calls = sum(r["decode"] is not None for r in [*meta["warmups"], *rows])
    require(
        meta["finish"]
        == {"trials": len(rows), "warmups": len(warmups()), "calls": calls},
        "incomplete collection",
    )
