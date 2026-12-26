"""Export and reproduce browser memory experiments; preserve raw logs under artifacts."""

import argparse
import gzip
import json
import re

import numpy as np
import torch

from ..paired import ROOT
from ..paired.evidence import digest, load, require, run_path, write
from ..paired.publication import verify_publications
from ..paired.record import verify_rgb
from ..recall.verified import ONLINE_PUBLICATION
from . import SEED
from .affinity import verify_affinity
from .audit import check_trace
from .models import cpu_models
from .placement import verify_placement
from .run import consumer_contract, order, playback
from .score import report

ARCHIVE = ROOT / "research" / "online"
FORMAT = ONLINE_PUBLICATION


def check_worker_sources(manifest, post):
    """The scheduled collector always records one pair and the runtime imports."""
    if "reader_affinity" not in manifest:
        require("imported_sources" not in post, "undeclared worker source evidence")
        return
    files = manifest.get("sources")
    imports = post.get("imported_sources")
    required = {
        "openskydive/online/" + name + ".py"
        for name in ("actor", "affinity", "models", "placement", "run")
    }
    require(
        type(manifest.get("pairs")) is int
        and manifest["pairs"] == 1
        and type(post.get("sessions")) is int
        and post["sessions"] == 2
        and type(files) is dict
        and all(
            type(name) is str
            and re.fullmatch(r"openskydive/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py", name)
            and type(value) is str
            and re.fullmatch("[a-f0-9]{64}", value)
            for name, value in files.items()
        )
        and type(imports) is list
        and all(type(s) is str for s in imports)
        and imports == sorted(set(imports))
        and required <= set(imports) <= files.keys(),
        "missing or invalid worker source evidence",
    )


def check(meta, rows, models=None):
    m, p = meta["manifest"], meta["postflight"]
    check_worker_sources(m, p)
    require(
        meta["format"] == FORMAT
        and m["seed"] == SEED
        and m["scope"] == "isolated_headless_edge_cpu_reader_effect_receipt_live_delta"
        and p["sessions"] == 2 * m["pairs"]
        and p["torch_cuda_initialized"] is False
        and p["ended_utc"] >= m["started_utc"],
        "session metadata",
    )
    require(
        type(m.get("comparison", False)) is bool
        and type(m.get("publication", False)) is bool
        and type(m.get("publication_lifecycle", False)) is bool
        and (not m.get("publication_lifecycle") or m.get("publication"))
        and type(m.get("close_in_reader", False)) is bool
        and (not m.get("close_in_reader") or m.get("publication_lifecycle"))
        and m["order"]
        == order(m["pairs"], m["offset"], comparison=m.get("comparison", False)),
        "session schedule changed",
    )
    if models:
        require(m["models"] == models.meta, "wrong local models")
    contract = consumer_contract(m)
    schema = contract["format"] if contract is not None else None
    for row, item in zip(rows, m["order"], strict=True):
        verify_placement(m, row["timings"]["cpu_reader"])
        verify_affinity(m, row)
        check_trace(
            row,
            item,
            publication_schema=schema,
            trace_receipt_contract=m.get("trace_receipt_contract", False),
        )
        if m.get("publication"):
            verify_publications(row, lifecycle=m.get("publication_lifecycle", False))
        else:
            require(
                "producer_end" not in row
                and all(
                    not {
                        "published_at",
                        "observed_at",
                        "signal_generation",
                        "signal_closing",
                    }.intersection(o)
                    for o in row["readings"]
                ),
                "unexpected publication evidence",
            )
        require(
            ("close_probe" in row) == m.get("close_in_reader", False),
            "shutdown probe declaration",
        )
        if m.get("publication_lifecycle"):
            # Actor.query ends with a get(). Only the explicit shutdown probe
            # can force another generation between its final read and close.
            require(
                row["producer_end"]["generation"]
                == row["reads"][-1]["generation"]
                + int(m.get("close_in_reader", False)),
                "unexplained generation at shutdown",
            )
        if m.get("close_in_reader"):
            probe = row["close_probe"]
            end = row["producer_end"]
            result = row["readings"][-1]
            last = row["timings"]["cpu_reader"][-1]
            require(
                end["unpublished"] == [result["seq"]]
                and row["end"]
                <= probe["armed"]
                <= last["start"]
                <= probe["forward_at"]
                == last["end"]
                <= end["closing_at"]
                <= probe["released_at"]
                <= result["end"]
                <= end["drained_at"]
                and all(r["end"] <= row["end"] for r in row["reads"]),
                "no in-flight Reader at shutdown",
            )
        if models:
            replay = playback(row, models.nets)
            for kind, outputs in replay.items():
                for pred, stored in zip(outputs, row["shadow"][kind], strict=True):
                    require(
                        pred["index"] == stored["index"]
                        and pred["proposal"] == stored["proposal"]
                        and np.allclose(
                            pred["logits"], stored["logits"], rtol=1e-5, atol=1e-5
                        ),
                        "local policy replay mismatch",
                    )
    return report(rows)


def local(name):
    folder = run_path(name)
    m = load(folder / "manifest.json")
    meta = {
        "format": FORMAT,
        "manifest": m,
        "postflight": load(folder / "postflight.json"),
    }
    ids = [entry["run"] for entry in m["order"]]
    require(
        all(re.fullmatch("s[0-9]{3}", key) for key in ids)
        and set(ids) == {f.stem for f in folder.glob("s*.json")},
        "incomplete or mixed session",
    )
    rows = [load(folder / (key + ".json")) for key in ids]
    result = check(meta, rows)
    for key in sorted({f["rgb"] for row in rows for f in row["captures"]}):
        require(re.fullmatch("[0-9a-f]{64}", key), "invalid image key")
        verify_rgb(folder / "images" / (key + ".png"), key)
    return meta, rows, result


def export(name):
    meta, rows, result = local(name)
    ARCHIVE.mkdir(exist_ok=True)
    target = ARCHIVE / f"{name}.jsonl.gz"
    summary = ARCHIVE / f"{name}.json"
    if target.exists() or summary.exists():
        raise FileExistsError("choose a new id or pass --verify")
    with (
        target.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
    ):
        for row in (meta, *rows):
            gz.write(
                json.dumps(
                    row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode("utf8")
                + b"\n"
            )
    write(summary, {"archive_sha256": digest(target), **result})


def archived(name, models=None):
    run_path(name)
    path = ARCHIVE / f"{name}.jsonl.gz"
    data = load(ARCHIVE / f"{name}.json")
    require(data.pop("archive_sha256") == digest(path), "session digest")
    with gzip.open(path, "rt", encoding="utf8") as gz:
        meta = json.loads(next(gz))
        rows = [json.loads(line) for line in gz]
    require(check(meta, rows, models) == data, "session report changed")
    return meta, rows, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--weights",
        action="store_true",
        help="also reproduce all shadow logits with the same local weights",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    nets = cpu_models() if args.weights else None
    for name in args.ids:
        if not args.verify:
            export(name)
        _, _, result = archived(name, nets)
        print(
            name,
            result["passed"],
            "/",
            result["sessions"],
            "sessions;",
            result["clicks"],
            "/",
            result["queries"],
            "queries",
            result["deliveries"],
        )
