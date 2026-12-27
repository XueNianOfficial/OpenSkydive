"""Link both controlled waves to the registered process order and original JSON bytes."""

import json
from bisect import bisect_right
from datetime import datetime
from hashlib import sha256

from ..duplex.device_overlap_audit import typed_equal
from ..online.archive import FORMAT as ONLINE_FORMAT
from ..online.publication_study import fingerprint, raw_digest, verify_envelope
from ..online.run import consumer_contract
from ..overlap.disclosure import fields
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require, run_path
from ..paired.exposure import stamp_ns as ns
from ..recall.verified import ONLINE_PUBLICATION
from . import load, plan, supervise

COLLECTOR = "3c27ecc0dc66ac8bcb95d5e076b4b6f84151a1ec"
SOURCES = "389e55d97595ea107500a5d4557c27e708327e2c2ef8e52735989affc02651ce"
PIN = "8ffb188f2caacd5c550a97330a2c2bd819155ab5cb4c842352fabdd8220c0981"
IMPORTS = "45e3bde5e04a61c8a41f621ea81f87bef36135c48aee5562a3ce1a9696619bce"
RECEIPTS = {
    1: "141b469579113da2beb7e8e5949f31dedb392ef1541d869f772d9b476a094fe1",
    2: "15f24268150237318a3b13e5ca4ddc1d1f80992a52ee49468a27d10cd843e2ba",
}
OUTER = ROOT / "artifacts" / "agent2-publication-checks"


def stamp(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo and not parsed.utcoffset(), "expected UTC clock")
    return parsed


def samples_digest(rows):
    return sha256("".join(json.dumps(s) + "\n" for s in rows).encode()).hexdigest()


def original_wave(index):
    folder = plan.series(index)
    pre = private(folder / "preflight.json")
    complete = supervise.completed(index, pre)
    latest = [
        p
        for p in OUTER.glob(f"rpage{index}-outer-*/receipt.json")
        if private(p)["status"] == 0
    ]
    require(len(latest) == 1, "expected one successful outer supervisor")
    receipt = private(latest[0])
    console = latest[0].with_name("console.log")
    lines = console.read_text("utf8").splitlines()
    require(
        digest(latest[0]) == RECEIPTS[index]
        and digest(console) == receipt["console"]
        and lines[0].endswith(PIN)
        and lines[-1] == f"verified wave {index} " + fingerprint(complete)
        and [line.split(" ", 1)[0] for line in lines[1:-1]] == plan.wave(index),
        "different outer console or confirmation",
    )
    return {
        "outer": receipt,
        "preflight": pre,
        "complete": complete,
        "guard": private(folder / "guard.json"),
        "during": load.ledger(folder / "during.jsonl"),
    }


def original_process(name):
    return {k: private(plan.private(name) / f"{k}.json") for k in ("launch", "exit")}


def verify_wave(index, rec, earlier=None):
    fields(rec, ("outer", "preflight", "complete", "guard", "during"))
    pre = rec["preflight"]
    done, guard, during = rec["complete"], rec["guard"], rec["during"]
    outer = rec["outer"]
    fields(done, ("pin", "batches", "guard", "during", "end"))
    fields(guard, ("wave", "screen", "start", "admitted", "latest", "samples"))
    fields(
        outer,
        (
            "wave",
            "head",
            "pin",
            "start",
            "latest",
            "cutoff",
            "end",
            "status",
            "console",
        ),
    )
    require(
        done["pin"] == outer["pin"] == fingerprint(pre) == PIN
        and (pre["settings"]["revision"] == outer["head"] == COLLECTOR)
        and pre["settings"]["sources"] == SOURCES
        and typed_equal(outer["wave"], index)
        and typed_equal(outer["status"], 0)
        and outer["latest"] == guard["latest"]
        and list(done["batches"]) == plan.wave(index)
        and raw_digest(guard) == done["guard"]
        and raw_digest(outer) == RECEIPTS[index]
        and samples_digest(during) == done["during"]
        and during,
        "different preflight, collector or runtime ledger",
    )
    load.verify_guard(guard, index)
    for sample in during:
        load.valid(sample)
    start = stamp(outer["start"])
    require(
        (earlier is None or earlier < start)
        and start < stamp(guard["start"])
        and stamp(guard["admitted"])
        < stamp(done["end"])
        <= stamp(outer["end"])
        < stamp(outer["cutoff"]),
        "inconsistent outer supervisor times",
    )


def console_bytes(name, post):
    grid = post["grid_index"]
    lines = [f"{name} {k} {len(v)} complete" for k, v in grid.items()]
    lines.append(name + " exit " + fingerprint(grid))
    return ("\r\n".join(lines) + "\r\n").encode("utf8")


def verify_batch(name, wave, process, meta, rows, previous):
    fields(meta, ("manifest", "postflight", "format"))
    manifest, post = meta["manifest"], meta["postflight"]
    pre = wave["preflight"]
    settings = pre["settings"]
    _, offset, arm = plan.DESIGN[name]
    expected = {
        "launch.json": raw_digest(process["launch"]),
        "exit.json": raw_digest(process["exit"]),
        "console.log": sha256(console_bytes(name, post)).hexdigest(),
    }
    require(
        wave["complete"]["batches"][name] == expected
        and manifest["config"] == fingerprint(settings)
        and fingerprint(manifest["models"]) == plan.MODELS
        and fingerprint(manifest["sources"]) == SOURCES
        and all(manifest[k] == settings[k] for k in ("python", "packages", "edge"))
        and fingerprint(manifest["order"]) == plan.ORDERS[offset]
        and typed_equal(manifest["reader_partition"], plan.selection(name))
        and manifest["reader_partition"]["arm"] == arm
        and typed_equal(manifest["offset"], offset)
        and typed_equal(manifest["pairs"], 1)
        and manifest["close_in_reader"] is False
        and manifest["comparison"] is True
        and consumer_contract(manifest)["format"] == ONLINE_FORMAT == ONLINE_PUBLICATION
        and type(manifest["pool_and_check_ns"]) is int
        and manifest["pool_and_check_ns"] > 0
        and typed_equal(pre["workers"], manifest["worker_check"])
        and typed_equal(pre["workers"], post["worker_check"]),
        "different treatment, inputs or worker evidence",
    )
    imports = post["partition_imports"]
    require(
        imports == sorted(set(imports))
        and fingerprint(imports) == IMPORTS
        and {f"openskydive/page_study/{module}.py" for module in plan.FILES}
        <= set(imports)
        <= manifest["sources"].keys()
        and typed_equal(post["sessions"], 2)
        and post["torch_cuda_initialized"] is False
        and list(post["grid_index"]) == [row["run"] for row in rows]
        and len(rows) == 2,
        "incomplete CPU or grid receipt",
    )
    end = verify_envelope(
        meta,
        rows,
        process,
        previous,
        collector=COLLECTOR,
        args=plan.arguments(name, PIN),
        schema=ONLINE_FORMAT,
        probe=False,
    )
    require(end < stamp(wave["complete"]["end"]), "child after wave completion")
    return end


def original_batch(name):
    folder = run_path(name)
    manifest = private(folder / "manifest.json")
    post = private(folder / "postflight.json")
    require(
        fingerprint(manifest["order"]) == plan.ORDERS[plan.DESIGN[name][1]],
        "unknown local session order",
    )
    rows = [private(folder / (v["run"] + ".json")) for v in manifest["order"]]
    return (
        original_process(name),
        {
            "format": ONLINE_FORMAT,
            "manifest": manifest,
            "postflight": post,
        },
        rows,
    )


def latest(row):
    """Also check which prediction was visible at every read and refused cache hit."""
    emitted = [r for r in row["readings"] if "published_at" in r]
    by_seq = {o["seq"]: o for o in emitted}
    times = [ns(o["published_at"]) for o in emitted]
    require(
        len(by_seq) == len(emitted) and times == sorted(times),
        "ambiguous publication sequence",
    )
    for read in (*row["reads"], *row["rejects"]):
        end = ns(read["end"])
        i = bisect_right(times, end)
        source = by_seq.get(read["source"])
        require(
            i
            and emitted[i - 1]["seq"] == read["seq"]
            and emitted[i - 1]["source"] == read["source"]
            and source is not None
            and source["source"] == source["seq"]
            and source["reason"] != "cache"
            and source["generation"]
            == source["signal_generation"]
            == read["generation"]
            and ns(source["published_at"]) <= times[i - 1]
            and end <= ns(row["producer_end"]["closing_at"]),
            "read or rejection was not backed by the latest live publication",
        )


def load_report(wave, processes):
    def summarize(samples):
        busy = [100 * (total - idle) / total for _, idle, total in samples]
        return {
            "intervals": len(samples),
            "seconds": sum(v[0] for v in samples) / load.SECOND,
            "mean_pct": sum(busy) / len(busy),
            "min_pct": min(busy),
            "max_pct": max(busy),
            "above_35": sum(v > 35 for v in busy),
        }

    guard = wave["guard"]
    first, *_, last = processes
    start = stamp(first["launch"]["start"])
    delay = (start - stamp(guard["admitted"])).total_seconds()
    span = (stamp(last["exit"]["end"]) - start).total_seconds()
    during = summarize(wave["during"])
    require(
        0 <= delay < 1
        and start < stamp(guard["latest"])
        and abs(during["seconds"] - span) < 2,
        "stale admission or incomplete runtime load",
    )
    return {
        "start": first["launch"]["start"],
        "end": last["exit"]["end"],
        "admission_to_launch_s": delay,
        "screen": summarize(guard["samples"]),
        "admitted": summarize(guard["samples"][-load.INTERVALS :]),
        "during": during,
    }
