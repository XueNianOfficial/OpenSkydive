"""Preflight and sequential supervision for the six Reader scheduling permutations."""

import argparse
import hashlib
import io
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from ..paired import ROOT
from ..paired.evidence import load, require, run_path, write
from .affinity import Schedule, declaration
from .models import cpu_models
from .placement import Placement
from .publication_study import MODELS, fingerprint
from .run import imported_sources, order, sources
from .supervise import head, supervise

PROTOCOL = "4b07d36ea4dd820a173b10ef6459a994bde44cd6"
BASE = "1e85c9a69b1cf0bc69f1e690f3d5f5f2f83c679d"
FROZEN = (
    "online/actor",
    "online/models",
    "online/score",
    "online/placement",
    "recall/__init__",
    "recall/verified",
    "relay/model",
    "relay/environment",
    "studio/capture",
    "paired/bridge",
    "duplex/streams",
)
ORDERS = {
    17: "7f1af71449db26762af256b7bf402ef8f27155d5e5c9e4e586bad9b3fbab45bc",
    18: "7a906ae209c12bff61e801cdfbc65f9f8846126670126755b4a2cabe13915a9e",
    19: "4e548f593a61e394d24e554dd3524f21ae5560c546678ea182eeffaff2950677",
    20: "03ef7bb25e17011fbd712858a78228f14ce40656de16fdb4185f65448ece92f3",
    21: "9f59befdaff4c6071afde514de776330ff3769f67c0334e94053937b6a4bead4",
    22: "407eba5fbfbdbdf25af3725193253e7753ea784cb21d1025d678bbb1bedb0f20",
}
SEQUENCES = ("AHL", "HLA", "LAH", "LHA", "HAL", "ALH")
DESIGN = {
    f"rclass{3 * i + j:02d}": (arm, i + 17)
    for i, sequence in enumerate(SEQUENCES)
    for j, arm in enumerate(sequence, 1)
}


def git_digests(revision, paths):
    """Hash committed bytes, including any checkout line-ending differences."""
    paths = list(paths)
    query = "".join(f"{revision}:{s}\n" for s in paths).encode()
    blobs = io.BytesIO(
        subprocess.check_output(["git", "cat-file", "--batch"], cwd=ROOT, input=query)
    )
    result = {}
    for path in paths:
        fields = blobs.readline().split()
        require(len(fields) == 3 and fields[1] == b"blob", "missing committed source")
        result[path] = hashlib.sha256(blobs.read(int(fields[2]))).hexdigest()
        require(blobs.read(1) == b"\n", "incomplete git payload")
    require(not blobs.read(), "extra git payload")
    return result


def probe():
    """Real worker API with a sentinel call and a synthetic exception, no model."""
    placement = Placement()
    records = {}
    for arm in "AHL":
        schedule = Schedule(placement, arm)
        info = schedule.manifest()
        trials = []

        def sentinel(fail, schedule=schedule):
            current = placement.current()
            require(schedule.api.read() == schedule.selected, "unexpected active mask")
            if fail:
                raise ArithmeticError("preflight sentinel")
            return placement.endpoints(current)

        endpoints = schedule.call(sentinel, False, perf_counter, trials)
        try:
            schedule.call(sentinel, True, perf_counter, trials)
        except ArithmeticError as exc:
            require(str(exc) == "preflight sentinel", "unexpected probe exception")
        else:
            raise ValueError("preflight exception lost")
        require(
            schedule.api.read() == schedule.full
            and len(trials) == 2
            and all(
                t["active"] == t["on_return"] == info["requested"]
                and t["original"] == t["restored"] == [16, 16]
                for t in trials
            ),
            "incomplete probe",
        )
        require(
            all(
                info["requested"][endpoints[k]] for k in ("before_class", "after_class")
            ),
            "worker endpoint outside requested set",
        )
        records[arm] = {
            "endpoints": endpoints,
            "active": trials[0]["active"],
            "restored": trials[0]["restored"],
            "restored_after_error": trials[1]["restored"],
        }
    return records


def preflight():
    revision = head()
    inventory = sources(extended=True)
    require(
        inventory == git_digests(revision, inventory),
        "worktree bytes differ from commit",
    )
    frozen = git_digests(BASE, [f"openskydive/{s}.py" for s in FROZEN])
    require(frozen.items() <= inventory.items(), "baseline code changed")
    for off, expected in ORDERS.items():
        require(fingerprint(order(1, off)) == expected, "layout changed")
    require(fingerprint(cpu_models().meta) == MODELS, "wrong local checkpoints")
    with ThreadPoolExecutor(max_workers=1) as executor:
        trials = executor.submit(probe).result()
    require(
        set(imported_sources()) <= inventory.keys() and not torch.cuda.is_initialized(),
        "unexpected imports or CUDA context",
    )
    return {
        "protocol": PROTOCOL,
        "head": revision,
        "sources": fingerprint(inventory),
        "source_count": len(inventory),
        "models": MODELS,
        "probe": trials,
    }


def collect(pre):
    require(head() == pre["head"], "preflight revision changed")
    for name in DESIGN:
        require(
            not any(run_path(prefix + name).exists() for prefix in ("", "trace-raw-")),
            "occupied batch ID",
        )
    output = run_path("trace-raw-rclass")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "preflight.json", pre)
    for name, (arm, offset) in DESIGN.items():
        require(head() == pre["head"], "changed collector")
        print(name, arm, offset, flush=True)
        status = supervise(name, offset, explicit=True, reader_schedule=arm)
        require(
            type(status) is int and status == 0,
            f"{name}: preserve failed process and pause",
        )
        m = load(run_path(name) / "manifest.json")
        require(
            m["reader_affinity"] == declaration(arm)
            and fingerprint(m["sources"]) == pre["sources"]
            and fingerprint(m["models"]) == MODELS
            and fingerprint(m["order"]) == ORDERS[offset],
            "wrong schedule, models or collector",
        )
    write(output / "complete.json", {"head": head(), "batches": list(DESIGN)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect",
        action="store_true",
        help="After preflight, collect the 18 fixed IDs once",
    )
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    pre = preflight()
    print(pre, flush=True)
    if args.collect:
        collect(pre)
