"""Frozen two-wave design. The page collector never changes the original online path."""

import platform
from importlib.metadata import version

import cv2
import torch

from ..online.models import cpu_models
from ..online.publication_study import MODELS, fingerprint
from ..online.reader_plan import ORDERS, git_digests
from ..online.run import order
from ..online.supervise import head
from ..paired import ROOT
from ..paired.evidence import digest, require, run_path
from ..stripe_study import archive, stripes
from ..stripe_study.run import ENV, cpu_only, utc
from ..transient.consumption_plan import imported, inventory

__all__ = ["ENV", "cpu_only", "utc"]

BASE = "b0b6e4fcca594716374f06c57648724ec0082e7f"
BASE_SHA = "93f52200abdbb9c38ce6466da54b13700235642500508c703fa793afb3372aa4"
PROTOCOL = "886c5fdd00c32beecbfab61d61fe6d501f14d06c"
DOCS = {
    "research/READER_PAGE_PROTOCOL.md": "6a76f8d8e8532b86b2de8e45ecf7aa40387f830bc08b2be2bac5a135a556450c",
    "research/READER_PAGE_PROTOCOL.en.md": "a5ba0e360e6e56f206675d65a66a7d9ee6cd108a7e4ca0b2f2f734018e17dac5",
}
ORDER_SHA = "3b6ca44303bd90cc833fd7e96f3e684227b3a1f0ad396147b026fe0c1544fa8f"
FILES = {"__init__", "plan", "reader", "load", "collect", "supervise"}
MODULE = "openskydive.page_study.supervise"
ARMS = ("H", "P4")
EDGE = "159.0.4402.78"
SCOPE = "isolated_headless_edge_cpu_reader_effect_receipt_live_delta"
FORMAT = "openskydive.reader_page.v1"


def design():
    first = [
        (offset, arm)
        for offset, direction in enumerate((1, -1, -1, 1, 1, -1), 17)
        for arm in ARMS[::direction]
    ]
    sequence = [*first, *reversed(first)]
    runs = {
        f"rpage{index + 1:02d}": [1 + index // 12, offset, arm]
        for index, (offset, arm) in enumerate(sequence)
    }
    require(fingerprint(runs) == ORDER_SHA, "changed page design")
    return runs


DESIGN = design()


def wave(index):
    require(type(index) is int and index in (1, 2), "unknown page wave")
    return [name for name, (n, _, _) in DESIGN.items() if n == index]


def series(index):
    wave(index)
    return run_path(f"trace-raw-rpage-wave{index}")


def private(name):
    require(name in DESIGN, "unknown page batch")
    return run_path("trace-raw-" + name)


def arguments(name, pin):
    require(name in DESIGN, "unknown page batch")
    return ["-X", "utf8", "-B", "-m", MODULE, "--child", name, "--pin", pin]


def selection(name):
    index, off, arm = DESIGN[name]
    return {
        "format": FORMAT,
        "batch": name,
        "wave": index,
        "arm": arm,
        "layout_order": ORDERS[off],
        "columns": list(stripes.SPLITS[1 if arm == "H" else 4]),
        "halo_columns": 0 if arm == "H" else stripes.HALO,
        "halo_pixels": 0 if arm == "H" else stripes.HALO * stripes.STEP,
        "class": 1,
        "helpers": 3,
        "worker_clock": "session_relative_ns",
        "outer_clock": "session_relative_ms",
    }


def git_check(revision, files):
    added = {f"openskydive/page_study/{name}.py" for name in FILES}
    old = {k: v for k, v in files.items() if k not in added}
    require(
        added <= files.keys()
        and len(old) == 380
        and fingerprint(old) == BASE_SHA
        and old == git_digests(BASE, old) == git_digests(PROTOCOL, old)
        and files == git_digests(revision, files)
        and DOCS == git_digests(PROTOCOL, DOCS) == git_digests(revision, DOCS),
        "different base, registered protocol or collector",
    )


def check_sources():
    revision = head()
    files = inventory()
    git_check(revision, files)
    require(
        {p: digest(ROOT / p) for p in DOCS} == DOCS
        and set(imported()) <= files.keys()
        and digest(archive.RAW) == archive.RAW_SHA
        and digest(archive.REPORT) == archive.REPORT_SHA
        and all(fingerprint(order(1, off)) == v for off, v in ORDERS.items()),
        "changed page sources, inputs or task order",
    )
    return revision, files


def settings(revision, files):
    return {
        "format": FORMAT,
        "protocol": PROTOCOL,
        "base": BASE,
        "revision": revision,
        "sources": fingerprint(files),
        "orders": ORDER_SHA,
        "weights": MODELS,
        "selection": archive.REPORT_SHA,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("torch", "playwright", "numpy")},
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "edge": EDGE,
        "env": ENV,
        "torch_threads": torch.get_num_threads(),
    }


def prepare():
    cpu_only()
    revision, files = check_sources()
    models = cpu_models()
    require(fingerprint(models.meta) == MODELS, "incorrect CPU weights")
    module = models.vision.reader.eval().requires_grad_(False)
    require(
        stripes.geometry(module) == (16, 45)
        and all(
            t.device.type == "cpu"
            and t.dtype == torch.float32
            and (t.ndim != 4 or t.is_contiguous(memory_format=torch.channels_last))
            for t in module.parameters()
        ),
        "unexpected Reader geometry or layout",
    )
    cpu_only()
    return settings(revision, files), files, models
