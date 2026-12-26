"""Optional Windows experiment scoped to the calling worker's Reader forward."""

import ctypes
import os
import sys
from copy import copy
from math import isfinite
from threading import current_thread, main_thread

import torch

from ..paired.evidence import require
from .placement import SCHEMA as PLACEMENT

SCHEMA = "openskydive.reader_thread_affinity.v1"
CLASSES = {"A": None, "H": 1, "L": 0}
FULL = [16, 16]
INVENTORY = {"format": PLACEMENT, "classes": [[0, 16], [1, 16]]}


def declaration(arm):
    require(type(arm) is str and arm in CLASSES, "unknown Reader schedule")
    return {
        "format": SCHEMA,
        "arm": arm,
        "requested": [
            n if CLASSES[arm] in (None, i) else 0 for i, n in enumerate(FULL)
        ],
        "torch_threads": 1,
        "omp_threads": 1,
        "mkl_threads": 1,
    }


class GroupAffinity(ctypes.Structure):
    _fields_ = [
        ("Mask", ctypes.c_size_t),
        ("Group", ctypes.c_uint16),
        ("Reserved", ctypes.c_uint16 * 3),
    ]


class WindowsThread:
    """GetCurrentThread is a pseudo-handle resolved on the calling thread only."""

    def __init__(self):
        require(
            sys.platform == "win32" and ctypes.sizeof(ctypes.c_size_t) == 8,
            "Reader affinity requires 64-bit Windows",
        )
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._current = kernel.GetCurrentThread
        self._current.argtypes = []
        self._current.restype = ctypes.c_void_p
        self._get = kernel.GetThreadGroupAffinity
        self._get.argtypes = [ctypes.c_void_p, ctypes.POINTER(GroupAffinity)]
        self._get.restype = ctypes.c_int
        self._set = kernel.SetThreadAffinityMask
        self._set.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._set.restype = ctypes.c_size_t

    def read(self):
        value = GroupAffinity()
        if not self._get(self._current(), ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        require(value.Group == 0, "unexpected processor group")
        return value.Mask

    def apply(self, mask):
        require(
            current_thread() is not main_thread(), "do not restrict the main thread"
        )
        previous = self._set(self._current(), mask)
        if not previous:
            raise ctypes.WinError(ctypes.get_last_error())
        return previous


class Schedule:
    def __init__(self, placement, arm, *, api=None):
        self.info = declaration(arm)
        require(
            placement.manifest() == INVENTORY
            and all(g == 0 and 0 <= n < 64 for g, n in placement.classes),
            "expected a single complete Windows processor group",
        )
        self.masks = [
            sum(1 << n for (_, n), c in placement.classes.items() if c == kind)
            for kind in (0, 1)
        ]
        self.full = self.masks[0] | self.masks[1]
        self.selected = self.full if arm == "A" else self.masks[CLASSES[arm]]
        self.api = WindowsThread() if api is None else api

    def manifest(self):
        require(
            torch.get_num_threads() == 1
            and os.environ.get("OMP_NUM_THREADS")
            == os.environ.get("MKL_NUM_THREADS")
            == "1"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "use the single-threaded CPU supervisor",
        )
        return self.info

    def counts(self, mask):
        return [(mask & m).bit_count() for m in self.masks]

    def wrap(self, vision, journal):
        # Keep the original module and its hooks. Only this episode's shallow
        # copy calls the wrapper, after resize and before pooling in observe().
        proxy = copy(vision)
        journal.reader_affinity = []

        def forward(x):
            return self.call(vision.reader, x, journal.at, journal.reader_affinity)

        proxy.reader = forward
        return proxy

    def call(self, reader, x, clock, traces):
        require(current_thread() is not main_thread(), "Reader must run on a worker")
        record = {"start": clock(), "threads": torch.get_num_threads()}
        traces.append(record)
        require(record["threads"] == 1, "unexpected Reader intra-op threads")
        original = self.api.read()
        record["original"] = self.counts(original)
        require(original == self.full, "worker already restricted")
        changed = self.selected != original
        previous = self.api.apply(self.selected) if changed else original
        try:
            require(previous == original, "worker mask changed during application")
            applied = self.api.read()
            record["active"] = self.counts(applied)
            require(applied == self.selected, "worker affinity did not take effect")
            record["bound_at"] = clock()
            return reader(x)
        finally:
            # Also restore after a failed readback, a model exception or a
            # cancelled caller. Never run an event-loop callback while bound.
            try:
                record["returned_at"] = clock()
                actual = self.api.read()
                record["on_return"] = self.counts(actual)
                require(
                    actual == self.selected, "worker affinity changed during Reader"
                )
            finally:
                replaced = self.api.apply(original) if changed else original
                restored = self.api.read()
                record["restored"] = self.counts(restored)
                record["end"] = clock()
                require(restored == original, "worker affinity restoration failed")
                require(
                    replaced == self.selected, "unexpected worker mask at restoration"
                )


def verify_affinity(manifest, row):
    """A legacy episode omits both fields. New episodes bind one scope per forward."""
    if "reader_affinity" not in manifest:
        require("reader_affinity" not in row, "undeclared worker affinity")
        return
    config = manifest["reader_affinity"]
    require(type(config) is dict, "invalid worker configuration")
    expected = declaration(config.get("arm"))
    require(
        config == expected
        and all(
            type(config[k]) is int
            for k in ("torch_threads", "omp_threads", "mkl_threads")
        )
        and all(type(n) is int for n in config["requested"])
        and manifest.get("reader_placement") == INVENTORY
        and manifest.get("close_in_reader") is False
        and manifest.get("comparison") is True
        and manifest.get("receipt_publication_schema") is not None,
        "invalid worker configuration",
    )
    traces = row.get("reader_affinity")
    spans = row["timings"]["cpu_reader"]
    predictions = [o for o in row["readings"] if o["reason"] != "cache"]
    require(
        type(traces) is list and len(traces) == len(spans) == len(predictions) > 0,
        "missing worker affinity intervals",
    )
    target = CLASSES[config["arm"]]
    prev = 0
    for scope, span, obs in zip(traces, spans, predictions, strict=True):
        require(
            type(scope) is dict
            and set(scope)
            == {
                "start",
                "threads",
                "original",
                "active",
                "bound_at",
                "returned_at",
                "on_return",
                "restored",
                "end",
            },
            "incomplete worker affinity interval",
        )
        require(
            type(scope["threads"]) is int
            and scope["threads"] == 1
            and scope["original"] == scope["restored"] == FULL
            and scope["active"] == scope["on_return"] == config["requested"]
            and all(
                type(n) is int
                for k in ("original", "active", "on_return", "restored")
                for n in scope[k]
            )
            and (
                target is None or span["before_class"] == span["after_class"] == target
            ),
            "inconsistent worker affinity or CPU endpoints",
        )
        stamps = [
            prev,
            obs["start"],
            scope["start"],
            scope["bound_at"],
            span["start"],
            span["end"],
            scope["returned_at"],
            scope["end"],
            obs["end"],
        ]
        require(
            all(type(t) in (int, float) and isfinite(t) for t in stamps)
            and stamps == sorted(stamps)
            and span["end"] > span["start"],
            "worker affinity outside forward or prediction",
        )
        prev = obs["end"]
