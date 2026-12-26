"""Constrain public short-window evidence to the reviewed non-identifying fields."""

import json
import re
from datetime import UTC, datetime
from hashlib import sha256

from ..paired.evidence import require

# These values describe the actual frozen local workload. New model, environment
# or source populations require explicit review before being exported.
STATIC = {
    "packages": "2dda38eeb6b811ea9723d38f86d324bc15caf2a3fe158c9fbb80c824cb6a6228",
    "backbone": "4590b9c1f7ab037445ad6318e7f7cfb7ce0fd46183de208d136c7861bc231139",
    "sha256": "f2e634c7a85b6bf4e462d1e7542a1ba70608bfd31db6dcc31ad7446de6ceb971",
    "published_audit": "0429a83031d062c8320dacaa1960867fb64845922079cf8b8a0b1547d7449cd6",
    "shards": "23d4159456184a1c5d717caf39e299e20795799273c5d5b8cfb9cb77c248a4a0",
}
HISTORICAL_SOURCES = "8ea4990d85919f5033be5d9572caf2235a1e0aec426712913f2fe61b0889513b"
# The supervised workload includes the three reviewed listwise sources from
# main@944fa7d. The 99-file pulse03 inventory remains pinned in transient.review.
REVIEWED_SOURCES = "d5b8d2ab0d631f27d177c9b1868a0175d7efd4ec1887e6bdcd3ae669892ee62d"
VERSION = "NVIDIA Nsight Systems version 2026.5.2.323-265239015215v0"


def fingerprint(value):
    return sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def fields(record, expected):
    require(
        type(record) is dict and set(record) == set(expected),
        "unexpected public fields",
    )


def manifest_fields(m, source_digest):
    fields(
        m,
        {
            *STATIC,
            "sources",
            "scope",
            "suite",
            "python",
            "gpu_driver",
            "order_seed",
            "order",
            "board_fields",
            "idle_fields",
            "idle",
            "admitted_utc",
        },
    )
    require(
        all(fingerprint(m[k]) == h for k, h in STATIC.items())
        and fingerprint(m["sources"]) == source_digest
        and m["python"] == "3.12.13"
        and m["gpu_driver"] == "NVIDIA GeForce RTX 5090, 621.47"
        and m["idle_fields"]
        == ["seconds_relative_to_admission", "gpu_util_pct", "free_mib"]
        and m["board_fields"]
        == ["ms", "gpu_util_pct", "used_mib", "free_mib", "temp_c", "power_w"]
        and type(m["admitted_utc"]) is str
        and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?\+00:00", m["admitted_utc"]
        )
        and datetime.fromisoformat(m["admitted_utc"]).tzinfo == UTC,
        "unreviewed model, source inventory or environment",
    )


def public_fields(run, historical, failure=False):
    fields(
        run, {"id", "startup", "manifest", "rows"} | ({"failure"} if failure else set())
    )
    fields(
        run["startup"],
        {
            "protocol",
            "docs",
            "mode",
            "trace_requested",
            "collector",
            "nsys_version",
            "options",
            "load_ms",
            "rgb",
            "prompt",
            "input_ids",
            "graph",
            "dtype",
            "attention",
        },
    )
    manifest_fields(
        run["manifest"], HISTORICAL_SOURCES if historical else REVIEWED_SOURCES
    )
    require(
        type(run["id"]) is str
        and re.fullmatch(r"window[0-9]{2,6}", run["id"])
        and type(run["rows"]) is list
        and run["startup"]["nsys_version"] in (None, VERSION),
        "unexpected public identifier or profiler version",
    )


def strict_json(raw):
    """Reject conflicting keys instead of exposing an arbitrary last value."""

    def object_from(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate input field")
        return obj

    def invalid(_):
        raise ValueError("nonfinite JSON")

    return json.loads(raw, object_pairs_hook=object_from, parse_constant=invalid)
