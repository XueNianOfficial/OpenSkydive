"""Audit save receipts directly from four-round paired v1 gzip JSONL archives."""

import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path

import torch

from . import OUT
from .receipt_probe import audit_rows

CASES = {"fixed": range(28), "heldout": range(100, 112)}
MODES = ("serial", "parallel", "paced", "priority")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _decode(line):
    value = json.loads(line, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


def _order(header):
    if header.get("format") != "openskydive.paired.v1":
        raise ValueError("unsupported archive format")
    manifest = header["manifest"]
    suite = manifest["suite"]
    if suite not in CASES:
        raise ValueError("expected fixed or heldout suite")
    remaining = {(r, c, m) for r in range(1, 5) for c in CASES[suite] for m in MODES}
    for item in manifest["order"]:
        r, c, m = item["round"], item["case"], item["mode"]
        if (
            type(r) is not int
            or type(c) is not int
            or (r, c, m) not in remaining
            or item["run"] != f"r{r:02d}-c{c:03d}-{m}"
        ):
            raise ValueError("invalid or duplicate manifest entry")
        remaining.remove((r, c, m))
    if remaining:
        raise ValueError("incomplete manifest")
    return suite, manifest["order"]


def _check_record(row):
    # Every measured trial in these two suites has actions. Only saves require
    # a content receipt, and a refused save can legitimately have none.
    for field in (
        "requests",
        "actions",
        "received",
        "boundaries",
        "reads",
        "readings",
        "captures",
        "receipts",
    ):
        if not isinstance(row[field], list) or (field != "receipts" and not row[field]):
            raise ValueError(f"missing journal evidence: {field}")
    if len(row["boundaries"]) != 2 * len(row["actions"]):
        raise ValueError("incomplete action boundaries")
    for act, actual in zip(row["actions"], row["received"], strict=True):
        if (act["kind"] == "save") != (actual["event"] == "save"):
            raise ValueError("save action and receipt are misaligned")
        if act["kind"] != "save":
            continue
        if not act["checks"] or "draft_seq" not in act or "draft_at" not in act:
            raise ValueError("missing save evidence")
        final = act["checks"][-1]
        if final["verdict"] == "accept" and (
            "mismatch" not in final or not row["receipts"]
        ):
            raise ValueError("accepted save lacks a content comparison")
        if actual["outcome"] not in {"applied", "refused", "ignored"}:
            raise ValueError("unknown save outcome")


def _records(lines, order):
    # The header contains the warm-up runs. Only the following lines count.
    for pos, (line, item) in enumerate(zip(lines, order, strict=True), start=2):
        row = _decode(line)
        try:
            for key in ("run", "round", "case", "mode", "seed", "flipped", "task"):
                if type(row[key]) is not type(item[key]) or row[key] != item[key]:
                    raise ValueError(f"manifest mismatch on line {pos}: {key}")
            _check_record(row)
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"incomplete evidence on line {pos}") from exc
        yield row


async def audit_archive(path):
    with path.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        with gzip.open(raw, "rt", encoding="utf8") as lines:
            try:
                suite, order = _order(_decode(lines.readline()))
                summary = await audit_rows(_records(lines, order))
            except (TypeError, KeyError, IndexError) as exc:
                raise ValueError("incomplete paired evidence") from exc
    if summary["decisions"].get("malformed"):
        raise ValueError("missing or malformed receipt evidence")
    return {"suite": suite, "archive_sha256": digest, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = asyncio.run(audit_archive(args.archive))
    target = OUT / f"paired-{data['suite']}-receipts.json"
    target.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(target.name)


if __name__ == "__main__":
    main()
