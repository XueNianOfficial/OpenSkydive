"""Portable language-only traces and independent greedy-token playback."""

import argparse
import gzip
import json
import os
from pathlib import Path

from ..paired import ROOT
from ..paired.archive import ARCHIVE, archived
from ..paired.evidence import digest, load, require, run_path, write
from .live import split_steps, verify_seed
from .probe import read, verify

FORMAT = "openskydive.greedy.v1"


def export(name):
    folder = run_path(name)
    manifest, startup, rows, checks = read(folder)
    result = verify(manifest, startup, rows, checks)
    require(result == load(folder / "summary.json"), "summary changed")
    data = {
        "format": FORMAT,
        "manifest": manifest,
        "startup": startup,
        "interrupts": checks,
    }
    dest = ARCHIVE / f"{name}.jsonl.gz"
    summary = ARCHIVE / f"{name}.json"
    if dest.exists() or summary.exists():
        raise FileExistsError("experiment already exported")
    with (
        dest.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream,
    ):
        for obj in (data, *rows):
            stream.write(
                json.dumps(
                    obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode("utf8")
                + b"\n"
            )
    write(summary, {"archive_sha256": digest(dest), "arms": result})


def verify_portable(name, tok=None):
    run_path(name)
    dest = ARCHIVE / f"{name}.jsonl.gz"
    summary = load(ARCHIVE / f"{name}.json")
    require(digest(dest) == summary["archive_sha256"], "greedy archive digest")
    with gzip.open(dest, "rt", encoding="utf8") as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    require(meta["format"] == FORMAT, "greedy archive format")
    result = verify(meta["manifest"], meta["startup"], rows, meta["interrupts"], tok)
    require(summary["arms"] == result, "changed token summary")
    return meta, rows, result


def verify_browser(name, tok):
    meta, rows, _ = archived(name)
    require(meta["manifest"]["suite"].startswith("speed-"), "not a live graph run")
    verify_seed(meta, rows, tok)
    count = 0
    for row in (*meta["warmup_trials"], *rows):
        for trace, ids, _ in split_steps(row):
            require(
                tok.decode(ids[: trace["tokens"]], skip_special_tokens=True)
                == trace["raw"],
                "raw ID mismatch",
            )
            for i, (_, prefix) in enumerate(trace["prefixes"], 1):
                require(
                    tok.decode(ids[:i], skip_special_tokens=True) == prefix,
                    "prefix ID mismatch",
                )
            count += 1
    return count


def tokenizer():
    from transformers import AutoTokenizer

    path = Path(
        os.environ.get("OPENSKYDIVE_MODEL_DIR", "").strip()
        or ROOT / "models" / "Qwen3.5-4B"
    )
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--tokens",
        action="store_true",
        help="also replay each ID using the pinned local tokenizer",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="check an already exported browser suite with the tokenizer",
    )
    args = parser.parse_args()
    tok = tokenizer() if args.tokens or args.browser else None
    for name in args.ids:
        if args.browser:
            print(
                name,
                verify_browser(name, tok),
                "browser decodes checked, including warmup",
            )
            continue
        if not args.verify:
            export(name)
        _, rows, _ = verify_portable(name, tok)
        print(name, len(rows), "language-only trials checked")
