"""Export portable raw evidence once or reproduce both historical cohort reports."""

import argparse
import gzip
import json

from ..fastdecode.archive import tokenizer
from ..paired.evidence import digest, load, require, run_path, write
from . import RESEARCH, plan
from .audit import FORMAT, exact, verify
from .run import warmups
from .score import report

ARCHIVE = RESEARCH / "navigation"


def gather(folder):
    order = plan()
    require(
        {p.stem for p in folder.glob("*.json")}
        == {"manifest", "startup", "finish", *(i["run"] for i in order + warmups())},
        "mixed or partial language run",
    )

    def read(item):
        return load(folder / (item["run"] + ".json"))

    meta = {
        "format": FORMAT,
        "manifest": load(folder / "manifest.json"),
        "startup": load(folder / "startup.json"),
        "warmups": [read(i) for i in warmups()],
        "finish": load(folder / "finish.json"),
    }
    return meta, [read(i) for i in order]


def export(name, tok=None):
    meta, rows = gather(run_path(name))
    verify(meta, rows, tok)
    result = report(rows)
    ARCHIVE.mkdir(exist_ok=True)
    path = ARCHIVE / f"{name}.jsonl.gz"
    summary = ARCHIVE / f"{name}.json"
    if summary.exists() or path.exists():
        raise FileExistsError("already exported; use --verify")
    with (
        path.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as out,
    ):
        for row in (meta, *rows):
            out.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode("utf8")
                + b"\n"
            )
    write(summary, {"archive_sha256": digest(path), "cohorts": result})


def archived(name, tok=None):
    run_path(name)
    path = ARCHIVE / f"{name}.jsonl.gz"
    summary = load(ARCHIVE / f"{name}.json")
    require(digest(path) == summary["archive_sha256"], "navigation archive mismatch")
    with gzip.open(path, "rt", encoding="utf8") as f:
        meta = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    verify(meta, rows, tok)
    result = report(rows)
    require(exact(result, summary["cohorts"]), "changed language scores")
    return meta, rows, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--tokens", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tok = tokenizer() if args.tokens else None
    if not args.verify:
        export(args.id, tok)
    meta, rows, result = archived(args.id, tok)
    print(args.id, meta["finish"], "checked")
    for c, arms in result.items():
        for a, s in arms.items():
            print(
                c,
                a,
                s["decodes"],
                s["groups"]["explicit"]["outcomes"],
                s["groups"]["nonexplicit"]["outcomes"],
            )
