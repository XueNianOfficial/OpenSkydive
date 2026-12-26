"""Earliest parseable prefix in archived text. No simulated dispatch or screen."""

import argparse

from ..atlas.semantic import parse
from ..paired.archive import ARCHIVE
from ..paired.audit import latency
from ..paired.evidence import load, require, write
from .archive import verify_portable


def available(row):
    for at, text in row["prefixes"]:
        if "|" in text:
            try:
                if parse(text.rsplit("|", 1)[0]):
                    return at
            except ValueError:
                return None
    if row["cancel_at"] is None and row["parsed"] and row["tokens"] < row["limit"]:
        return row["wall_ms"]
    return None


def compute(name):
    meta, rows, summary = verify_portable(name)
    result = {}
    graph = {r["case"]: r for r in rows if r["mode"] == "graph"}
    for arm in summary:
        group = [r for r in rows if r["mode"] == arm]
        same = [
            (r, graph[r["case"]]) for r in group if r["ids"] == graph[r["case"]]["ids"]
        ]
        result[arm] = {
            "first_parseable_ms": latency(available(r) for r in group),
            "same_ids_as_graph": len(same),
            "first_token_minus_graph_ms": latency(
                r["prefixes"][0][0] - ref["prefixes"][0][0]
                for r, ref in same
                if r["prefixes"] and ref["prefixes"]
            )["p50_p95"],
            "wall_minus_graph_ms": latency(
                r["wall_ms"] - ref["wall_ms"] for r, ref in same
            )["p50_p95"],
        }
    shapes = meta["startup"]["construction"].get("shapes", [])
    return {
        "arms": result,
        "shape_count": len(shapes),
        "extra_capture_setup_ms": round(sum(s["setup_ms"] for s in shapes), 3),
        "board_min_free_mib": min(p[3] for r in rows for p in r["board"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    for name in parser.parse_args().ids:
        data = compute(name)
        path = ARCHIVE / f"{name}-availability.json"
        if path.exists():
            require(load(path) == data, "changed prefix availability")
        else:
            write(path, data)
        print(name, data["arms"].get("header", data["arms"]["graph"]))
