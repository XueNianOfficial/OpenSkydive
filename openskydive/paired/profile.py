"""Supplement the causal audit with source age, actual intervention and warmup costs."""

import argparse

import numpy as np

from ..relay.evaluate import percentiles
from .archive import ARCHIVE, archived
from .audit import latency, require
from .evidence import load, run_path, write


def group(rows):
    first, all_actions, latest, stale_pixels, identical = [], [], [], 0, 0
    for row in rows:
        obs = {o["seq"]: o for o in row["readings"]}
        screenshots = {f["seq"]: f for f in row["captures"]}
        for view in obs.values():
            if view["reason"] == "cache":
                source = screenshots[view["source"]]
                if source["rgb"] == screenshots[view["seq"]]["rgb"]:
                    identical += 1
                else:
                    stale_pixels += 1
        for index, act in enumerate(row["actions"]):
            source = obs[act["seq"]]
            issue = row["boundaries"][2 * index]["at"]
            age = issue - source["source_start"]
            all_actions.append(age)
            latest.append(issue - screenshots[act["seq"]]["start"])
            if index == 0:
                first.append(age)
    early = [r for r in rows if r["task"]["early"] and len(r["requests"]) > 1]
    actual = [r["requests"][1]["submitted_at"] for r in early]
    board = [p for r in rows for p in r["timings"]["board"] if p[0] >= 0]
    return {
        "trials": len(rows),
        "first_action": latency(r["first_action_ms"] for r in rows),
        "first_action_source_age": latency(first),
        "all_actions_source_age": latency(all_actions),
        "all_actions_frame_age": latency(latest),
        "first_source_over_100_ms": sum(t > 100 for t in first),
        "identical_rgb_cache_hits": identical,
        "different_rgb_cache_hits": stale_pixels,
        "early_revision_actual_ms": actual,
        "early_revision_p50_p95": percentiles(actual),
        "peak_alloc_mib": max(r["timings"]["peak_alloc_mib"] for r in rows),
        "whole_board_samples_in_task": len(board),
        "whole_board_util_p50_p95": percentiles([p[1] for p in board]),
        "whole_board_free_min_mib": min((p[3] for p in board), default=None),
        "whole_board_temperature_max_c": max((p[4] for p in board), default=None),
    }


def profile(name):
    metadata, rows, result = archived(name)
    return {
        "source": name,
        "suite": metadata["manifest"]["suite"],
        "warmup": metadata["startup"],
        "arms": {
            arm: group([r for r in rows if r["mode"] == arm]) for arm in result["arms"]
        },
        "rounds": {
            str(repeat): {
                arm: np.round(
                    np.median(
                        [
                            r["e2e_ms"]
                            for r in rows
                            if r["round"] == repeat and r["mode"] == arm
                        ]
                    ),
                    3,
                ).item()
                for arm in result["arms"]
            }
            for repeat in sorted({r["round"] for r in rows})
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    for name in p.parse_args().ids:
        run_path(name)
        report = profile(name)
        path = ARCHIVE / f"{name}-profile.json"
        if path.exists():
            require(load(path) == report, "profile changed")
        else:
            write(path, report)
        for arm, v in report["arms"].items():
            print(
                name,
                arm,
                "source",
                v["first_action_source_age"]["p50_p95"],
                "early",
                v["early_revision_p50_p95"],
                "different",
                v["different_rgb_cache_hits"],
            )
