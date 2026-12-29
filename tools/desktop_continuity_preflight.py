"""Rebuild the Ubuntu cohort preflight from local annotations and pre-split hash prefixes.

This audit never acts on a corpus command. Outcome/quality flags are counted only
to describe the source schema. Selection and all model inputs are separate.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import mmap
import re
import statistics
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from openskydive.desktop_continuity import require
from openskydive.desktop_continuity.provenance import (
    PREFLIGHT_SHA, PREFIX_SHA, REVISION, UBUNTU_SHA, VOLUMES,
)
from openskydive.desktop_data.actions import UNKNOWN, instruction_text, parse_action, task_key
from openskydive.desktop_data.archive import IMAGE
from openskydive.desktop_data.common import digest, file_digest

META_SHA = "9bb101e8373cd8cd1316f29d53c938b378f96aae1f09776a32bcc27454a0184d"
WORKING_SET_SHA = "91578fb94231b511beca54c3ac3a0f0f6b93c28fc0fafc33d77fb20f4b197d49"
UBUNTU_BYTES = 282313437
K = (8, 16, 32)
PREFIX = re.compile(
    rb'\{"id":"([a-f0-9]{64})","trajectory":"([a-f0-9]{64})","_task":"([a-f0-9]{64})",'
    rb'"_original_task":"([a-f0-9]{64})","step":([0-9]+),'
)
OS = re.compile(rb'"system"\s*:\s*"(Ubuntu|Windows|Darwin)"')
TID = re.compile(rb'^\{"task_id"\s*:\s*("[^"]+")')
LENGTH = re.compile(rb'"step_num"\s*:\s*(\d+)')
MAX_LINE = 8 << 20
GIB = 1024**3
FRAME_BYTES = 224 * 384 * 3


def staged_hashes(path: Path):
    # Bound decoding to the canonical header. The remaining payload is skipped.
    trajectories = defaultdict(list)
    task_keys, original_keys = set(), set()
    check = hashlib.sha256()
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        while start < len(data):
            hit = PREFIX.match(data, start, start + 350)
            require(hit is not None, "unexpected pre-split hash header")
            check.update(hit[0])
            trajectories[hit[2].decode("ascii")].append(int(hit[5]))
            task_keys.add(hit[3].decode("ascii"))
            original_keys.add(hit[4].decode("ascii"))
            next_line = data.find(b"\n", hit.end())
            require(next_line >= 0, "incomplete pre-split line")
            start = next_line + 1
    return trajectories, task_keys, original_keys, check.hexdigest()


def metadata(path: Path):
    ubuntu, other = {}, {}
    with path.open("rb") as fh:
        for line in fh:
            system = OS.search(line)
            require(system is not None, "unrecognized system")
            if system[1] == b"Ubuntu":
                # Only Ubuntu metadata are materialized.
                row = json.loads(line)
                require(row["system"] == "Ubuntu", "system mismatch")
                ubuntu[digest(row["task_id"])] = (row["step_num"], digest(row["instruction"]))
            else:
                # Hash identifier and read the integer length. Never parse a non-Ubuntu row.
                ident = TID.match(line)
                steps = LENGTH.search(line)
                require(ident is not None and steps is not None, "unrecognized metadata header")
                other[digest(json.loads(ident[1]))] = int(steps[1])
    require(len(ubuntu) == 5000 and len(other) == 17532, "metadata count mismatch")
    return ubuntu, other


def items(path: Path):
    with path.open("rb") as fh:
        while row := fh.readline(MAX_LINE + 1):
            require(len(row) <= MAX_LINE, "oversized annotation")
            yield json.loads(row)


def runs(indices):
    previous, n = None, 0
    result = []
    for index in indices:
        if previous is None or previous + 1 != index:
            if n:
                result.append(n)
            n = 0
        previous = index
        n += 1
    if n:
        result.append(n)
    return result


def coverage(chains):
    """Count overlapping K-step chains and K prior steps plus a distinct target separately."""
    lengths = [n for series in chains for n in series]
    output = {"tasks": sum(bool(series) for series in chains),
              "runs": len(lengths), "steps": sum(lengths),
              "adjacent_pairs": sum(n - 1 for n in lengths),
              "maximum": max(lengths, default=0)}
    for k in K:
        output[str(k)] = {
            "tasks_with_k_steps": sum(any(n >= k for n in series) for series in chains),
            "overlapping_windows_k_steps": sum(max(0, n - k + 1) for n in lengths),
            "nonoverlapping_windows_k_steps": sum(n // k for n in lengths),
            "tasks_with_k_past_steps_and_target": sum(any(n > k for n in series) for series in chains),
            "targets_with_k_past_steps": sum(max(0, n - k) for n in lengths),
        }
    return output


def length_summary(values):
    xs = sorted(values)
    return {
        "n": len(xs), "total": sum(xs), "min": xs[0],
        "mean": statistics.mean(xs), "median": statistics.median(xs), "max": xs[-1],
        "p90_nearest_rank": xs[(len(xs) * 90 + 99) // 100 - 1],
        "p95_nearest_rank": xs[(len(xs) * 95 + 99) // 100 - 1],
    }


def failure_reason(code):
    if not isinstance(code, str) or not code or len(code) > 8192:
        return "empty_or_length_limit"
    try:
        nodes = ast.parse(code.strip()).body
    except (SyntaxError, RecursionError, TypeError, ValueError):
        return "syntax_outside_grammar"
    if not nodes or len(nodes) > 32:
        return "statement_count"
    if not all(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) for node in nodes):
        return "not_plain_calls"
    for node in nodes:
        for kw in node.value.keywords:
            if kw.arg in {"x", "y"} and isinstance(kw.value, ast.Constant):
                if type(kw.value.value) in (int, float) and not 0 <= kw.value.value <= 1:
                    return "coordinate_outside_unit_interval"
    return "unaccepted_call_pattern"


def volume_cost(system, declared, current_rows):
    """Reconstruct the *historical* outstanding bytes, independent of today's local tree.

    The V1 ZIP64 directory ends on disk 23. The study already had volumes
    1, 2, 9, 17 and the final ZIP. The Ubuntu archive was entirely absent.
    """
    if system == "win_mac":
        missing = [5 * GIB for part in range(1, 24) if part not in {1, 2, 9, 17}]
    elif system == "ubuntu":
        missing = [size for _, size, _ in VOLUMES]
    else:
        raise ValueError("unknown archive")
    n = sum(missing)
    return {
        "missing_5GiB": sum(b == 5 * GIB for b in missing),
        "missing_tail_bytes": sum(b for b in missing if b != 5 * GIB),
        "required_bytes": n, "required_GiB": n / GIB,
        "at_declared_size_one_new_matrix_GiB": declared * FRAME_BYTES / GIB,
        "at_declared_size_extra_rows_only_GiB": (declared - current_rows) * FRAME_BYTES / GIB,
        "at_declared_size_new_download_plus_stage_and_final_GiB": (n + 2 * declared * FRAME_BYTES) / GIB,
    }


def checked_file(root: Path, relative: str, sha: str | None = None) -> Path:
    path = root / relative
    require(path.resolve(strict=True) == path and path.is_file(), "non-regular or redirected input")
    if sha is not None:
        require(file_digest(path) == sha, "input digest mismatch: " + relative)
    return path


def aggregate(root: Path):
    ubuntu_path = checked_file(root, "sources/agentnet-continuity/agentnet_ubuntu_5k.jsonl", UBUNTU_SHA)
    require(ubuntu_path.stat().st_size == UBUNTU_BYTES, "Ubuntu source length mismatch")
    meta_path = checked_file(root, "sources/agentnet/meta_data_merged.jsonl", META_SHA)
    report_path = checked_file(root, "data-reports/working-set.json", WORKING_SET_SHA)
    rows = checked_file(root, "processed/agentnet/chunks/rows.jsonl")
    old_steps, old_visible, old_full, header_sha = staged_hashes(rows)
    require(header_sha == PREFIX_SHA, "V1 pre-split prefix mismatch")
    ubuntu, other = metadata(meta_path)
    old_report = json.loads(report_path.read_bytes())["agentnet"]
    old_n = sum(x["rows"] for x in old_report["partitions"].values())
    old_source_n = old_report["alignment"]["counts"]["source_steps"]
    old_eligible = coverage([runs(sorted(indices)) for indices in old_steps.values()])
    require(old_eligible["steps"] == old_report["alignment"]["counts"]["decoded"], "audit count mismatch")
    require(old_steps.keys() <= other.keys(), "unmatched existing source identifier")
    previous = {
        "hash_prefixes_sha256": header_sha, "pre_split_coverage": old_eligible,
        "observed_final_rows": old_n,
        "observed_final_pairs": sum(x["adjacent_pairs"] for x in old_report["partitions"].values()),
        "observed_source_records": old_report["alignment"]["counts"]["source_tasks"],
        "observed_source_steps": old_source_n,
        "observed_pre_split_clean_keys": len(old_visible),
        "observed_pre_split_original_keys": len(old_full),
        "metadata_lengths": length_summary(other.values()),
        "metadata_only_coverage": coverage([[n] for n in other.values()]),
        "metadata_coverage_existing_trajectories": coverage([[other[t]] for t in old_steps]),
        "metadata_coverage_unseen_trajectory_ids": coverage([[n] for t, n in other.items() if t not in old_steps]),
        "declared_minus_source_steps": sum(other.values()) - old_source_n,
    }

    image_frequency = Counter(digest(st["image"]) for row in items(ubuntu_path) for st in row["traj"])
    counts, failures, recovery = Counter(), Counter(), Counter()
    by_schema, by_chain = defaultdict(Counter), defaultdict(list)
    intersections = Counter()
    full_keys, clean_keys, tids = Counter(), Counter(), set()
    filtered_visible, filtered_full = set(), set()
    for row in items(ubuntu_path):
        tid = digest(row["task_id"])
        steps = row["traj"]
        raw = row["instruction"]
        cleaned = instruction_text(raw)
        key = digest(task_key(cleaned) or task_key(raw) or row["task_id"])
        original = digest(task_key(raw) or row["task_id"])
        matches = {
            "same_trajectory": tid in old_steps,
            "same_original": original in old_full,
            "same_clean_key": key in old_visible,
            "same_original_or_clean_crosswise": key in old_full or original in old_visible,
        }
        overlap = any(matches.values())
        for name, matches_old in {**matches, "any": overlap}.items():
            intersections[name + "_tasks"] += matches_old
            intersections[name + "_steps"] += len(steps) if matches_old else 0
        if not overlap:
            filtered_visible.add(key)
            filtered_full.add(original)
        full_keys[original] += 1
        clean_keys[key] += 1
        require(tid not in tids, "duplicate Ubuntu trajectory")
        tids.add(tid)
        declared, instruction_digest = ubuntu[tid]
        counts["metadata_instruction_match"] += instruction_digest == digest(raw)
        counts["metadata_step_count_match"] += declared == len(steps)
        counts["masked_instructions"] += not cleaned
        counts["task_outcome_present"] += "task_completed" in row
        counts["task_outcome_true"] += row.get("task_completed") is True
        counts["tasks"] += 1
        counts["steps"] += len(steps)
        schema = "with_task_outcome" if "task_completed" in row else "without_task_outcome"
        per = by_schema[schema]
        per["tasks"] += 1
        per["steps"] += len(steps)
        ix = [s["index"] for s in steps]
        require(ix and all(isinstance(n, int) for n in ix), "invalid step indices")
        distance = [j-i for i, j in zip(ix, ix[1:])]
        is_contiguous = all(d == 1 for d in distance)
        strict = ix == list(range(len(ix)))
        counts["strict_indices"] += strict
        counts["contiguous_including_offset"] += is_contiguous
        counts["nonzero_start"] += ix[0] != 0
        counts["one_based_contiguous"] += ix[0] == 1 and is_contiguous
        counts["gap_tasks"] += any(d > 1 for d in distance)
        counts["index_gaps"] += sum(max(0, d-1) for d in distance)
        counts["non_increasing_tasks"] += any(d <= 0 for d in distance)
        labels = [parse_action(s["value"].get("code")) for s in steps]
        accepted = [label != UNKNOWN for label in labels]
        counts["all_actions_parseable_tasks"] += all(accepted)
        counts["strict_and_parseable_tasks"] += strict and all(accepted)
        per["all_actions_parseable_tasks"] += all(accepted)
        ends = labels[-1].action == "stop"
        counts["last_is_terminal"] += ends
        premature = any(label.action == "stop" for label in labels[:-1])
        counts["earlier_terminal"] += premature
        per["last_is_terminal"] += ends
        safe = []
        false_events = 0
        corrected = 0
        for j, (s, label, valid) in enumerate(zip(steps, labels, accepted, strict=True)):
            value = s["value"]
            path_ok = IMAGE.fullmatch(s["image"].encode("utf-8")) is not None
            unique = image_frequency[digest(s["image"])] == 1
            counts["expected_image_name_format"] += path_ok
            counts["repeated_image_occurrences"] += not unique
            counts["known_actions"] += valid
            counts["known_coordinates"] += label.xy is not None
            per["known_actions"] += valid
            per["known_coordinates"] += label.xy is not None
            safe.append(valid and path_ok and unique)
            if not valid:
                failures[failure_reason(value.get("code"))] += 1
            for flag in ("last_step_correct", "last_step_redundant"):
                per[flag + "_present"] += type(value.get(flag)) is bool
            counts["uuid4_step_ids"] += bool(re.fullmatch(
                r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
                s.get("step_id", "")
            ))
            counts["steps_with_step_id"] += "step_id" in s
            counts["steps_with_timestamp"] += any(
                k in s or k in value for k in
                ("time", "timestamp", "duration", "pts", "pts_s", "time_ms", "timestamp_ms", "duration_ms")
            )
            recovery["mark_list_nonempty"] += bool(s.get("marks"))
            flag = value.get("last_step_correct")
            red = value.get("last_step_redundant")
            recovery["correct_present"] += type(flag) is bool
            recovery["redundant_present"] += type(red) is bool
            recovery["redundant_true"] += red is True
            recovery["correct_false"] += flag is False
            recovery["first_step_correct_false"] += j == 0 and flag is False
            recovery["first_step_redundant_true"] += j == 0 and red is True
            recovery["redundant_true_correct_false"] += red is True and flag is False
            if j and ix[j] == ix[j-1] + 1 and flag is False:
                false_events += 1
                recovery["false_with_adjacent_predecessor"] += 1
                if j+1 < len(ix) and ix[j+1] == ix[j] + 1:
                    following = steps[j+1]["value"].get("last_step_correct")
                    recovery["false_then_labeled"] += type(following) is bool
                    if following is True:
                        corrected += 1
                        recovery["false_then_true"] += 1
                        recovery["false_then_true_with_parsed_triple"] += all(accepted[j-1:j+2])
        recovery["tasks_with_false_after_previous"] += false_events > 0
        recovery["tasks_with_false_then_true"] += corrected > 0
        by_chain["declared"].append([declared])
        by_chain["contiguous_indices"].append(runs(ix))
        by_chain["known_contiguous"].append(runs([i for i, ok in zip(ix, accepted) if ok]))
        if strict:
            by_chain["strict_v1_index_and_parse"].append(runs([i for i, ok in zip(ix, accepted) if ok]))
        if not overlap:
            by_chain["disjoint_known_unique"].append(runs([i for i, ok in zip(ix, safe) if ok]))
            if strict:
                by_chain["disjoint_strict_known_unique"].append(runs([i for i, ok in zip(ix, safe) if ok]))
            if strict and all(safe) and ends and not premature:
                by_chain["disjoint_full_paths"].append([len(ix)])
                if cleaned:
                    by_chain["disjoint_full_paths_with_instruction"].append([len(ix)])
    require(set(ubuntu) == tids, "source inventory mismatch")
    counts.update({
        "unique_original_keys": len(full_keys), "unique_clean_keys": len(clean_keys),
        "duplicate_original_keys": sum(n > 1 for n in full_keys.values()),
        "duplicate_clean_keys": sum(n > 1 for n in clean_keys.values()),
        "distinct_image_names": len(image_frequency),
        "repeated_image_names": sum(n > 1 for n in image_frequency.values()),
        "nonoverlap_distinct_clean_keys": len(filtered_visible),
        "nonoverlap_distinct_original_keys": len(filtered_full),
    })
    ubuntu_result = {
        "source_sha256": UBUNTU_SHA, "counts": counts, "length_summary": length_summary(x[0] for x in ubuntu.values()),
        "schemas": by_schema, "unsupported_patterns": failures, "weak_recovery_indicators": recovery,
        "pre_split_v1_intersections": intersections,
        "coverage": {name: coverage(chains) for name, chains in by_chain.items()},
    }
    results = {
        "revision": REVISION, "evidence": "metadata_and_frozen_hash_prefixes_only",
        "ubuntu": ubuntu_result, "win_mac": previous, "storage": {
            "ubuntu": volume_cost("ubuntu", counts["steps"], 0),
            "win_mac": volume_cost("win_mac", sum(other.values()), old_n),
        },
    }
    return results


def encode(results: dict) -> bytes:
    # Reproduce Path.write_text on the original Windows host, including final CRLF.
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return text.replace("\n", "\r\n").encode("utf-8")


def run(root: Path):
    root = root.resolve(strict=True)
    folder = root / "continuity"
    require(folder.resolve() == folder, "redirected output directory")
    path = folder / "continuity-v1.json"
    require(not path.exists() and not path.is_symlink(), "preflight output already present")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        data = encode(aggregate(root))
    require(hashlib.sha256(data).hexdigest() == PREFLIGHT_SHA, "preflight differs from historical digest")
    folder.mkdir(exist_ok=True)
    require(folder.resolve(strict=True) == folder, "redirected output directory")
    with path.open("xb") as stream:
        stream.write(data)
    require(file_digest(path) == PREFLIGHT_SHA, "preflight write verification failed")
    print("continuity-v1.json", PREFLIGHT_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="private V1 study root")
    run(parser.parse_args().root)


if __name__ == "__main__":
    main()
