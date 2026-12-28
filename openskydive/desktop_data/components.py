"""Write index-aligned dHash fingerprints and diagnose the largest connected component."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2

from .agentnet import records
from .build import read_numpy
from .common import file_digest, write_json
from .grouping import Groups, Visual, descriptor, similar


def diagnose(observations: list[tuple[str, str, Visual]], sources: dict) -> dict:
    """Enumerate distinct source pairs. Exact-color repeats take precedence over near matches."""
    grouped = defaultdict(dict)
    near, exact, flat = set(), set(), set()
    examples, bands, visuals = {}, defaultdict(list), []
    for source, sha, visual in observations:
        grouped[sha].setdefault(source, visual)
    for sha, by_source in grouped.items():
        for pair in combinations(sorted(by_source), 2):
            exact.add(pair)
            sample = by_source[pair[0]]
            if int(sample.tiny.max()) - int(sample.tiny.min()) <= 3:
                flat.add(pair)
            examples.setdefault(pair, {"kind": "exact", "sha256": sha})
    for sha, by_source in grouped.items():
        for source, visual in by_source.items():
            slot = len(visuals)
            candidates = set()
            for i in range(4):
                key = (i, (visual.bits >> (32 * i)) & 0xffffffff)
                candidates.update(bands[key])
                bands[key].append(slot)
            for j in candidates:
                other, other_sha, previous = visuals[j]
                if other == source:
                    continue
                pair = tuple(sorted((source, other)))
                if pair in exact or pair in near or not similar(visual, previous):
                    continue
                near.add(pair)
                examples[pair] = {"kind": "near", "sha256": sha, "other_sha256": other_sha}
            visuals.append((source, sha, visual))
    classes = {}
    for name, edges in (("flat_exact", flat), ("exact", exact), ("exact_or_near", exact | near)):
        groups = Groups()
        for a, b in edges:
            groups.join(a, b)
        classes[name] = {
            "source_edges": len(edges),
            "component_sizes": sorted(Counter(groups.find(k) for k in sources).values(), reverse=True),
            "cross_dataset_edges": sum(sources[a][0] != sources[b][0] for a, b in edges),
        }
    top_sha = max(grouped, key=lambda sha: len(grouped[sha]))
    top = grouped[top_sha]
    visual = next(iter(top.values()))
    return {
        "largest_shared_image_source_count": len(top),
        "largest_shared_image_gray_range": [int(visual.tiny.min()), int(visual.tiny.max())],
        "source_edges": classes,
        "one_witness_per_pair": [{"a": a, "b": b, **info} for (a, b), info in sorted(examples.items())],
    }


def run(root: Path) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    output = root / "data-reports"
    counts, info, observations = Counter(), {}, []
    for name in ("agentnet", "video"):
        for row in records(root / "processed" / name / "rows.jsonl"):
            counts[row["group"]] += 1
    largest = counts.most_common(1)[0][0]
    report = {"group": largest, "size": counts[largest], "dhash128_sha256": {}}
    frames_by_app = Counter()
    for name in ("agentnet", "video"):
        base = root / "processed" / name
        target = output / f"{name}-dhash128.txt"
        frames = read_numpy(base / "frames.npy")
        with target.open("w", encoding="ascii", newline="\n") as hashes, \
                (base / "frame-hashes.txt").open("r", encoding="ascii") as verified:
            for frame, row, sha in zip(frames, records(base / "rows.jsonl"), verified, strict=True):
                source = row.get("trajectory") or row["video"]
                visual = descriptor(source, frame)
                hashes.write(f"{visual.bits:032x}\n")
                if row["group"] == largest:
                    app = row.get("app") or row["os"]
                    info[source] = (name, app)
                    frames_by_app[app] += 1
                    observations.append((source, sha.strip(), visual))
                    report["split"] = row["split"]
        report["dhash128_sha256"][name] = file_digest(target)
    report["sources_by_app"] = Counter(app for _, app in info.values())
    report["frames_by_app"] = frames_by_app
    report.update(diagnose(observations, info))
    write_json(output / "components.json", report)
    print({k: v for k, v in report.items() if k != "one_witness_per_pair"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
