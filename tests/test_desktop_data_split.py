"""Small deterministic grouping, masking and timestamp examples."""

from collections import Counter
import hashlib
import json

import numpy as np
import pytest

from openskydive.desktop_data.audit import isolated
from openskydive.desktop_data.build import annotate, read_numpy, save
from openskydive.desktop_data.common import SHAPE
from openskydive.desktop_data.components import diagnose
from openskydive.desktop_data.grouping import Groups, VisualIndex, assign, descriptor
from openskydive.desktop_data.video import pts_seconds, threshold


def test_pts_respect_nonzero_source_start():
    values = [3, 15, 31, 55, 103]
    out = ["config in time_base: 1/100"] + [
        f"[Parsed_showinfo_2 @ 123] n: {i} pts: {t} pts_time: rounded" for i, t in enumerate(values)
    ]
    assert pts_seconds("\n".join(out).encode(), len(values)) == [v / 100 for v in values]
    assert [threshold(i) for i in [0, 1, 2, 3, 4, 12, 13, 14]] == [0, .1, .25, .5, 1, 9, 10, 10.1]
    with pytest.raises(ValueError, match="timestamps disagree"):
        pts_seconds("\n".join(out).encode(), 4)
    out[2] = "[Parsed_showinfo_2 @ 123] n: 1 pts: 3 pts_time: ignored"
    with pytest.raises(ValueError, match="non-monotonic"):
        pts_seconds("\n".join(out).encode(), len(values))
    out[2] = "[Parsed_showinfo_2 @ 123] n: 1 pts: 12 pts_time: ignored"
    with pytest.raises(ValueError, match="precedes"):
        pts_seconds("\n".join(out).encode(), len(values))


def test_near_image_bridges_and_exact_duplicates():
    groups = Groups()
    index = VisualIndex(groups)
    image = np.zeros(SHAPE, dtype=np.uint8)
    second = image.copy()
    second[:8, :8, :] = 3
    index.add("a", image)
    index.add("b", image)
    index.add("c", second)
    index.add("d", image + 60)
    assert groups.find("a") == groups.find("b") == groups.find("c")
    assert groups.find("d") != groups.find("a")
    assert index.counts["exact_component_merges"] == index.counts["near_component_merges"] == 1


def test_splits_deterministic_under_reordering():
    groups = Groups()
    groups.join("t1", "t2")
    weights = {f"t{i}": Counter({"agentnet/Windows": 1}) for i in range(100)}
    splits = assign(groups, weights)
    assert splits == assign(groups, dict(reversed(list(weights.items()))))
    assert Counter(splits[groups.find(k)] for k in weights) == {"train": 80, "dev": 10, "test": 10}
    with pytest.raises(ValueError, match="crosses partitions"):
        isolated({"a": "dev"}, "a", "train")


def test_component_evidence_separates_exact_flat_and_near_edges():
    original = np.zeros(SHAPE, dtype=np.uint8)
    modified = original.copy()
    modified[:8, :8] = 2
    evidence = diagnose(
        [("a", "same", descriptor("a", original)), ("b", "same", descriptor("b", original)),
         ("c", "near", descriptor("c", modified))],
        {"a": ("video", "a"), "b": ("video", "b"), "c": ("agentnet", "c")},
    )
    assert evidence["source_edges"]["flat_exact"]["source_edges"] == 1
    assert evidence["source_edges"]["exact_or_near"]["cross_dataset_edges"] == 2
    assert evidence["source_edges"]["exact_or_near"]["component_sizes"] == [3]
    assert len(evidence["one_witness_per_pair"]) == 3


def test_rows_and_split_files_share_global_indices(tmp_path):
    frames = np.stack([np.full(SHAPE, i, dtype=np.uint8) for i in range(5)])
    sequence = [("a", 1), ("a", 2), ("a", 4), ("b", 5), ("c", 6)]
    rows = [{"_source": source, "_matrix": "synthetic", "_slot": i, "_task": "private",
             "_sha": hashlib.sha256(memoryview(frames[i])).hexdigest(), "step": step}
            for i, (source, step) in enumerate(sequence)]
    annotate(rows, Groups(), {"a": "train", "b": "dev", "c": "test"})
    assert [r["previous_index"] for r in rows] == [-1, 0, -1, -1, -1]
    save(tmp_path, rows, {"synthetic": frames})
    assert np.array_equal(read_numpy(tmp_path / "frames.npy"), frames)
    combined = (tmp_path / "rows.jsonl").read_text(encoding="utf-8")
    assert "private" not in combined and "_slot" not in combined
    dev = json.loads((tmp_path / "dev.jsonl").read_text(encoding="utf-8"))
    assert dev["index"] == 3 and dev["previous_index"] == -1
    assert dev["split"] == "dev"
