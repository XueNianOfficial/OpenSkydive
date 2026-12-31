"""Allocation invariants using opaque synthetic strings only."""
from collections import Counter

import numpy as np
import pytest

from openskydive.tempo.audit import COUNTS, KINDS, _allocate, save
from openskydive.tempo.live import read_items


def test_unlabeled_schedule_and_stratification(tmp_path):
    src = tmp_path / "mock.tsv"
    src.write_text("\n".join(f"{label}\t{KINDS[i % 4] if label == 'unsure' else 'clear'}\tdev{label}{i}"
                            for label, n in COUNTS.items() for i in range(n)), encoding="utf8")
    public, labels = _allocate(src, np.random.default_rng(7))
    anonymous = tmp_path / "items.json"
    save(anonymous, public)
    assert read_items(anonymous) == public
    assert len(set(r["id"] for r in labels)) == 144
    for label in COUNTS:
        receipts = Counter(v["receipt"] for v, a in zip(public, labels, strict=True) if a["truth"] == label)
        assert set(receipts.values()) == {COUNTS[label]//4}
    with pytest.raises(FileExistsError):
        save(anonymous, [])
    public[0]["truth"] = "invalid"
    save(tmp_path / "leaky.json", public)
    with pytest.raises(ValueError):
        read_items(tmp_path / "leaky.json")
