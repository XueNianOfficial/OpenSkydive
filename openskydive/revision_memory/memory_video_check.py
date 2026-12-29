"""Standard-library consistency audit of anonymous V-Mem summaries. No dataset required."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


def verify(result):
    assert __debug__
    stats = result["evaluation"]
    names = stats["policies"]
    assert names == ["recent", "count", "change", "dedup", "depart", "learned", "full"]
    assert stats["metrics"] == ["questions", "source_kept", "coverage", "hit", "without_coverage",
                                "without_hit", "searched", "without_searched"]
    assert stats["events"] == 456 and stats["frames"] == 48611
    assert stats["opportunities"] == dict(early=912, middle=912, late=912)
    assert len(stats["storage"]) == len(names)
    for name, (occupied, empty, dup) in zip(names, stats["storage"]):
        limit = 192 if name == "full" else 32
        assert occupied+empty == limit*456 and 0 <= dup <= occupied
        if name in ("full", "recent"):
            assert empty == 0
    train = result["training"]
    assert sum(v["scored_rows"] for v in train.values()) == 48611
    for key, size in (("fit_A_score_B", 21), ("fit_B_score_A", 57)):
        values = train[key]
        assert values["recordings"] == 57 and values["components"] == size
        assert values["candidates"] == 64*values["training_buckets"]
        assert 17*values["training_buckets"] <= values["checked_rows"] <= 18*values["training_buckets"]
        assert len(values["coefficient_sha256"]) == 64 and isfinite(values["coefficient_norm"])
    by_age = Counter()
    primary = [[0]*8 for _ in names]
    strata = {}
    for app, age, now, where, view, matrix in stats["strata"]:
        key = app, age, now, where, view
        assert key not in strata and len(names) == len(matrix)
        assert app in ("excel", "vscode", "blender") and age in stats["opportunities"]
        assert now in ("visible", "absent", "uncertain") and where in ("ambiguous", "unique")
        assert view in ("plain", "distorted")
        strata[key] = matrix
        if view == "plain":
            by_age[age] += matrix[0][0]
        for i, row in enumerate(matrix):
            n, source, cover, hit, alt, alt_hit, searched, remain = row
            assert n == matrix[0][0] and n > 0
            assert 0 <= source <= cover <= n and 0 <= hit <= cover
            assert 0 <= alt_hit <= alt <= cover
            assert 8*n <= remain <= searched and searched-remain <= 8*n
            if names[i] == "full":
                assert source == cover == n and searched == 192*n and remain == 184*n
            else:
                assert searched <= 32*n
            if (view, now, where) == ("distorted", "absent", "unique"):
                primary[i] = [a+b for a, b in zip(primary[i], row)]
    for key, rows in strata.items():
        counterpart = strata[(*key[:-1], "distorted" if key[-1] == "plain" else "plain")]
        assert all(row[:3]+row[4:5]+row[6:] == match[:3]+match[4:5]+match[6:]
                   for row, match in zip(rows, counterpart))
    for age, expected in stats["opportunities"].items():
        assert by_age[age]+stats["empty"][age] == expected
    scope = stats["primary"]
    assert primary == scope["all"]["totals"]
    for left, right in (("A", "B"), ("giant", "singletons")):
        for key in ("recordings", "components", "empty_recordings", "empty_components"):
            assert scope["all"][key] == scope[left][key]+scope[right][key]
        for i in range(len(names)):
            assert primary[i] == [a+b for a, b in zip(scope[left]["totals"][i], scope[right]["totals"][i])]
    for name, n, m in (("all", 114, 78), ("A", 57, 21), ("B", 57, 57),
                       ("giant", 37, 1), ("singletons", 77, 77)):
        part = scope[name]
        assert (part["recordings"], part["components"]) == (n, m)
        for level in ("recording", "component"):
            denom = part[level+"s"]-part["empty_"+level+"s"]
            block = part[level]
            if not denom:
                assert block is None
                continue
            assert sum(block["win_tie_loss"]) == denom
            assert len(block["values"]) == len(names)
            for cover, hit, alt, alternate in block["values"]:
                assert 0 <= hit <= cover <= 1 and 0 <= alternate <= alt <= cover


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("artifacts/memory/vmem"))
    path = parser.parse_args().folder
    result = json.loads((path/"results.json").read_bytes())
    assert result["lock_sha256"] == sha256((path/"lock.json").read_bytes()).hexdigest()
    verify(result)
    evaluation = result["evaluation"]
    for name, row in zip(evaluation["policies"], evaluation["primary"]["all"]["totals"]):
        print(name, "hit", row[3], "/", row[0], "source disabled", row[5])
    print("Anonymous strata and aggregate denominators agree.")


if __name__ == "__main__":
    main()
