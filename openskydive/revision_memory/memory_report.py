"""Recheck training/source hashes and aggregate development counts with the standard library."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"artifacts"/"memory"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_report(path, mixed):
    report = json.loads((path/"dev.json").read_bytes())
    assert report["split"] == "dev" and report["trained"] == digest(path/"trained.json")
    manifest = json.loads((path/"trained.json").read_bytes())
    assert manifest["lock"] == digest(path/"lock.json")
    lock = json.loads((path/"lock.json").read_bytes())
    assert all(digest(ROOT/n) == h for n, h in lock["source"].items())
    assert all(digest(path/n) == h for n, h in manifest["weights"].items())
    name = "memory_dev_shared.py" if mixed else "memory_dev.py"
    assert report["source"] == digest(Path(__file__).with_name(name))
    if mixed:
        assert report["directions"] == digest(Path(__file__).with_name("memory_dev.py"))
    return report


def aggregate(report, variant):
    selected = [data for name, data in report["results"].items()
                if variant == "mixed" or name.startswith(variant+"/")]
    assert len(selected) == 3
    out = {}
    for method in report["methods"]:
        records = [data[method] for data in selected]
        fields = ("histories", "covered", "duplicated", "both", "both_given_cover",
                  "both_without_cover", "same_both", "other_both", "all_history")
        if variant == "mixed":
            fields += ("same_covered", "other_covered", "same_contact", "same_contact_correct",
                       "same_contact_covered", "same_correct_without_cover", "other_correct_without_cover")
        counts = {key: sum(r[key] for r in records) for key in fields}
        assert counts["histories"] == 384
        assert counts["both"] == counts["both_given_cover"] + counts["both_without_cover"]
        counts["all_history_by_seed"] = [r["all_history"] for r in records]
        counts["relevant_both"] = sum(r["relevant"]["both"] for r in records)
        counts["irrelevant_changed"] = sum(r["irrelevant"]["changed"] for r in records)
        if "fixed_indices" in records[0]:
            assert len({tuple(r["fixed_indices"]) for r in records}) == 1
            counts["fixed_indices"] = records[0]["fixed_indices"]
        out[method] = counts
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    bundle = load_report(OUT/"mixed" if args.mixed else OUT, args.mixed)
    result = {variant: aggregate(bundle, variant)
              for variant in (("mixed",) if args.mixed else ("single", "repeat"))}
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("variant method cover dup both chance same other relBoth irrelFlip all4(per seed)")
    for variant, table in result.items():
        for method, values in table.items():
            print(variant, method, *(values[k] for k in ("covered", "duplicated", "both",
                  "both_without_cover", "same_both", "other_both", "relevant_both",
                  "irrelevant_changed", "all_history_by_seed")))


if __name__ == "__main__":
    main()
