"""Recompute metrics, check temporal invariants and compare paired cases offline."""

import json
from statistics import median

from . import ROOT
from .evaluate import CASES, percentiles, summarize
from .runtime import MODES


def pairs(full, other):
    common = [
        i for i in full if i in other and full[i]["success"] and other[i]["success"]
    ]

    def compare(key):
        differences = [
            full[i][key] - other[i][key]
            for i in common
            if full[i][key] is not None and other[i][key] is not None
        ]
        return {
            "n": len(differences),
            "faster": sum(d < 0 for d in differences),
            "median_delta_ms": round(median(differences), 3) if differences else None,
        }

    return {
        k: compare(k)
        for k in ("e2e_ms", "first_action_ms", "revision_to_new_action_ms")
    }


def audit(report):
    by_mode = {name: {} for name in MODES}
    for row in report["trials"]:
        entries = by_mode[row["mode"]]
        idx = row["case"]
        assert idx not in entries
        entries[idx] = row
        assert row["requests"][0]["text"] == CASES[idx].prompt
        assert row["revision"] == CASES[idx].revision
        assert row["e2e_ms"] == row["requests"][-1]["end"]
        if row["mode"] != "queued":
            assert row["obsolete_inputs"] == 0
        prev = 0
        for action in row["actions"]:
            assert prev <= action["issue"] <= action["sent"]
            prev = action["sent"]
            seq = action["seq"]
            for check in action["checks"]:
                assert check["seq"] > seq and check["at"] >= prev
                prev = check["at"]
                seq = check["seq"]
            if (
                row["mode"] in ("parallel", "serial", "buffered")
                and not action.get("interrupted")
                and row["success"]
            ):
                assert action["checks"][-1]["verdict"] in ("accept", "retry")
    extras = {}
    for mode, entries in by_mode.items():
        assert set(entries) == {
            i for i, c in enumerate(CASES) if mode != "queued" or c.revision
        }
        assert summarize(list(entries.values())) == report["summary"][mode]
        extras[mode] = {}
        for name, match in [
            ("planning_change", lambda c: c.early),
            ("execution_change", lambda c: c.revision and not c.early),
            ("stop", lambda c: c.revision in ("停", "取消")),
            ("truncation", lambda c: ("save", "corrupt") in c.fault),
            ("non_fault", lambda c: not c.fault and not c.revision),
        ]:
            rows = [r for i, r in entries.items() if match(CASES[i])]
            extras[mode][name] = {
                "n": len(rows),
                "passed": sum(r["success"] for r in rows),
                "wall_ms": percentiles([r["e2e_ms"] for r in rows]),
                "revision_to_end_ms": percentiles(
                    [r["revision_to_end_ms"] for r in rows if r["revision"]]
                ),
            }
    full = by_mode["parallel"]
    checks = [c for r in full.values() for a in r["actions"] for c in a["checks"]]
    return {
        "n": len(report["trials"]),
        "cases": len(full),
        "paired_parallel_minus": {
            m: pairs(full, other) for m, other in by_mode.items() if m != "parallel"
        },
        "parallel": {
            "checks": len(checks),
            "waits": sum(c["verdict"] == "wait" for c in checks),
            "vision_ms": percentiles([c["vision_ms"] for c in checks]),
            "capture_ms": percentiles([c["capture_ms"] for c in checks]),
            "frames": sum(r["vision_frames"] for r in full.values()),
            "overlap_ms": percentiles([r["overlap_ms"] for r in full.values()]),
            "truncated_detected": sum(c.get("mismatch", 0) >= 0.5 for c in checks),
        },
        "by_case_type": extras,
    }


def main():
    base = ROOT / "research"
    result = audit(json.loads((base / "relay_results.json").read_text(encoding="utf8")))
    (base / "relay_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(result["parallel"], result["paired_parallel_minus"]["serial"])


if __name__ == "__main__":
    main()
