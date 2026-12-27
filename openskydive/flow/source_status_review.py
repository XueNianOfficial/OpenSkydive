"""Post-hoc attribution only. No change to the frozen decisions or gates."""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "research/flow/source_status.json.gz"
DIGEST = "2fd79d968398105dc83dabffd7103fb2bcf059e50a951012c3f8c09c8a2975b9"


def identical_before_dispatch(design, ep, slot, sent):
    """Replace only this return's motion by a steady target.

    Preserve every pre-return capture, even if it arrives after the command.
    The paired world has the exact same clock and delivery plan. Compare the
    full RGB digests of all sources delivered up through virtual dispatch.
    """
    if ep["scene"] != "late":
        raise ValueError("expected a delayed move")
    start = design["commands"][4 + slot][0]
    stop = design["commands"][5][0] if slot == 0 else design["end"]
    if not 0 <= sent < stop - start:
        raise ValueError("dispatch outside return")
    plan = design["plans"][f"{ep['loss']}/{ep['link']}"]
    for now, source, _, _ in plan:
        if now > start + sent:
            break
        if design["captures"][source][0] < start:
            continue
        hashes = design["sources"]
        if hashes["late"][source] != hashes["steady"][source]:
            return False
    return True


def review(archive):
    designs = {(d["split"], d["index"]): d for d in archive["design"]}
    cells = defaultdict(Counter)
    for e in archive["episodes"]:
        if e["scene"] == "twin":
            continue
        d = designs[e["split"], e["index"]]
        counts = cells[f"{e['split']}/{e['loss']}/{e['link']}"]
        for slot, w in enumerate(e["windows"]):
            sham, status = w["sham"], w["status"]
            counts["windows"] += 1
            if sham["timely"] and not status["timely"]:
                counts["timely_lost"] += 1
                if not sham["source_right"]:
                    counts["lost_invalid_at_source"] += 1
                if sham["first"] == "wrong":
                    counts["lost_invalid_at_proposal"] += 1
            for arm, r in w.items():
                if r["timely"] and r["source_right"] and r["first"] == "right":
                    counts[arm + "_timely_at_all_three"] += 1
                if e["scene"] != "late" or r["dispatch"] != "wrong":
                    continue
                counts[arm + "_motion_errors"] += 1
                if r["first"] == "right":
                    counts[arm + "_moved_in_queue"] += 1
                if identical_before_dispatch(d, e, slot, r["dispatch_ms"]):
                    goal = d["restored"][slot]
                    xy = d["centers"]["ABCD".index(goal)]
                    if r["hit"] != [goal, *xy]:
                        raise ValueError("steady counterfactual would not be correct")
                    counts[arm + "_indistinguishable"] += 1
    return dict(cells)


def main():
    with gzip.open(PATH) as archive:
        raw = archive.read()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected frozen input")
    print(json.dumps(review(json.loads(raw)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
