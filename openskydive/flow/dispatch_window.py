"""Offline interventions on frozen first proposals. No input or live capture."""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from . import deadlines, delivery, resume_cases
from . import risk_accounting as ledger
from . import risk_replay as replay
from .deadline_score import STEP_US, _windows, score

LAG = 8000
SHORT = 30000
DELAYS = (0, 2000, 4000, 6000, LAG)
BUDGETS = (8000, 4000, 2000)


def requested(x):
    """Scoring only. Remove occlusion to separate identity and visibility."""
    visible = x.copy()
    visible[:, :, :4] = 1
    return np.stack([resume_cases._targets(row) for row in visible])


def latest(clock, stamps, start, source, cutoff):
    """Only a strictly newer drawing delivered after the proposal can intervene."""
    if cutoff < start:
        raise ValueError("negative wait")
    j = int(clock.searchsorted(cutoff, side="right")) - 1
    if j < 0 or clock[j] <= start or stamps[j] <= source:
        return None
    if stamps[j] > clock[j]:
        raise ValueError("noncausal source")
    return j


def status(item, y, stop, delay):
    episode, _, now, _, action = item
    due = now + delay
    if due >= stop:
        return "cancel"
    target = y[episode, due // STEP_US]
    return "empty" if target == 0 else "correct" if target == action else "wrong"


def trace(item, end, goal, x, y):
    i, _, now, source, action = item
    due = now + LAG
    if due >= end:
        return "cancel"
    if goal[i, due // STEP_US] != action:
        return "identity"
    if not x[i, source // STEP_US, action - 1]:
        return "source"
    if y[i, due // STEP_US] == action:
        return "returned" if not x[i, now // STEP_US, action - 1] else "correct"
    return "gone_by_proposal" if not x[i, now // STEP_US, action - 1] else "gone_after"


def sample_delay(budget):
    """Spend the entire budget on delivery, processing and the irreversible tail."""
    if type(budget) is not int or not 0 < budget <= LAG:
        raise ValueError("no dispatch-time oracle")
    return LAG - budget


def examine(x, y, observed, packed, row):
    """Keep proposals immutable, including the membership of the short-age cohort."""
    data, times, sources = packed
    items = row["items"]["direct"]
    if score(x, y, items, LAG) != row["scores"]["direct"]:
        raise ValueError("dispatch baseline changed")
    goal = requested(x)
    visible = np.take_along_axis(x[:, :, :4], (goal - 1)[..., None], axis=-1)[..., 0]
    if not np.array_equal(np.where(visible, goal, 0), y):
        raise ValueError("command reconstruction mismatch")
    windows = _windows(x, y)
    result = defaultdict(Counter)
    result["all"]["windows"] = len(windows)
    result["all"]["no_proposal"] = len(windows) - len(items)
    for item in items:
        i, start, now, source, action = item
        due = now + LAG
        end, first = windows[i, start]
        short = due - source <= SHORT
        clocks = times[i, times[i] >= 0]
        index = int(clocks.searchsorted(now))
        if (
            clocks[index] != now
            or sources[i, index] != source
            or not data[i, index, action - 1]
        ):
            raise ValueError("proposal lacks supporting observation")
        base = status(item, y, end, LAG)
        span = trace(item, end, goal, x, y)
        record = Counter({"proposals": 1, "trace_" + span: 1})
        for delay in DELAYS:
            state = status(item, y, end, delay)
            record[f"lag{delay}_{state}"] += 1
            record[f"lag{delay}_{base}_to_{state}"] += 1
            if state == "correct" and now + delay - first <= SHORT:
                record[f"lag{delay}_timely"] += 1
        # Interrupted windows stay cancelled even if a diagnostic might abstain.
        if base != "cancel":
            before, after = (
                source // STEP_US != now // STEP_US,
                now // STEP_US != due // STEP_US,
            )
            record[f"boundaries_{int(before)}_{int(after)}"] += 1
            j = latest(clocks, sources[i], now, source, due)
            if j is not None:
                record["newer"] += 1
                if not data[i, j, action - 1]:
                    record["existing_block_" + base] += 1
            for budget in BUDGETS:
                # Synthetic extra draw only. No access to a later visibility bit.
                drawn = now + sample_delay(budget)
                # The evaluator tracks slot coincidences, never the veto rule.
                shared = drawn // STEP_US == due // STEP_US
                if shared:
                    record[f"extra{budget}_same_slot"] += 1
                if not observed[i, drawn // STEP_US, action - 1]:
                    record[f"extra{budget}_block_{base}"] += 1
                    if shared:
                        record[f"extra{budget}_same_slot_block_{base}"] += 1
                    if base == "correct" and due - first <= SHORT:
                        record[f"extra{budget}_lost_timely"] += 1
        result["all"].update(record)
        result["short" if short else "old"].update(record)
    for lag in DELAYS:
        check = score(x, y, items, lag)
        for name, metric in (
            ("correct", "correct"),
            ("empty", "false_actions"),
            ("wrong", "wrong_target"),
            ("cancel", "cancelled"),
            ("timely", "within_30ms"),
        ):
            if result["all"][f"lag{lag}_{name}"] != check[metric]:
                raise ValueError("delay sensitivity mismatch")
    return result


def run():
    if sha256(ledger.ARCHIVE.read_bytes()).hexdigest() != ledger.PIN:
        raise ValueError("wrong frozen replay")
    runs = ledger.act.load(ledger.ARCHIVE)["runs"]
    seed, visual, _, schedules = next(iter(deadlines.experiments()))
    if runs[0]["seed"] != seed or any(r["groups"] != runs[0]["groups"] for r in runs):
        raise ValueError("training seeds differ")
    totals = defaultdict(Counter)
    for key, x, y, packed in replay.streams(replay.histories(), visual, schedules):
        world, _, cut = key.split("/")
        table = delivery.visual(x, visual)
        result = examine(x, y, table, packed, runs[0]["groups"][key])
        for cohort, counts in result.items():
            for scope in ("all", world):
                totals[int(cut), scope, cohort].update(counts)
    return totals


if __name__ == "__main__":
    for (cut, scope, cohort), counts in sorted(run().items()):
        for name, count in sorted(counts.items()):
            print(cut, scope, cohort, name, count)
