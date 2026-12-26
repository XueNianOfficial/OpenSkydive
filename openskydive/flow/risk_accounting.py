"""Post hoc window accounting. Never imported by a policy or an action gate."""

from collections import Counter
from hashlib import sha256

from . import activation as act
from . import renew, risk_replay, risk_route
from .deadline_score import STEP_US, _windows, score

ARCHIVE = risk_replay.BASE.with_name("risk_replay.json.gz")
PIN = "1b89e627682089f28ba8abc2a760c6d8aaade0ac51eb717fae861c3f57651ed2"


def outcome(item, labels, stop):
    if item is None:
        return "none"
    episode, _, now, _, action = item
    due = now + act.LAG
    if due >= stop:
        return "cancel"
    target = labels[episode, due // STEP_US]
    if target == 0:
        return "empty"
    return "correct" if target == action else "wrong"


def classify(direct, age, choice):
    """A delayed arm must take the entire age path, including abstention."""
    if direct is None:
        if age is not None or choice is not None:
            raise ValueError("proposal without direct candidate")
        return "missing"
    if direct[2] + act.LAG - direct[3] <= renew.BUDGET:
        if age != direct or choice != direct:
            raise ValueError("fresh choice changed")
        return "fresh"
    if age is not None and age[2] <= direct[2]:
        raise ValueError("confirmation did not wait")
    if choice == direct:
        return "kept"
    if choice == age:
        return "waited"
    raise ValueError("choice outside either path")


def account(x, y, record):
    mapped = {}
    for name in risk_route.MODES:
        items = record["items"][name]
        if score(x, y, items, act.LAG) != record["scores"][name]:
            raise ValueError("dispatch score changed")
        mapped[name] = {tuple(p[:2]): p for p in items}
    totals = {name: Counter() for name in risk_route.MODES}
    for key, (stop, _) in _windows(x, y).items():
        direct, age = mapped["direct"].get(key), mapped["age"].get(key)
        initial = outcome(direct, y, stop)
        for name, lookup in mapped.items():
            selected = lookup.get(key)
            route = classify(direct, age, selected)
            final = outcome(selected, y, stop)
            totals[name][route, initial, final] += 1
    if totals["age"].total() != record["scores"]["direct"]["tasks"]:
        raise ValueError("incomplete ledger")
    if sum(
        n for (route, _, _), n in totals["age"].items() if route == "waited"
    ) != record["diag"].get("old", 0):
        raise ValueError("old cohort changed")
    return totals


def run():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected frozen cohort")
    runs = act.load(ARCHIVE)["runs"]
    if [r["seed"] for r in runs] != [5191, 5192, 5193] or any(
        r["groups"] != runs[0]["groups"] for r in runs
    ):
        raise ValueError("training seeds cannot be collapsed")
    histories = {name: (x, y) for name, x, y in risk_replay.histories()}
    totals = {}
    for group, record in runs[0]["groups"].items():
        world, clock, cut = group.split("/")
        results = account(*histories[world], record)
        for name, counts in results.items():
            for scope in ("all", clock):
                totals.setdefault((int(cut), scope, name), Counter()).update(counts)
    return totals


if __name__ == "__main__":
    for (cut, scope, mode), counts in sorted(run().items()):
        for (route, initial, final), n in sorted(counts.items()):
            print(cut, scope, mode, route, initial, final, n)
