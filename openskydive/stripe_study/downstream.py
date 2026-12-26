"""Replay each original event path with its arm's first measured Reader outputs."""

from copy import copy

import torch

from ..paired.evidence import require
from ..recall import COMMANDS, Session
from ..relay.model import View

COUNTS = {"locate": 1038, "effect": 1913, "delta": 1980, "gate": 108, "candidate": 108}
WIDTH = {"effect": 3, "delta": 13, "gate": 2, "candidate": 13}


def view(record):
    return View(
        torch.tensor(record["scores"], dtype=torch.float32),
        torch.tensor(record["cells"], dtype=torch.long),
    )


def locate(v, goal):
    try:
        kind, position = v.locate(goal)
    except LookupError:
        return None
    return [kind, list(position)]


def events(row):
    inputs = [(c["start"], c) for c in row["commands"] if c["purpose"] != "receipt"]
    inputs.extend(
        (t["delivery"]["worker_start"], t)
        for t in row["transactions"]
        if t["delivery"] and "worker_start" in t["delivery"]
    )
    require(
        len({t for t, _ in inputs}) == len(inputs), "ambiguous Delta operation order"
    )
    return [v for _, v in sorted(inputs, key=lambda item: item[0])]


def organize(batches):
    """Preserve order, including all three copies of a session across schedules."""
    for name, rows in batches.items():
        for row in rows:
            yield name + "/" + row["run"], row


def historical(row):
    """Use raw Effect probabilities; Receipt may have overridden the final verdict."""
    values = {k: [] for k in COUNTS}
    for a in row["actions"]:
        if a["kind"] != "save":
            values["locate"].append([a["kind"], a["input"]])
        values["effect"].extend(c["raw"] for c in a["checks"])
    for e in events(row):
        if "purpose" in e:
            values["delta"].append(e["logits"])
        else:
            for k in ("gate", "candidate"):
                values[k].append(e["delivery"][k + "_logits"])
    return values


@torch.inference_mode()
def replay(row, predictions, models):
    """Fix the trajectory, including commit status even for a failing control."""
    delivered = {}
    for rd in row["readings"]:
        k = rd["seq"]
        if rd["source"] == k:
            key = row["captures"][k - 1]["rgb"]
            delivered[k] = predictions[key]
        else:
            delivered[k] = delivered[rd["source"]]
    values = {k: [] for k in COUNTS}
    for action in row["actions"]:
        kind, goal = action["kind"], action["goal"]
        if kind != "save":
            values["locate"].append(locate(delivered[action["seq"]], goal))
        before = delivered[action.get("draft_seq", action["seq"])]
        for c in action["checks"]:
            after = delivered[c["seq"]]
            _, raw = models.vision.judge(before, after, goal, kind)
            values["effect"].append(raw)
    session = Session(models.nets["delta"], readonly_idle=True)
    for e in events(row):
        if "purpose" in e:
            logits = session.advance(delivered[e["seq"]].scores, COMMANDS[e["event"]])
            values["delta"].append(logits.tolist())
        else:
            outcome = row["actions"][e["ordinal"]]["checks"][-1]
            p = delivered[outcome["seq"]].scores
            values["gate"].append(models.nets["gate"](p).tolist())
            candidate = copy(session)
            values["candidate"].append(candidate.advance(p, COMMANDS[1]).tolist())
            if e["delivery"]["result"] == "committed":
                session = candidate
    require(session.tick == row["ticks"], "fixed history diverged")
    return values
