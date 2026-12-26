"""Synthetic final epoch check on the frozen Flow forecast handoffs."""

import gzip
import json
from collections import Counter
from hashlib import sha256

from . import cancel as c
from .cancel_gate import Pending

ARCHIVE = c.BASE.with_name("cancel.json.gz")
DIGEST = "51e6f40e0b8b5185b9b277220c1a50f97ca3c9461b4f99a58535731f2158e142"
DELAYS_MS = (0, 1, 2, 3, 4, 7, 8, 16)


def recheck(decision, handoff_us, due_us, revision_us, *, notify_us, terminal_us=0):
    """Model an independently revocable queue without moving the dispatch time.

    The notification takes notify_us to reach the executor. Only the final
    terminal_us remain irreversible. The original forecast decision has already
    handled all revisions up to and including handoff.
    """
    times = (handoff_us, due_us, notify_us, terminal_us)
    if revision_us is not None:
        times += (revision_us,)
    if any(type(x) is not int or x < 0 for x in times):
        raise ValueError("expected nonnegative integer microseconds")
    cutoff = due_us - terminal_us
    if cutoff < handoff_us:
        raise ValueError("final check would precede handoff")
    if decision in c.CANCELED:
        return decision
    if decision != "dispatch":
        raise ValueError("unknown handoff decision")
    if revision_us is not None and revision_us <= handoff_us:
        raise ValueError("forecast passed an already superseded command")

    # Forecast requires frame 10 for dispatch. Retain that source timestamp.
    # The executor can receive epoch updates, never a new observation or score.
    ticket = Pending(
        epoch=1, proposed=handoff_us, source=c.FRAME, cutoff=cutoff, mode="input"
    )
    if revision_us is not None:
        arrival = revision_us + notify_us
        if arrival <= cutoff:
            ticket.revise(arrival, 2)
    return ticket.finish()


def replay():
    """Reconstruct every forecast decision and rescore at its unchanged due time."""
    raw = ARCHIVE.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("changed cancellation archive")
    rows = c.proposals()
    baseline = {}
    sweep = {ms: {} for ms in DELAYS_MS}
    for scene in c.SCENES:
        images = [c.capture(p, scene) for p in rows]
        revision = c.REVISED.get(scene)
        for lag in c.LAGS:
            for tail in c.TAILS:
                key = f"{scene}/{lag}/{tail}/forecast"
                clock = c.schedule("forecast", lag, tail, images[0] is not None)
                _, handoff, due = clock
                choices = [c.decide("forecast", clock, im, revision) for im in images]
                # Sweep D as notification delay with zero terminal tail. An
                # equivalent feasible split is checked separately in tests.
                outcomes = {}
                for ms in DELAYS_MS:
                    outcomes[ms] = [
                        recheck(d, handoff, due, revision, notify_us=ms * 1000)
                        for d in choices
                    ]
                baseline[key] = {
                    "clock": list(clock),
                    "outcomes": "".join(
                        c.score(p, scene, d, due)
                        for p, d in zip(rows, choices, strict=True)
                    ),
                }
                for ms, actions in outcomes.items():
                    sweep[ms][key] = "".join(
                        c.score(p, scene, d, due)
                        for p, d in zip(rows, actions, strict=True)
                    )

    # The archive is an audit target only. No recorded outcome enters either gate.
    frozen = json.loads(gzip.decompress(raw))
    original = {k: v for k, v in frozen["groups"].items() if k.endswith("/forecast")}
    if frozen["indices"] != [p.index for p in rows] or baseline != original:
        raise ValueError("forecast clocks or decisions diverged")
    return baseline, sweep


def counts(groups, scene):
    return Counter(
        code
        for key, codes in groups.items()
        if key.startswith(scene + "/")
        for code in codes
    )


def main():
    baseline, sweep = replay()
    original = {k: row["outcomes"] for k, row in baseline.items()}
    print("D_ms switch_stale hidden_miss stable_hit")
    for label, groups in [("off", original), *sweep.items()]:
        print(
            label,
            counts(groups, "switch")["S"],
            counts(groups, "hidden")["M"],
            counts(groups, "stable")["H"],
        )


if __name__ == "__main__":
    main()
