"""Causal interval clocks on lossy synthetic streams. CPU only, no weights."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import OUT
from . import time_policy as tp

HOLDOUT = 94122
PASSIVE = ("direct", "pause", "reset", "confirm")
ARMS = (*PASSIVE, "gap_probe", "track", "track_lossy", "dense")


class Clock:
    """One action per instruction. Only the simulator knows skipped samples."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown clock")
        self.arm = arm
        self.goal = None
        self.done = self.previous = self.pending = False
        self.low = self.high = self.direct = self.paused = 0

    def observe(self, pixels, pulse, dt, gap):
        """Consume two observed presence bits and a command (0, A=1, B=2).

        gap means a discontinuity in source sequence numbers. The elapsed
        milliseconds are measured between deliveries in source time.
        """
        if pulse:
            self.goal = pulse
            self.done = self.previous = self.pending = False
            self.low = self.high = self.direct = self.paused = 0
        if self.goal is None:
            raise ValueError("missing initial request")
        if self.done:
            return 0, False, False
        if not pixels[self.goal - 1]:
            self.previous = self.pending = False
            self.low = self.high = self.direct = self.paused = 0
            return 0, False, False
        if self.previous:
            self.direct += dt
            self.high += dt
            self.low = 0 if gap else self.low + dt
            self.paused += 0 if gap else dt
        elif gap and not pulse:
            # A first sighting may have started just after the last absence.
            self.high = dt
        self.previous = True
        limit = tp.THRESHOLD_MS
        certain = self.low >= limit
        ambiguous = self.low < limit <= self.high
        if self.arm in ("direct", "dense"):
            fire = self.direct >= limit
        elif self.arm == "pause":
            fire = self.paused >= limit
        elif self.arm == "confirm":
            # One fresh adjacent sample is a heuristic, not continuity proof.
            fire = certain or (self.pending and not gap)
            self.pending = self.direct >= limit
        else:
            fire = certain
        self.done = fire
        probe = self.arm in ("track", "track_lossy") or (
            self.arm == "gap_probe" and self.low < self.high
        )
        return self.goal if fire else 0, probe and not fire, ambiguous and not fire


def datasets():
    suites, kept = tp.evaluation()
    x, dt = suites["regular"]
    mask = np.zeros_like(dt, dtype=bool)
    np.put_along_axis(mask, kept, True, axis=1)
    for name, seed in (("legacy", tp.TEST_SEED), ("holdout", HOLDOUT)):
        if name == "holdout":
            rng = np.random.default_rng(seed)
            x, dt = tp.streams(rng, 512)
            mask = rng.random(dt.shape) < 0.5
            mask[:, -1] = True
            mask |= x[:, :, 2:].any(-1)
        # Delivery of a requested extra sample is independent of its content.
        available = np.random.default_rng(seed + 2000).random(dt.shape) < 0.5
        yield name, seed, x, dt, mask, available


def simulate(arm, x, dt, mask, available):
    """Only inspect an observation after admission. Requests last one tick."""
    if (
        dt.ndim != 2
        or not dt.size
        or dt.dtype.kind not in "iu"
        or dt[:, 0].any()
        or (dt[:, 1:] <= 0).any()
    ):
        raise ValueError("expected positive integer source intervals after t=0")
    if (
        x.shape != (*dt.shape, 4)
        or mask.shape != dt.shape
        or available.shape != dt.shape
        or mask.dtype != bool
        or available.dtype != bool
    ):
        raise ValueError("unaligned stream or invalid delivery masks")
    if not mask[:, 0].all() or (x[:, :, 2:].any(-1) & ~mask).any():
        raise ValueError("the command stream must be lossless")
    pred = np.zeros_like(dt)
    seen = np.zeros_like(mask)
    deferred = np.zeros_like(mask)
    now = dt.cumsum(1)
    cost = Counter(requests=0, failed_extra_reads=0)
    for i in range(len(x)):
        clock = Clock(arm)
        request = False
        last = 0
        for t in range(dt.shape[1]):
            cost["requests"] += int(request)
            if not mask[i, t] and arm != "dense":
                if not request:
                    continue
                request = False
                if arm == "track_lossy" and not available[i, t]:
                    cost["failed_extra_reads"] += 1
                    continue
            seen[i, t] = True
            obs = x[i, t]
            pulse = int(obs[2]) + 2 * int(obs[3])
            pred[i, t], request, deferred[i, t] = clock.observe(
                obs[:2], pulse, int(now[i, t] - now[i, last]), t > last + 1
            )
            last = t
    cost.update(reads=int(seen.sum()), extra_reads=int((seen & ~mask).sum()))
    return pred, seen, deferred, dict(cost)


def score(x, truth, pred, deferred):
    result = tp.counts(x, truth, pred)
    abstentions = unsafe = 0
    revised_actions = revised_hits = 0
    false_ids = []
    for i, obs in enumerate(x):
        starts = np.flatnonzero(obs[:, 2:].any(-1)).tolist()
        for a, b in zip(starts, starts[1:] + [len(obs)], strict=True):
            action = tp.first_event(pred[i, a:b])
            expected = tp.first_event(truth[i, a:b])
            if a and expected is not None:
                revised_actions += 1
                revised_hits += int(expected == action)
            if action is None:
                abstentions += int(deferred[i, a:b].any())
                continue
            offset, target = action
            unsafe += int(truth[i, a + offset] != target)
            if expected is None:
                false_ids.append([i, a])
    result.update(
        unsafe_at_fire=unsafe,
        deferred_without_action=abstentions,
        revision_action_requests=revised_actions,
        revision_action_exact=revised_hits,
        false_trial_and_request_start=false_ids,
    )
    return result


def controls(outputs, x, dt, mask, available, seed):
    """Replay identical read masks across clocks without consulting labels."""
    # A blind camera samples additional frames at a fixed probability.
    # This is a similar-budget comparison, not exact per-trial cost matching.
    random = np.random.default_rng(seed + 3000).random(mask.shape) < 0.40
    extra = int((random & ~mask).sum())
    schedule = (
        mask | random,
        {
            "requests": int(random.sum()),
            "failed_extra_reads": 0,
            "reads": int(mask.sum()) + extra,
            "extra_reads": extra,
        },
    )
    lossy = outputs["track_lossy"]
    for name, policy, (reads, cost) in (
        ("random_direct", "direct", schedule),
        ("random_reset", "reset", schedule),
        ("lossy_direct", "direct", (lossy[1], lossy[3])),
    ):
        pred, seen, deferred, _ = simulate(policy, x, dt, reads, available)
        outputs[name] = pred, seen, deferred, cost


def revisit(x, mask, truth, outputs):
    """Track historical retained-grid false fires on the full timeline."""
    reviewed = []
    direct = outputs["direct"][0]
    for i, obs in enumerate(x):
        starts = np.flatnonzero(obs[:, 2:].any(-1)).tolist()
        for a, b in zip(starts, starts[1:] + [len(obs)], strict=True):
            if not direct[i, a:b].any() or truth[i, a:b][mask[i, a:b]].any():
                continue
            reviewed.append(
                {
                    "trial": i,
                    "request_start": a,
                    "eligible_steps": (a + np.flatnonzero(truth[i, a:b])).tolist(),
                    "fired_steps": {
                        name: (a + np.flatnonzero(pred[i, a:b])).tolist()
                        for name, (pred, *_) in outputs.items()
                    },
                }
            )
    return reviewed


def run():
    report = {"threshold_ms": tp.THRESHOLD_MS, "suites": {}}
    for name, seed, x, dt, mask, available in datasets():
        evidence = (x, dt, mask, available)
        arms = {}
        # Generate all actions before producing the scoring labels.
        outputs = {arm: simulate(arm, *evidence) for arm in ARMS}
        controls(outputs, *evidence, seed)
        truth = tp.labels(x, dt)
        if name == "legacy":
            report["legacy_false_review"] = revisit(x, mask, truth, outputs)
        for arm, (pred, seen, deferred, cost) in outputs.items():
            arms[arm] = {
                "full": score(x, truth, pred, deferred),
                "cost": cost,
                "actions": tp.symbols(pred),
                "read_mask": tp.symbols(seen.astype(int), ".+"),
                "deferred": tp.symbols(deferred.astype(int), ".?"),
            }
            if name == "legacy" and arm in PASSIVE:
                # Historical denominator. Every row has exactly 12 deliveries.
                idx = np.nonzero(mask)[1].reshape(len(x), -1)
                selected = np.arange(len(x))[:, None], idx
                arms[arm]["full_at_kept"] = score(
                    x[selected], truth[selected], pred[selected], deferred[selected]
                )
        report["suites"][name] = {
            "seed": seed,
            "availability_seed": seed + 2000,
            "random_seed": seed + 3000,
            "input_sha256": hashlib.sha256(
                b"".join(a.tobytes() for a in evidence)
            ).hexdigest(),
            "base_reads": int(mask.sum()),
            "source_frames": int(mask.size),
            "arms": arms,
        }
    return report


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "gap_clock.json")
    path = parser.parse_args().output
    result = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print(path)


if __name__ == "__main__":
    main()
