"""CPU-only causal dwell-time experiment on synthetic two-object observations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[2] / "artifacts" / "flow"
SEEDS = (4121, 4122, 4123)
TEST_SEED = 94117
THRESHOLD_MS = 400
STEPS = 24
TRAIN = 4096
EVAL = 128
UPDATES = 500
BATCH = 96
ARMS = ("gru", "gru_dt", "gated_clock")
CONTROLS = {
    "balanced": (94118, 387, 413),
    "boundary400": (94119, 399, 400),
    "boundary401": (94120, 399, 401),
}
PAIRED = ("matched", "shared_tail", *CONTROLS)


def streams(rng, count):
    """Each row has two presence bits and two one-shot instruction bits."""
    x = np.zeros((count, STEPS, 4), np.float32)
    x[:, 0, :2] = rng.integers(2, size=(count, 2))
    for t in range(1, STEPS):
        fresh = rng.random((count, 2)) < 0.22
        visible = rng.random((count, 2)) < 0.62
        x[:, t, :2] = np.where(fresh, visible, x[:, t - 1, :2])
    first = rng.integers(2, size=count)
    x[np.arange(count), 0, 2 + first] = 1
    switch = np.flatnonzero(rng.random(count) < 0.7)
    when = rng.integers(5, STEPS - 5, size=len(switch))
    x[switch, when, 3 - first[switch]] = 1
    dt = rng.integers(30, 91, size=(count, STEPS))
    dt[:, 0] = 0
    return x, dt


def matched(rng, pairs):
    """Swap early and late intervals, keeping every observation and total time."""
    x, dt = streams(rng, pairs)
    x[:, :, 2:] = 0
    x = x.repeat(2, axis=0)
    dt = dt.repeat(2, axis=0)
    for i in range(pairs):
        j = 2 * i
        both = slice(j, j + 2)
        k = int(rng.integers(6, 10))
        start = STEPS - 1 - k
        goal = int(rng.integers(2))
        switch = i % 2
        x[both, 0, 2 + (goal ^ switch)] = 1
        if switch:
            # The new target was already on screen before the revision.
            x[both, :start, 1 - goal] = 0
            x[both, start - 2 : start, 1 - goal] = 1
            x[both, start, 2 + goal] = 1
            x[both, start - 2 :, goal] = 1
        else:
            x[both, :start, goal] = 0
            x[both, start:, goal] = 1
        slow = rng.integers(76, 91, size=k)
        fast = rng.integers(30, 42, size=k)
        dt[j, 1 : k + 1], dt[j, -k:] = slow, fast
        dt[j + 1, 1 : k + 1], dt[j + 1, -k:] = fast, slow
    return x, dt


def bounded_intervals(rng, total, size):
    """Randomly split an integer duration into training-range intervals."""
    result = []
    for left in reversed(range(size)):
        low = max(30, total - 90 * left)
        high = min(90, total - 30 * left)
        result.append(rng.integers(low, high + 1))
        total -= result[-1]
    return rng.permutation(result)


def balanced_pairs(seed, low_ms, high_ms, pairs):
    """A paired permutation and its inverse balance each absolute time index.

    Three intervals change by (+d, -2d, +d). The late dwell includes only
    the last change. The early dwell includes the last two, so reversing the
    permutation makes the positive example longer in both pairs.
    """
    if pairs % 2:
        raise ValueError("counterbalancing requires an even number of pairs")
    rng = np.random.default_rng(seed)
    distractors = np.random.default_rng(seed + 1000)
    x, dt = streams(rng, pairs)
    x[:, :, 2:] = 0
    x, dt = x.repeat(2, axis=0), dt.repeat(2, axis=0)
    delta = high_ms - low_ms
    for block in range(pairs // 2):
        early, late = np.sort(rng.choice(np.arange(14, 18), size=2, replace=False))
        slots = [
            rng.integers(4, early + 1),
            rng.integers(early + 1, late + 1),
            rng.integers(late + 1, STEPS - 3),
        ]
        mid = rng.integers(56, 65)
        a = [mid - delta, mid + delta, mid]
        b = [mid, mid - delta, mid + delta]
        for offset, start in enumerate((early, late)):
            j = block * 4 + 2 * offset
            both = slice(j, j + 2)
            goal = int(rng.integers(2))
            switch = (block + offset) % 2
            x[both, 0, 2 + (goal ^ switch)] = 1
            x[both, : start - 2, 1 - (goal ^ switch)] = distractors.integers(
                2, size=start - 2
            )
            if switch:
                x[both, start, 2 + goal] = 1
                x[both, :start, 1 - goal] = 0
                x[both, start - 2 : start, 1 - goal] = 1
                x[both, start - 2 :, goal] = 1
            else:
                x[both, :start, goal] = 0
                x[both, start:, goal] = 1
            dt[j, slots], dt[j + 1, slots] = (b, a) if start == early else (a, b)
            rest = [k for k in range(start + 1, STEPS) if k not in slots]
            remaining = low_ms - mid * (2 if start == early else 1)
            dt[both, rest] = bounded_intervals(rng, remaining, len(rest))
    return x, dt


def single_interval(dt, truth):
    """Binary fire/wait diagnostic, allowing a separate lookup per position.

    Fitting the majority for every exact gap on these very rows is an upper
    bound for a fixed-position gap-only classifier, not an out-of-sample fit.
    """
    fire = truth[:, -1] != 0
    lookup, differing = [], []
    for column in dt[:, 1:].T:
        pos = np.bincount(column[fire], minlength=91)
        neg = np.bincount(column[~fire], minlength=91)
        lookup.append(int(np.maximum(pos, neg).sum()))
        differing.append(int((column[::2] != column[1::2]).sum()))
    return {
        "trials": len(dt),
        "first_lt_55_correct": int(((dt[:, 1] < 55) == fire).sum()),
        "best_fixed_lookup": max(lookup),
        "lookup_correct_by_position": lookup,
        "pairs_differing_by_position": differing,
    }


def evaluation():
    rng = np.random.default_rng(TEST_SEED)
    x, dt = streams(rng, EVAL)
    # Same observations, with a speed change outside the training range.
    rate = np.full_like(dt, 17)
    rate[:, STEPS // 2 :] = 125
    rate[1::2] = rate[1::2, ::-1].copy()
    rate[:, 0] = 0
    # Retain every instruction, first and last observations, and half the frames.
    priority = rng.random(dt.shape)
    priority[x[:, :, 2:].any(-1)] = -1
    priority[:, -1] = -1
    kept = np.sort(priority.argsort(axis=1)[:, : STEPS // 2], axis=1)
    index = np.arange(len(x))[:, None], kept
    drops = x[index], np.diff(dt.cumsum(axis=1)[index], prepend=0, axis=1)
    pair_x, pair_dt = matched(rng, EVAL)
    # The final delta alone separates the first paired suite. In a second
    # control both last intervals are 50 ms. Move the old suffix out of the
    # observation window of the active target, preserving within-pair totals.
    shared = pair_dt.copy()
    shared[:, 10:12] = pair_dt[:, -2:]
    shared[:, -2:] = 50
    suites = {
        "regular": (x, dt),
        "rate_change": (x, rate),
        "dropped": drops,
        "matched": (pair_x, pair_dt),
        "shared_tail": (pair_x, shared),
        **{k: balanced_pairs(*params, EVAL) for k, params in CONTROLS.items()},
    }
    return suites, kept


def labels(x, dt, threshold_ms=THRESHOLD_MS):
    """Scoring only. Reset on a request or absence and start at first sight."""
    now = dt.cumsum(axis=1)
    result = np.zeros_like(dt)
    for i, row in enumerate(x):
        start = None
        goal = None
        for t, obs in enumerate(row):
            if obs[2:].any():
                goal = int(obs[2:].argmax())
                start = None
            if not obs[goal]:
                start = None
            elif start is None:
                start = now[i, t]
            elif now[i, t] - start >= threshold_ms:
                result[i, t] = 1 + goal
    return result


def rule_clock(x, dt, threshold_ms=THRESHOLD_MS):
    """Online reference with an explicit target latch and the known threshold."""
    target = np.zeros(len(x), dtype=int)
    age = np.zeros_like(target)
    previous = np.zeros(len(x), dtype=bool)
    result = np.zeros_like(dt)
    for t, obs in enumerate(x.transpose(1, 0, 2)):
        changed = obs[:, 2:].any(-1)
        target = np.where(changed, obs[:, 2:].argmax(-1), target)
        visible = obs[np.arange(len(x)), target].astype(bool)
        age = np.where(previous & visible & ~changed, age + dt[:, t], 0)
        previous = visible
        result[:, t] = np.where(age >= threshold_ms, target + 1, 0)
    return result


def visibility_labels(x):
    """Auxiliary training supervision only. Zero means target absent."""
    current = np.zeros(len(x), dtype=np.int64)
    y = np.empty(x.shape[:2], dtype=np.int64)
    for t, obs in enumerate(x.transpose(1, 0, 2)):
        pulse = obs[:, 2:]
        current = np.where(pulse.any(1), pulse.argmax(1), current)
        y[:, t] = (current + 1) * obs[np.arange(len(x)), current]
    return y


def integrate(gate, pulses, dt, threshold_ms):
    """Online integer clock. No access to visibility bits or target identity."""
    if type(threshold_ms) is not int or threshold_ms <= 0:
        raise ValueError("positive integer threshold required")
    if gate.shape != dt.shape or gate.shape != pulses.shape:
        raise ValueError("unaligned observations")
    if dt.dtype.kind not in "iu" or (dt < 0).any():
        raise ValueError("integer milliseconds required")
    age = np.zeros(len(gate), dtype=np.int64)
    last = np.zeros_like(age)
    output = np.zeros_like(gate)
    for t, selected in enumerate(gate.T):
        keep = (selected != 0) & (selected == last) & ~pulses[:, t]
        age = np.where(keep, age + dt[:, t].astype(np.int64), 0)
        output[:, t] = np.where(age >= threshold_ms, selected, 0)
        last = selected
    return output


def stress_suites(count=64):
    """Identical scenes for repeated and alternating commands, 4 requests each."""
    rng = np.random.default_rng(94121)
    x = np.zeros((count, 64, 4), dtype=np.float32)
    x[:, :, :2] = 1
    x[count // 2 :, :, :2] = rng.random((count - count // 2, 64, 2)) > 0.08
    dt = rng.integers(30, 91, size=(count, 64))
    dt[:, 0] = 0
    first = rng.integers(2, size=count)
    suites = {}
    for flip, name in enumerate(("reissue", "alternate")):
        stream = x.copy()
        for step, at in enumerate((0, 15, 31, 46)):
            stream[np.arange(count), at, 2 + (first ^ (step % 2 * flip))] = 1
        suites[name] = stream, dt
    return suites


class TimePolicy(nn.Module):
    """Only per-frame observations, request pulses and adjacent deltas enter."""

    def __init__(self, arm, width=24):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        # Identical input width and initialization for the two plain GRUs.
        self.control = nn.GRU(4 if arm == "gated_clock" else 5, width, batch_first=True)
        self.head = nn.Linear(width, 2 if arm == "gated_clock" else 3)
        if arm == "gated_clock":
            self.threshold = nn.Parameter(torch.tensor(1.5))
            self.scale = nn.Parameter(torch.tensor(1.5))

    def forward(self, x, dt):
        intervals = dt.float().unsqueeze(-1) / 100.0
        if self.arm != "gated_clock":
            channel = intervals if self.arm == "gru_dt" else torch.zeros_like(intervals)
            hidden, _ = self.control(torch.cat((x, channel), dim=-1))
            return self.head(hidden)
        hidden, _ = self.control(x)
        gates = torch.sigmoid(self.head(hidden))
        # Two latent clocks. A closed gate erases the state, and an interval
        # contributes only to the extent that both endpoints are active.
        z = prev = x.new_zeros((x.shape[0], 2))
        states = []
        for gate, delta in zip(gates.unbind(1), intervals.unbind(1), strict=True):
            z = gate * (z + prev * delta)
            prev = gate
            states.append(z)
        score = F.softplus(self.scale) * (
            torch.stack(states, dim=1) - F.softplus(self.threshold)
        )
        return torch.cat((torch.zeros_like(score[:, :, :1]), score), dim=-1)


def fit(arm, seed, inputs, target):
    torch.manual_seed(seed)
    net = TimePolicy(arm)
    opt = torch.optim.Adam(net.parameters(), lr=0.012)
    x, dt = map(torch.from_numpy, inputs)
    y = torch.as_tensor(target, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + 100)
    for _ in range(UPDATES):
        idx = torch.randint(len(x), (BATCH,), generator=generator)
        logits = net(x[idx], dt[idx])
        loss = F.cross_entropy(logits.transpose(1, 2), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


def symbols(matrix, alphabet=".AB"):
    table = np.array(list(alphabet))
    return ["".join(row) for row in table[matrix]]


def describe(x, dt, truth):
    packed = x.astype(int) @ np.array([1, 2, 4, 8])
    return {
        "observations": symbols(packed, "0123456789abcdef"),
        "dt_ms": dt.tolist(),
        "truth": symbols(truth),
    }


def first_event(row):
    indices = np.flatnonzero(row)
    if len(indices):
        return int(indices[0]), int(row[indices[0]])
    return None


def counts(x, truth, predictions, paired=False):
    """First firing must match the exact sample and target within each request."""
    exact = revised = revised_exact = requests = actions = hits = false = 0
    mistakes = {"early": 0, "late": 0, "wrong_target": 0, "missed": 0}
    for obs, y, p in zip(x, truth, predictions, strict=True):
        starts = np.flatnonzero(obs[:, 2:].any(-1)).tolist()
        ok = True
        for a, b in zip(starts, starts[1:] + [len(y)], strict=True):
            expected = first_event(y[a:b])
            proposal = first_event(p[a:b])
            match = expected == proposal
            requests += 1
            actions += expected is not None
            hits += expected is not None and match
            false += expected is None and not match
            if expected is not None and not match:
                if proposal is None:
                    mistakes["missed"] += 1
                elif proposal[1] != expected[1]:
                    mistakes["wrong_target"] += 1
                else:
                    mistakes["early" if proposal[0] < expected[0] else "late"] += 1
            revised += a > 0
            revised_exact += a > 0 and match
            ok &= match
        exact += ok
    result = {
        "trials": len(x),
        "exact": exact,
        "requests": requests,
        "action_requests": actions,
        "action_exact": hits,
        "action_errors": mistakes,
        "false_actions_on_wait": false,
        "revisions": revised,
        "revision_exact": revised_exact,
    }
    if paired:
        final = predictions[:, -1] == truth[:, -1]
        result.update(
            pairs=len(x) // 2,
            final_correct=int(final.sum()),
            both_final=int(final.reshape(-1, 2).all(1).sum()),
        )
    return result


def assess(suites, targets, policy=None):
    result = {}
    with torch.inference_mode():
        for name, (x, dt) in suites.items():
            if policy is None:
                pred = rule_clock(x, dt)
            else:
                pred = (
                    policy(torch.from_numpy(x), torch.from_numpy(dt)).argmax(-1).numpy()
                )
            result[name] = {
                "counts": counts(x, targets[name], pred, name in PAIRED),
                "outputs": symbols(pred),
            }
    return result


def training(seed, suites):
    """Reject even exact observation matches that have different timing."""
    test_obs = {obs.tobytes() for x, _ in suites.values() for obs in x}
    rng = np.random.default_rng(seed)
    x, dt = streams(rng, TRAIN)
    while True:
        hits = [i for i, row in enumerate(x) if row.tobytes() in test_obs]
        if not hits:
            return x, dt
        x[hits], dt[hits] = streams(rng, len(hits))


@torch.inference_mode()
def explicit_assess(net, suites, retained_truth):
    """Freeze one gate prediction stream across all requested thresholds."""
    result = {}
    for name, (x, dt) in suites.items():
        gate = net(torch.from_numpy(x), torch.from_numpy(dt)).argmax(-1).numpy()
        pulses = x[:, :, 2:].any(-1)
        tested = {}
        thresholds = (
            (400, 250, 650) if name in ("regular", "reissue", "alternate") else (400,)
        )
        for limit in thresholds:
            y = labels(x, dt, limit)
            pred = integrate(gate, pulses, dt, limit)
            np.testing.assert_array_equal(rule_clock(x, dt, limit), y)
            tested[str(limit)] = {
                "outputs": symbols(pred),
                "counts": counts(x, y, pred, name in PAIRED),
            }
            if name == "dropped" and limit == THRESHOLD_MS:
                tested[str(limit)]["against_full_at_kept"] = counts(
                    x, retained_truth, pred
                )
        result[name] = {
            "gate": symbols(gate),
            "gate_errors": int((gate != visibility_labels(x)).sum()),
            "thresholds": tested,
        }
    return result


def run():
    torch.set_num_threads(1)
    suites, kept = evaluation()
    stress = stress_suites()
    targets = {k: labels(*v) for k, v in suites.items()}
    retained = np.take_along_axis(targets["regular"], kept, axis=1)
    mismatch = retained != targets["dropped"]
    record = {
        "threshold_ms": THRESHOLD_MS,
        "test_seed": TEST_SEED,
        "train_per_seed": TRAIN,
        "updates": UPDATES,
        "batch": BATCH,
        "suites": {k: describe(*v, targets[k]) for k, v in suites.items()},
        "single_interval": {
            k: single_interval(suites[k][1], targets[k]) for k in PAIRED
        },
        "drop_check": {
            "kept": kept.tolist(),
            "full_truth_at_kept": symbols(retained),
            "different_trials": int(mismatch.any(1).sum()),
            "different_frames": int(mismatch.sum()),
        },
        "rule_clock": assess(suites, targets),
        "runs": [],
        "explicit_clock": {
            "stress": {k: describe(*v, labels(*v)) for k, v in stress.items()},
            "runs": [],
        },
    }
    for seed in SEEDS:
        inputs = training(seed, suites)
        target = labels(*inputs)
        trial = {
            "seed": seed,
            "train_sha256": hashlib.sha256(
                b"".join(a.tobytes() for a in inputs)
            ).hexdigest(),
        }
        for arm in ARMS:
            trial[arm] = assess(suites, targets, fit(arm, seed, inputs, target))
            print(
                seed,
                arm,
                {k: v["counts"]["exact"] for k, v in trial[arm].items()},
                flush=True,
            )
        record["runs"].append(trial)
        # Same training samples and optimizer as the plain GRU. Predict the
        # currently visible requested target with extra supervision, not time.
        gate = fit("gru", seed, inputs, visibility_labels(inputs[0]))
        record["explicit_clock"]["runs"].append(
            {"seed": seed, "suites": explicit_assess(gate, suites | stress, retained)}
        )
    return record


if __name__ == "__main__":
    result = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )
