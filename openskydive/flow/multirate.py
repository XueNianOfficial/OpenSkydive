"""CPU experiment on a two-rate recurrent policy with deferred or immediate events."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[2] / "artifacts" / "flow" / "multirate.json"
TRAIN_MODES = ("single", "periodic", "wake")
MODES = (*TRAIN_MODES, "events")
STRIDE = 8
TRAIN_SEEDS = (5191, 5192, 5193)
TEST_SEED = 84517
TRAIN_PAIRS = 768
TEST_PAIRS = 32
UPDATES = 600
BATCH = 48


def episodes(rng, pairs, length):
    """Two histories differ only in their first focus cue. Labels stay separate."""
    if length not in (56, 64, 96, 128):
        raise ValueError("unsupported episode length")
    n = 2 * pairs
    x = np.zeros((n, length, 12), dtype=np.float32)
    y = np.zeros((n, length), np.int64)
    eye = np.eye(4, dtype=np.float32)
    for i in range(pairs):
        a = 2 * i
        arrivals = (
            0,
            rng.integers(8, 16),
            rng.integers(length // 2 - 4, length // 2 + 4),
            rng.integers(length - 16, length - 8),
        )
        # Leave room for the periodic scheduler to consume each pulse.
        visible = rng.random((length, 4)) < 0.72
        visible[list(arrivals)] = True
        focus = rng.integers(4, size=length)
        left, right, temp, new = rng.permutation(4)
        focus[arrivals[1]] = temp
        focus[arrivals[2]] = new
        for j, home in enumerate((left, right)):
            focus[0] = home
            x[a + j, :, :4] = visible
            x[a + j, :, 4:8] = eye[focus]
            x[a + j, list(arrivals), 8:] = eye
            for k, target in enumerate((home, temp, new, home)):
                end = arrivals[k + 1] if k < 3 else length
                span = slice(arrivals[k], end)
                y[a + j, span] = visible[span, target] * (target + 1)
    return x, y


def schedule(x, mode):
    """Pack update times for training. A periodic tick drains the pending pulse."""
    if mode not in MODES:
        raise ValueError(mode)
    batch, length = x.shape[:2]
    signals = x[:, :, 8:]
    pulse = signals.any(-1)
    # Only a bind, interruption, or revision needs the current focus.
    bind = signals[:, :, :3].any(-1)
    inputs = np.concatenate((x[:, :, 4:8] * bind[:, :, None], signals), axis=-1)
    tick = np.arange(length) % STRIDE == 0
    awake = np.broadcast_to(tick, pulse.shape).copy()
    if mode == "single":
        awake[:] = True
    elif mode == "wake":
        awake |= pulse
    elif mode == "events":
        awake = pulse.copy()
        awake[:, 0] = True
    else:
        # Shift forward only. Do not flush a partial final period.
        i, t = np.nonzero(pulse)
        due = (t + STRIDE - 1) // STRIDE * STRIDE
        keep = due < length
        if len(set(zip(i, due))) != len(i):
            raise ValueError("more than one pending event")
        queued = np.zeros_like(inputs)
        queued[i[keep], due[keep]] = inputs[i[keep], t[keep]]
        inputs = queued
    index = awake.cumsum(1) - 1
    values = np.zeros((batch, int(index.max()) + 1, 8), dtype=np.float32)
    b, t = np.nonzero(awake)
    values[b, index[b, t]] = inputs[b, t]
    return torch.from_numpy(values), torch.from_numpy(index)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.slow = nn.GRU(8, 40, batch_first=True)
        self.project = nn.Linear(40, 8)
        self.fast = nn.GRU(12, 16, batch_first=True)
        self.head = nn.Linear(16, 5)

    def forward(self, visible, slow_input, index):
        slow, _ = self.slow(slow_input)
        active = self.project(slow).gather(1, index.unsqueeze(-1).expand(-1, -1, 8))
        h, _ = self.fast(torch.cat((visible, active), -1))
        return self.head(h)


class Stream:
    """One bounded, single-slot input queue. No task labels or known length."""

    def __init__(self, net, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.net, self.mode = net, mode
        self.pending = self.slow = self.fast = None
        self.tick = 0
        self.empty = torch.zeros(1, 1, 8)

    def step(self, obs):
        event = obs[8:]
        pulse = bool(event.any())
        if pulse:
            if self.pending is not None:
                raise ValueError("more than one pending event")
            self.pending = obs[4:].clone().view(1, 1, 8)
            if event[3]:
                self.pending[:, :, :4] = 0
        if (
            self.mode == "single"
            or self.slow is None
            or (self.mode != "events" and self.tick == 0)
            or (self.mode in ("wake", "events") and pulse)
        ):
            value = self.empty if self.pending is None else self.pending
            h, self.slow = self.net.slow(value, self.slow)
            self.active = self.net.project(h)
            self.pending = None
        self.tick = (self.tick + 1) % STRIDE
        x = torch.cat((obs[:4].view(1, 1, 4), self.active), -1)
        h, self.fast = self.net.fast(x, self.fast)
        return self.net.head(h).view(5)


def fit(seed, x, y, modes=TRAIN_MODES):
    torch.manual_seed(seed)
    net = Policy()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.009)
    visible = torch.from_numpy(x[:, :, :4])
    target = torch.from_numpy(y)
    plans = {key: schedule(x, key) for key in modes}
    rng = np.random.default_rng(seed + 100)
    for i in range(UPDATES):
        inputs, index = plans[modes[i % len(modes)]]
        b = rng.integers(len(x), size=BATCH)
        logits = net(visible[b], inputs[b], index[b])
        loss = F.cross_entropy(logits.transpose(1, 2), target[b])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
    return net.eval()


def summarize(x, y, pred):
    hits = pred == y
    result = {
        "trials": len(y),
        "exact": int(hits.all(1).sum()),
        "frames": int(y.size),
        "correct_frames": int(hits.sum()),
    }
    for i, key in enumerate(("bind", "interrupt", "revise", "resume")):
        b, t = np.nonzero(x[:, :, 8 + i])
        now = hits[b, t]
        result[key] = {
            "immediate": int(now.sum()),
            "off_tick_n": int((t % STRIDE != 0).sum()),
            "off_tick_immediate": int(now[t % STRIDE != 0].sum()),
            "after_7": int(hits[b, t + 7].sum()),
        }
        if key == "resume":
            result["both_resume_pairs"] = int(now.reshape(-1, 2).all(1).sum())
    return result


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def codes(matrix):
    return ["".join(row) for row in np.array(list(".ABCD"))[matrix]]


@torch.inference_mode()
def measure(net, x, y, modes=MODES):
    frames = torch.from_numpy(x)
    out = {}
    pred = {m: np.zeros_like(y) for m in modes}
    elapsed = {m: [] for m in modes}
    calls = {m: 0 for m in modes}
    # Warm-up outside both counters and timers.
    for m in modes:
        stream = Stream(net, m)
        for frame in frames[0]:
            stream.step(frame)

    def observed(module, args, result):
        calls[current] += 1

    hook = net.slow.register_forward_hook(observed)
    try:
        for i, row in enumerate(frames):
            for k in range(len(modes)):
                current = modes[(i + k) % len(modes)]
                stream = Stream(net, current)
                output = pred[current]
                for j, frame in enumerate(row):
                    start = perf_counter_ns()
                    decision = int(stream.step(frame).argmax())
                    elapsed[current].append(perf_counter_ns() - start)
                    output[i, j] = decision
    finally:
        hook.remove()
    for mode in modes:
        s, index = schedule(x, mode)
        replay = net(frames[:, :, :4], s, index).argmax(-1).numpy()
        # The batch path and the online queue must agree on every decision.
        if not np.array_equal(pred[mode], replay):
            raise ValueError("online/offline decisions diverged")
        expected = int((index[:, -1] + 1).sum())
        if expected != calls[mode]:
            raise ValueError("slow path count mismatch")
        out[mode] = {
            **summarize(x, y, pred[mode]),
            "slow_calls": calls[mode],
            "cpu_step_us_p50_p95": np.percentile(
                np.array(elapsed[mode]) / 1000, [50, 95]
            )
            .round(3)
            .tolist(),
            "cpu_total_ms": round(sum(elapsed[mode]) / 1e6, 3),
            "outputs": codes(pred[mode]),
        }
    return out


def run():
    torch.set_num_threads(1)
    rng = np.random.default_rng(TEST_SEED)
    tests = {str(n): episodes(rng, TEST_PAIRS, n) for n in (64, 128, 96)}
    result = {
        "test_seed": TEST_SEED,
        "train_pairs": TRAIN_PAIRS,
        "updates": UPDATES,
        "batch": BATCH,
        "stride": STRIDE,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "evaluation": {
            k: {"observations_sha256": digest(x), "truth": codes(y)}
            for k, (x, y) in tests.items()
        },
        "runs": [],
    }
    for seed in TRAIN_SEEDS:
        x, y = episodes(np.random.default_rng(seed), TRAIN_PAIRS, 56)
        net = fit(seed, x, y)
        specialized = fit(seed, x, y, ("events",))
        trial = {"seed": seed, "train_sha256": digest(x), "suites": {}}
        for name, (tx, ty) in tests.items():
            outputs = measure(net, tx, ty)
            outputs["events_trained"] = measure(specialized, tx, ty, ("events",))[
                "events"
            ]
            trial["suites"][name] = outputs
            print(
                seed,
                name,
                {
                    k: (v["exact"], v["resume"]["immediate"], v["slow_calls"])
                    for k, v in outputs.items()
                },
                flush=True,
            )
        result["runs"].append(trial)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    target = parser.parse_args(argv).output
    data = run()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
