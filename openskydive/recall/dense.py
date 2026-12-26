"""Stress repeated bookmark replacements on resampled, verified Relay browser evidence.

Each recorded transaction has a separate clock. Validation happens inside its
original run. Only predictions and command events cross into the new episode.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from ..relay import APPS
from ..relay import OUT as RELAY
from . import COMMANDS, OUT, WAIT, Session, load_reader, vector
from .delta import DeltaPolicy
from .evaluate import models, readonly_stream
from .receipt_probe import load_policy
from .repeat import EXTRA_SEEDS, load_repeat
from .train import bank, digest, targets
from .verified import Rejected, Ticket, validate

ARCHIVE = (
    Path(__file__).resolve().parents[2] / "research" / "recall" / "receipt-probe.json"
)
ALPHABET = APPS + "-"
SEEDS = (30601, 30602)
CYCLES = 48
PAIRS = 32


@dataclass
class Evidence:
    run: str
    goal: int
    scores: torch.Tensor
    write: bool
    valid: bool


def evidence(report, gate):
    pool = {}
    for t in report["trials"]:
        j = t["trace"]
        action = j["actions"][0]
        if not action["checks"]:
            raise ValueError("missing save observation")
        check = action["checks"][-1]
        last = next(r for r in j["readings"] if r["seq"] == check["seq"])
        scores = torch.tensor(last["scores"])
        # Deliver at the end of the recorded transaction, including any intervening user revision.
        now = j["reads"][-1]["start"]
        try:
            verified = validate(j, Ticket(j["run"], 1, 0, action["goal"]), now)
            write = gate(verified).argmax().item() == 1
        except Rejected:
            write = False
        # Evaluation labels only. Never pass these to the policy.
        valid = t["intact"] and t["condition"] != "supersede"
        record = Evidence(j["run"], APPS.index(action["goal"]), scores, write, valid)
        pool.setdefault(t["condition"], []).append(record)
    if set(pool) != {"clean", "delay", "supersede", "refuse", "corrupt"}:
        raise ValueError("missing or extra conditions")
    reference = None
    for condition, group in pool.items():
        group.sort(key=lambda r: r.run)
        suffix = "-" + condition
        if any(not item.run.endswith(suffix) for item in group):
            raise ValueError("run and condition disagree")
        keys = [(item.run.removesuffix(suffix), item.goal) for item in group]
        if len({layout for layout, _ in keys}) != len(keys):
            raise ValueError("duplicate layout")
        if reference is not None and keys != reference:
            raise ValueError("layout and goal must be paired across conditions")
        reference = keys
    return pool


def generate(pool, features, seed, mixed, n=PAIRS, cycles=CYCLES):
    """Paired histories differ only in the first backup image. No later backup write."""
    rng = np.random.default_rng(seed)
    length = 3 + 5 * cycles
    if not 1 <= cycles or length > 256:
        raise ValueError("cycle count exceeds the session contract")
    window = rng.integers(WAIT, size=(n, length)).repeat(2, axis=0)
    # Independently permute the roles' initial values to avoid predictable offsets.
    for i in range(n):
        work, a, b = rng.choice(WAIT, 3, replace=False)
        window[2 * i : 2 * i + 2, 0] = work
        window[2 * i : 2 * i + 2, 1] = (a, b)
    layouts = (np.arange(n) % len(features)).repeat(2)
    scores = features[layouts[:, None], window]
    events = np.zeros_like(window)
    events[:, :3] = [1, 2, 3]
    expected = events.copy()
    history = [[] for _ in range(n)]
    valid_order = ("clean", "delay")
    invalid_order = ("refuse", "supersede", "corrupt")
    for i in range(cycles):
        # Use the same write schedule across the batch, not the same target.
        condition = (
            invalid_order[(i // 2) % 3]
            if mixed and i % 2
            else valid_order[(i // 2 if mixed else i) % 2]
        )
        t = 3 + 5 * i
        role = rng.integers(0, 2, size=n).repeat(2)
        events[:, t] = 5
        events[:, t + 2] = 3 + role
        events[:, t + 3] = 6
        events[:, t + 4] = 4 - role
        expected[:, t : t + 5] = events[:, t : t + 5]
        for p in range(n):
            r = 2 * p
            choices = [
                e
                for e in pool[condition]
                if e.goal not in window[r : r + 2, 1]
                and e.goal != window[r, 0]
                and (not history[p] or e.goal != window[r, t - 4])
            ]
            if not choices:
                raise ValueError("too few distinct save targets for this pair")
            item = choices[rng.integers(len(choices))]
            history[p].append(item.run)
            window[r : r + 2, t + 1] = item.goal
            scores[r : r + 2, t + 1] = item.scores
            events[r : r + 2, t + 1] = int(item.write)
            expected[r : r + 2, t + 1] = int(item.valid)
    return (
        scores,
        torch.from_numpy(events),
        torch.from_numpy(targets(window, expected)),
        history,
        torch.from_numpy(expected[:, 4::5]).bool(),
    )


def state_bytes(state):
    if state is None:
        return 0
    if isinstance(state, torch.Tensor):
        return state.element_size() * state.numel()
    return sum(state_bytes(i) for i in state)


def strings(tensor):
    return ["".join(ALPHABET[i] for i in seq) for seq in tensor.tolist()]


def measure(prediction, truth, events, valid):
    """Each cycle resumes one role, then asks for the other. Both are scored."""
    follow = events[:, 5::5] == 3
    a, b = prediction[:, 6::5], prediction[:, 7::5]
    y, z = truth[:, 6::5], truth[:, 7::5]
    wp, bp = torch.where(follow, a, b), torch.where(follow, b, a)
    wy, by = torch.where(follow, y, z), torch.where(follow, z, y)
    work = wp == wy
    backup = bp == by
    paused = (
        (prediction[:, 3::5] == WAIT)
        & (prediction[:, 4::5] == WAIT)
        & (prediction[:, 5::5] == WAIT)
    )
    previous = torch.cat((truth[:, 2:3], wy[:, :-1]), dim=1)
    changed = wy != previous
    stale = (wp == previous) & changed
    return {
        "work": int(work.sum()),
        "invalid": int((~valid).sum()),
        "preserved": int((work & ~valid).sum()),
        "backup": int(backup.sum()),
        "last_work": int(work[:, -1].sum()),
        "last_backup": int(backup[:, -1].sum()),
        "both_twins_last_backup": int(backup[:, -1].reshape(-1, 2).all(1).sum()),
        "changed": int(changed.sum()),
        "stale": int(stale.sum()),
        "paused": int(paused.sum()),
        "full": int((prediction == truth).all(1).sum()),
    }


def profile(net, scores, events, pred):
    """Check single-session equivalence while timing one full trajectory."""
    session = Session(net, readonly_idle=True)
    times = []
    outputs = []
    for s, e in zip(scores[0], events[0], strict=True):
        msg = COMMANDS[int(e)]
        start = perf_counter_ns()
        proposal = session.advance(s, msg).argmax().item()
        times.append((perf_counter_ns() - start) / 1e6)
        outputs.append(proposal)
    if outputs != pred[0].tolist():
        raise ValueError("batched and streaming decisions differ")
    return {
        "state_bytes": state_bytes(session.state),
        "step_ms_p50_p95": [
            round(v, 4) for v in np.percentile(times, [50, 95]).tolist()
        ],
    }


def load_nets():
    meta, nets = models()
    nets.pop("hybrid_readonly")
    for kind in ("additive", "delta"):
        spec = json.loads((OUT / f"{kind}.json").read_text(encoding="utf8"))
        path = OUT / f"{kind}.pt"
        if digest(path) != spec["sha256"] or any(
            spec[k] != meta[k] for k in ("reader", "seed", "steps")
        ):
            raise ValueError("training conditions do not match")
        net = DeltaPolicy(erase=kind == "delta")
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        nets[kind] = net.eval()
        meta["variants"][kind] = spec
    return meta, nets


def predict(net, x):
    """Group only by observed events. A gate rejection must not affect other sessions."""
    patterns, groups = torch.unique(x[:, :, WAIT].bool(), dim=0, return_inverse=True)
    pred = torch.empty(x.shape[:2], dtype=torch.long, device=x.device)
    for i in range(len(patterns)):
        idx = groups == i
        pred[idx] = readonly_stream(net, x[idx]).argmax(-1)
    return pred


@torch.inference_mode()
def run(reader, archive=ARCHIVE, *, repeat=False):
    torch.set_num_threads(1)
    meta, nets = load_nets()
    report = json.loads(archive.read_text(encoding="utf8"))
    if (
        digest(reader) != meta["reader"]
        or digest(OUT / "gate.pt") != report["weights"]["gate"]
        or meta["reader"] != report["weights"]["reader"]
    ):
        raise ValueError(
            "reader or gate mismatch; use --archive with a matching receipt_probe run"
        )
    pool = evidence(report, load_policy()[1])
    features = bank(load_reader(reader), 126000, 12)
    output = {
        "train": meta,
        "pairs": PAIRS,
        "cycles": CYCLES,
        "archive": digest(archive),
        "replicates": {},
        "conditions": {},
    }
    repeats = {}
    if repeat:
        for extra in EXTRA_SEEDS:
            spec, repeats[extra] = load_repeat(extra, meta["reader"], meta["steps"])
            output["replicates"][str(extra)] = {"train": spec, "conditions": {}}
    for seed in SEEDS:
        for mixed in (False, True):
            scores, events, truth, history, valid = generate(
                pool, features, seed, mixed
            )
            x = vector(scores, events)
            label = f"{seed}-" + ("mixed" if mixed else "valid")
            group = {
                "commands": ["".join(map(str, e)) for e in events.tolist()],
                "expected": strings(truth),
                "receipts": history,
                "results": {},
            }
            for kind, net in nets.items():
                pred = predict(net, x)
                result = measure(pred, truth, events, valid)
                print(label, kind, result["full"], flush=True)
                result.update(profile(net, scores, events, pred))
                result["proposals"] = strings(pred)
                group["results"][kind] = result
            output["conditions"][label] = group
            for extra, networks in repeats.items():
                results = {}
                for kind, net in networks.items():
                    pred = predict(net, x)
                    result = measure(pred, truth, events, valid)
                    result["proposals"] = strings(pred)
                    results[kind] = result
                output["replicates"][str(extra)]["conditions"][label] = results
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument(
        "--repeat", action="store_true", help="also evaluate the repeat fits"
    )
    args = p.parse_args()
    (OUT / "dense.json").write_text(
        json.dumps(run(args.reader, args.archive, repeat=args.repeat), indent=2) + "\n",
        encoding="utf8",
    )
