"""Held-out paired resume tasks and scoring, independent of the policy."""

import numpy as np

from . import multirate_control as control

PAIRS = 32
LENGTH = 128
SEEDS = {
    "twice": control.STRESS_SEED,
    "revisions": 85351,
    "serial": 85352,
    "dense": 85353,
    "nested2": 85354,
    "nested3": 85355,
    "occluded": 85356,
}


def _program(name, rng):
    # + suspends the active target, * replaces it, - restores the caller.
    def revisions():
        return "*" * int(rng.integers(1, 4))

    if name == "revisions":
        return "+" + "*" * int(rng.integers(4, 8)) + "-"
    if name in ("serial", "occluded"):
        return "".join("+" + revisions() + "-" for _ in range(rng.integers(2, 5)))
    if name == "dense":
        return "+**-+*-+***-"
    depth = {"nested2": 2, "nested3": 3}[name]
    # The inner task revises its own target. The restored caller may also
    # revise before returning, so the most recent focus cannot stand in for it.
    result = "+" + revisions() + "-"
    for _ in range(depth - 1):
        result = "+" + revisions() + result + revisions() + "-"
    return result


def _targets(row):
    """Offline labels only. Never write a target into the observation stream."""
    saved = []
    if not row[0, 8]:
        raise ValueError("missing initial binding")
    active = int(row[0, 4:8].argmax())
    y = np.zeros(len(row), dtype=np.int64)
    for t, frame in enumerate(row):
        if frame[9]:
            saved.append(active)
        if frame[8:11].any():
            active = int(frame[4:8].argmax())
        if frame[11]:
            active = saved.pop()
        if frame[active]:
            y[t] = 1 + active
    if saved:
        raise ValueError("unfinished temporary task")
    return y


def _generate(name, seed):
    rng = np.random.default_rng(seed)
    eye = np.eye(4, dtype=np.float32)
    x = np.zeros((2 * PAIRS, LENGTH, 12), dtype=np.float32)
    for i in range(0, len(x), 2):
        program = _program(name, rng)
        if name == "dense":
            times = rng.integers(12, 100) + np.arange(len(program))
        else:
            # One jittered pulse per bin, leaving at least four frames per
            # state. No input tells the policy when the next pulse will arrive.
            edges = np.linspace(8, 121, len(program) + 1, dtype=int)
            times = rng.integers(edges[:-1], edges[1:] - 3)
        row = x[i]
        row[:, :4] = rng.random((LENGTH, 4)) < 0.72
        row[:, 4:8] = eye[rng.integers(4, size=LENGTH)]
        row[0, :4] = 1
        row[0, 8] = 1
        left, right, a, b = rng.permutation(4)
        # Temporary tasks use two other objects. The same suffix is shared
        # by both bindings, including all distractor focus cues at returns.
        temporary = []
        for event, t in zip(program, times, strict=True):
            row[t, :4] = 1
            row[t, 9 + "+*-".index(event)] = 1
            if event == "-":
                temporary.pop()
                if name == "occluded":
                    row[t : t + 3, :4] = 0
                    row[t + 3, :4] = 1
                continue
            if event == "+":
                temporary.append(rng.choice((a, b)))
            else:
                temporary[-1] = b if temporary[-1] == a else a
            row[t, 4:8] = eye[temporary[-1]]
        x[i + 1] = row
        x[i, 0, 4:8] = eye[left]
        x[i + 1, 0, 4:8] = eye[right]
    return x, np.stack([_targets(row) for row in x])


def suites():
    """Each adjacent pair differs only in the first focus, across 128 frames."""
    return {
        name: control.twice(PAIRS) if name == "twice" else _generate(name, seed)
        for name, seed in SEEDS.items()
    }


def score(x, y, pred):
    """Score actual pop times, matching both members by pair and frame.

    paired_resume counts pairs correct at *every* return. The event count
    separately credits each matched pop. First visible excludes the next
    pulse, even when a revision arrives on the very next frame.
    """
    pred = np.asarray(pred)
    if (
        x.ndim != 3
        or x.shape[-1] != 12
        or not len(x)
        or len(x) % 2
        or x.shape[:2] != y.shape
        or y.shape != pred.shape
        or pred.dtype.kind not in "iu"
        or (pred < 0).any()
        or (pred > 4).any()
    ):
        raise ValueError("expected paired inputs with aligned integer actions 0..4")
    if (
        not np.array_equal(x[::2, 1:], x[1::2, 1:])
        or not np.array_equal(x[::2, 0, :4], x[1::2, 0, :4])
        or not np.array_equal(x[::2, 0, 8:], x[1::2, 0, 8:])
        or (x[::2, 0, 4:8] == x[1::2, 0, 4:8]).all(1).any()
    ):
        raise ValueError("unmatched histories")
    resume = x[:, :, 11].astype(bool)
    if not resume.any(1).all():
        raise ValueError("missing resume")
    hit = pred == y
    visible = y != 0
    acting = pred != 0
    paired = hit[::2] & hit[1::2]
    final = y.shape[1] - 1 - resume[:, ::-1].argmax(1)
    final_hit = hit[np.arange(len(x)), final]
    first = np.zeros_like(resume)
    first_hit = np.zeros_like(resume)
    events = x[:, :, 8:].any(-1)
    depth = np.cumsum(x[:, :, 9].astype(int) - x[:, :, 11].astype(int), axis=1)
    for i, start in zip(*np.nonzero(resume), strict=True):
        t = start
        while t < y.shape[1]:
            if visible[i, t]:
                first[i, t] = True
                first_hit[i, start] = hit[i, t]
                break
            t += 1
            if t < y.shape[1] and events[i, t]:
                break
    # Credit a pair only if both sides produced the right action on every
    # first visible sample. A missing opportunity cannot earn pair credit.
    all_first = (first_hit | ~resume).all(1)
    result = {
        "trials": len(x),
        "exact": int(hit.all(1).sum()),
        "frames": int(y.size),
        "correct_frames": int(hit.sum()),
        "pairs": len(x) // 2,
        "paired_exact": int(paired.all(1).sum()),
        "paired_resume": int((paired | ~resume[::2]).all(1).sum()),
        "paired_resume_total": len(x) // 2,
        "paired_resume_events": int((paired & resume[::2]).sum()),
        "paired_resume_events_total": int(resume[::2].sum()),
        "final_resume_correct": int(final_hit.sum()),
        "final_resume_total": len(x),
        "paired_final_resume": int((final_hit[::2] & final_hit[1::2]).sum()),
        "paired_first_visible": int((all_first[::2] & all_first[1::2]).sum()),
        "first_visible_missing": int(resume.sum() - first.sum()),
        "false_actions": int((~visible & acting).sum()),
        "missed_actions": int((visible & ~acting).sum()),
        "wrong_target": int((visible & acting & ~hit).sum()),
        "resume_false_actions": int((resume & ~visible & acting).sum()),
        "resume_missed_actions": int((resume & visible & ~acting).sum()),
        "resume_wrong_target": int((resume & visible & acting & ~hit).sum()),
    }
    for name, mask in {
        "bind": x[:, :, 8].astype(bool),
        "interrupt": x[:, :, 9].astype(bool),
        "revision": x[:, :, 10].astype(bool),
        "resume": resume,
        "resume_root": resume & (depth == 0),
        "resume_nested": resume & (depth > 0),
        "resume_visible": resume & visible,
        "resume_hidden": resume & ~visible,
        "first_visible": first,
        "non_event": ~events,
    }.items():
        result[name + "_correct"] = int((hit & mask).sum())
        result[name + "_total"] = int(mask.sum())
    return result
