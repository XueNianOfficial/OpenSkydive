"""Independent NumPy input packing. Operates on sanitized JSON records only.

The prediction interface exposes exactly six arrays. Labels and temporal targets
are computed separately. No text strings or images are emitted in evidence.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from tools.desktop_eval_protocol import (
    AGENT, BATCH, CLASSES, COORDINATE, GRID, SHAPE, VIDEO, check,
)

COMMITMENT = "64340a6761d48ffd443ff9287855cfc05b879efd9461e2617f941bbed4f5eba2"
H, W, C = SHAPE
UNIT = 16 * 16 * C * 255
NCLASS = len(CLASSES)
HEX = re.compile("[a-f0-9]{64}")
SOURCE = {"agentnet": "trajectory", "video": "video"}


def rows(path):
    """Never interpret a record as code, a file name or an instruction to the host."""
    with Path(path).open("rb") as f:
        while line := f.readline(32769):
            check(len(line) <= 32768, "oversized sanitized row")
            x = json.loads(line)
            check(isinstance(x, dict), "bad row")
            yield x


def identity(values):
    ids = {}
    return np.asarray([ids.setdefault(k, len(ids)) for k in values], dtype=np.int32)


def visible(text):
    return text.encode("utf-8")[:256].decode("utf-8", "ignore").encode("utf-8")


def text_ids(texts):
    result = np.zeros((len(texts), 256), dtype=np.int64)
    for i, text in enumerate(texts):
        b = visible(text)
        result[i, :len(b)] = np.frombuffer(b, np.uint8).astype(np.int64) + 1
    return result


def history_ids(histories):
    data = np.zeros((len(histories), 8, 4), dtype=np.float32)
    for i, seq in enumerate(histories):
        check(len(seq) <= 8, "unbounded action prefix")
        for j, event in enumerate(seq, 8 - len(seq)):
            action = event["action"]
            if action == "unknown":
                continue
            data[i, j, 0] = CLASSES.index(action) + 1
            if event["xy_valid"]:
                check(action in COORDINATE, "non-spatial history point")
                data[i, j, 1:] = (*event["xy"], 1.)
    return data


def permute_text(ids):
    """A single deterministic derangement across distinct visible prompts."""
    buckets = {}
    for i, row in enumerate(ids):
        if row.any():
            key = row.astype("<i8", copy=False).tobytes()
            buckets.setdefault(key, []).append(i)
    keys = sorted(buckets, key=lambda k: hashlib.sha256(b"desktop/shuffle/v1/" + k).digest())
    check(len(keys) > 1, "need two distinct visible prompts")
    result = ids.copy()
    for i, key in enumerate(keys):
        result[buckets[key]] = ids[buckets[keys[(i + 1) % len(keys)]][0]]
    return result


def valid_pairs(batch, kind):
    """Check past pointers on a partition that retains global matrix indices."""
    previous = None
    ended = set()
    for row in batch:
        key = SOURCE[kind]
        if previous:
            check(previous["index"] < row["index"], "non-increasing global frame index")
        if previous and previous[key] == row[key]:
            check(previous["group"] == row["group"] and row["step"] > previous["step"]
                  and previous["split"] == row["split"], "source chronology")
            immediate = row["step"] == previous["step"] + 1
            if kind == "video":
                check(immediate and row["pts_s"] > previous["pts_s"], "missing video frame")
        else:
            check(row[key] not in ended, "source split into multiple blocks")
            ended.add(row[key])
            immediate = False
        check(row["previous_index"] == (previous["index"] if immediate else -1), "past pointer")
        if immediate:
            check(row["index"] == previous["index"] + 1, "broken source continuity")
        previous = row


def agent_inputs(batch):
    valid_pairs(batch, "agentnet")
    tokens = text_ids([row["instruction"] for row in batch])
    return dict(index=np.array([row["index"] for row in batch]),
                prior=np.array([row["previous_index"] for row in batch]),
                tokens=tokens, shuffle=permute_text(tokens),
                history=history_ids([row["history"] for row in batch]))


def video_triples(batch):
    valid_pairs(batch, "video")
    return [i for i in range(1, len(batch) - 1)
            if batch[i]["previous_index"] >= 0 and batch[i + 1]["previous_index"] >= 0]


def video_inputs(batch):
    eligible = video_triples(batch)
    return dict(index=np.array([batch[i]["index"] for i in eligible]),
                prior=np.array([batch[i - 1]["index"] for i in eligible]),
                dt=np.array([(batch[i]["pts_s"] - batch[i - 1]["pts_s"]) * 1000
                             for i in eligible], dtype=np.float32))


def observation(frames, x, which, mode):
    """The only boundary crossed by an offline policy, returning independent arrays."""
    i, j = x["index"][which], x["prior"][which]
    rgb = np.array(frames[i], copy=True)
    previous = np.zeros_like(rgb)
    valid = j >= 0
    previous[valid] = frames[j[valid]]
    if "tokens" in x:
        check(mode in AGENT, "unknown AgentNet intervention")
        tokens = x["shuffle" if mode == "shuffle" else "tokens"][which].copy()
        history = x["history"][which].copy()
        dt = np.zeros(len(i), dtype=np.float32)
        if mode == "black":
            rgb.fill(0)
            previous.fill(0)
        elif mode == "no_history":
            history.fill(0)
        elif mode == "no_previous":
            previous.fill(0)
            valid.fill(False)
        elif mode == "stale":
            rgb[valid] = previous[valid]
    else:
        check(mode in VIDEO and valid.all(), "invalid video observation")
        tokens = np.zeros((len(i), 256), dtype=np.int64)
        history = np.zeros((len(i), 8, 4), dtype=np.float32)
        dt = x["dt"][which].copy()
        if mode == "swap":
            rgb, previous = previous, rgb
        elif mode == "copy_current":
            previous[:] = rgb
        elif mode == "fixed_dt":
            dt.fill(1000)
    return rgb, tokens, history, previous, valid, dt


def change_sums(a, b):
    check(a.shape == b.shape and a.shape[1:] == SHAPE and a.dtype == b.dtype == np.uint8,
          "bad change target")
    diff = np.abs(np.subtract(a, b, dtype=np.int16))
    return diff.reshape(-1, GRID[0], 16, GRID[1], 16, 3).sum((2, 4, 5), dtype=np.int32)


def video_maps(batch, frames):
    """Offline target computation only. Exact integer sums avoid boundary rounding."""
    idx = np.asarray([batch[i]["index"] for i in video_triples(batch)], dtype=np.int64)
    before = np.empty((len(idx), *GRID), np.int32)
    after = np.empty_like(before)
    for start in range(0, len(idx), BATCH):
        s = slice(start, start + BATCH)
        current = frames[idx[s]]
        before[s] = change_sums(frames[idx[s] - 1], current)
        after[s] = change_sums(current, frames[idx[s] + 1])
    return before, after


def video_reference(batch, frames, training, biggest):
    key = video_triples(batch)
    prev, truth = video_maps(batch, frames)
    _, train_truth = video_maps(training, frames)
    keep = np.array([training[i]["group"] != biggest for i in video_triples(training)])
    check(len(truth) == len(key) and keep.any(), "insufficient video reference")
    return dict(
        index=np.array([batch[i]["index"] for i in key]), target_sum=truth, last_sum=prev,
        train_mean=train_truth.mean(0) / UNIT, smaller_train_mean=train_truth[keep].mean(0) / UNIT,
        group=identity([batch[i]["group"] for i in key]),
        source=identity([batch[i]["video"] for i in key]),
        app=np.asarray([batch[i]["app"] for i in key], dtype="<U12"),
        past_ms=np.array([(batch[i]["pts_s"] - batch[i-1]["pts_s"]) * 1000 for i in key]),
        future_ms=np.array([(batch[i+1]["pts_s"] - batch[i]["pts_s"]) * 1000 for i in key]),
    )


def train_prior(training):
    labels = np.zeros(NCLASS, np.int64)
    histogram = np.zeros((28, 48), np.int64)
    transition = np.zeros((NCLASS, NCLASS), np.int64)
    for r in training:
        y = CLASSES.index(r["action"])
        labels[y] += 1
        if r["xy_valid"]:
            x, v = r["xy"]
            histogram[min(27, int(28 * v)), min(47, int(48 * x))] += 1
        if r["history"]:
            last = r["history"][-1]["action"]
            if last in CLASSES:
                transition[CLASSES.index(last), y] += 1
    check(labels.sum() and histogram.sum(), "empty action reference")
    j, i = np.unravel_index(histogram.argmax(), histogram.shape)
    majority = labels.argmax()
    hot = np.array([(i + .5) / 48, (j + .5) / 28])
    mapping = np.where(transition.sum(1) > 0, transition.argmax(1), majority)
    return majority, hot, mapping


def action_reference(batch, training, biggest):
    x = agent_inputs(batch)
    previous = x["history"][:, -1, 0].astype(np.int64) - 1
    known = previous >= 0
    available = x["history"][:, :, 3].astype(bool)
    recency = 7 - available[:, ::-1].argmax(1)
    last = x["history"][np.arange(len(batch)), recency, 1:3]
    out = dict(
        index=x["index"], label=np.array([CLASSES.index(r["action"]) for r in batch]),
        point=np.array([r["xy"] for r in batch], np.float64),
        valid=np.array([r["xy_valid"] for r in batch]),
        has_previous=x["prior"] >= 0, instruction=x["tokens"].any(1),
        prior_point=available.any(1), prior_action=known,
        unknown=np.array([any(t["action"] == "unknown" for t in r["history"]) for r in batch]),
        has_prefix=np.array([bool(r["history"]) for r in batch]),
        os=np.array([r["os"] for r in batch], dtype="<U12"),
        source=identity([r["trajectory"] for r in batch]),
        group=identity([r["group"] for r in batch]),
    )
    for prefix, data in (("", training), ("smaller_", (r for r in training if r["group"] != biggest))):
        majority, hot, mapping = train_prior(data)
        out[prefix + "majority"] = np.full(len(batch), majority)
        out[prefix + "hot"] = np.broadcast_to(hot, (len(batch), 2)).copy()
        out[prefix + "repeat"] = np.where(known, previous, majority)
        out[prefix + "transition"] = np.where(known, mapping[previous], majority)
        out[prefix + "continue"] = np.where(available.any(1)[:, None], last, hot)
    return out


def action_baselines(ref):
    for prefix in ("", "smaller_"):
        majority, hot = ref[prefix + "majority"], ref[prefix + "hot"]
        prior = ref[prefix + "continue"]
        yield prefix + "majority_center", majority, np.full_like(hot, .5)
        yield prefix + "majority_hot", majority, hot
        yield prefix + "majority_prior_point", majority, prior
        yield prefix + "repeat_prior_point", ref[prefix + "repeat"], prior
        yield prefix + "transition_prior_point", ref[prefix + "transition"], prior


def video_baselines(ref):
    prev = ref["last_sum"]
    yield "zero", np.zeros_like(prev, dtype=np.float64)
    yield "repeat_change", prev / UNIT
    for prefix in ("", "smaller_"):
        yield prefix + "train_mean", np.broadcast_to(ref[prefix + "train_mean"], prev.shape)
