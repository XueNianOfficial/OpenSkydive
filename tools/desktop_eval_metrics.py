"""Desktop metrics and paired component bootstrap. No model, image parser or Torch needed."""
from __future__ import annotations

import numpy as np

from tools.desktop_eval_data import NCLASS, UNIT
from tools.desktop_eval_protocol import BOOT_SEED, CLASSES, DRAWS, GRID, HOT, SHAPE, check

ACTION_NAMES = ("accuracy", "balanced_accuracy", "macro_f1", "mae_xy",
                "hit05", "hit10", "joint05", "joint10")
MOTION_NAMES = ("mae", "active_mae", "active_top34")
NAMES = {"agentnet": ACTION_NAMES, "video": MOTION_NAMES}


def ratio(a, b):
    out = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan)
    return np.divide(a, b, out=out, where=b > 0)


def number(x):
    return float(x) if np.isfinite(x) else None


def action_rows(ref, action, point):
    n = len(ref["label"])
    check(action.shape == (n,) and point.shape == (n, 2), "prediction shape")
    check(np.issubdtype(action.dtype, np.integer) and (action >= 0).all()
          and (action < NCLASS).all(), "invalid action")
    check(np.isfinite(point).all() and point.min() >= 0 and point.max() <= 1, "invalid point")
    y = ref["label"]
    valid = ref["valid"].astype(bool)
    delta = np.abs(point.astype(np.float64) - ref["point"])
    error = delta.mean(1)
    distance = np.sqrt((delta ** 2).sum(1))
    correct = action == y
    h5 = valid & (distance <= .05)
    h10 = valid & (distance <= .10)
    gt, pred = np.eye(NCLASS)[y], np.eye(NCLASS)[action]
    return np.column_stack((np.ones(n), valid, correct, valid * error, h5, h10,
                            h5 & correct, h10 & correct, gt, pred, gt * pred))


def action_metrics(totals):
    gt, pred, both = np.split(totals[..., 8:], 3, axis=-1)
    n = (gt > 0).sum(-1)
    recall = ratio(np.nansum(ratio(both, gt), -1), n)
    f1 = ratio(np.nansum(np.where(gt > 0, ratio(2 * both, gt + pred), 0.), -1), n)
    head = np.stack((ratio(totals[..., 2], totals[..., 0]), recall, f1), -1)
    return np.concatenate((head, ratio(totals[..., 3:8], totals[..., 1:2])), -1)


def peak_credit(actual, predicted, k=HOT):
    """Top-k membership, exchangeable tie breaking on both scores and labels."""
    x, y = actual.reshape(len(actual), -1), predicted.reshape(len(predicted), -1)
    border = np.partition(x, -k, axis=1)[:, -k, None]
    strict, tied = x > border, x == border
    remaining = (k - strict.sum(1)) / tied.sum(1)
    credit = strict + tied * remaining[:, None]
    peaks = y == y.max(axis=1, keepdims=True)
    return (credit * peaks).sum(1) / peaks.sum(1)


def video_rows(ref, pred):
    target = ref["target_sum"]
    check(pred.shape == target.shape == (len(target), *GRID), "motion grid shape")
    check(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1, "invalid change")
    active = target.sum((1, 2), dtype=np.int64) >= 2 * np.prod(SHAPE)
    mae = np.abs(pred.astype(np.float64) - target / UNIT).mean((1, 2))
    localization = peak_credit(target, pred)
    return np.column_stack((np.ones(len(target)), active, mae, active * mae,
                            active * localization))


def video_metrics(totals):
    return np.stack((ratio(totals[..., 2], totals[..., 0]),
                     ratio(totals[..., 3], totals[..., 1]),
                     ratio(totals[..., 4], totals[..., 1])), axis=-1)


METRICS = {"agentnet": action_metrics, "video": video_metrics}


def describe(kind, values):
    totals = values.sum(0)
    scores = METRICS[kind](totals)
    return dict(n=int(totals[0]), eligible=int(totals[1]),
                **{k: number(x) for k, x in zip(NAMES[kind], scores, strict=True)})


def action_slices(ref):
    has = ref["has_prefix"]
    unknown = ref["unknown"]
    valid = ref["instruction"]
    yield "previous", ref["has_previous"]
    yield "no_previous", ~ref["has_previous"]
    yield "empty_history", ~has
    yield "known_history", has & ~unknown
    yield "unknown_history", unknown
    yield "prior_point", ref["prior_point"]
    yield "no_prior_point", ~ref["prior_point"]
    yield "prior_action", ref["prior_action"]
    yield "no_prior_action", ~ref["prior_action"]
    yield "visible", valid
    yield "masked", ~valid
    yield "visible_unseen_prefix", valid & ~ref["prefix_collision"]
    yield "visible_train_prefix", valid & ref["prefix_collision"]
    for name in np.unique(ref["os"]):
        yield "os/" + name, ref["os"] == name
    for j, name in enumerate(CLASSES):
        yield "class/" + name, ref["label"] == j


def video_slices(ref):
    for key in ("past_ms", "future_ms"):
        yield key + "/short", ref[key] < 750
        yield key + "/long", ref[key] >= 750
    yield "previous_static", ref["last_sum"].sum((1, 2)) < 2 * np.prod(SHAPE)
    for app in np.unique(ref["app"]):
        yield "app/" + app, ref["app"] == app


def group_totals(n, inverse, values):
    out = np.zeros((n, values.shape[1]), dtype=np.float64)
    np.add.at(out, inverse, values)
    return out


def unweighted(kind, totals):
    scores = METRICS[kind](totals)
    present = np.isfinite(scores)
    out = ratio(np.nansum(scores, 0), present.sum(0))
    return {name: dict(n=int(mask.sum()), mean=number(value)) for name, mask, value
            in zip(NAMES[kind], present.T, out, strict=True)}


def detail(kind, ref, values, mask, actions=None):
    result = dict(all=describe(kind, values[mask]))
    sources, inverse = np.unique(ref["source"][mask], return_inverse=True)
    totals = group_totals(len(sources), inverse, values[mask])
    result["source_macro"] = unweighted(kind, totals)
    if kind == "agentnet":
        check(actions is not None, "missing labels for confusion")
        c = np.zeros((NCLASS, NCLASS), dtype=np.int64)
        np.add.at(c, (ref["label"][mask], actions[mask]), 1)
        result["confusion"] = c.tolist()
        slices = action_slices(ref)
    else:
        per_recording, by_app = {}, {}
        for s in sources:
            members = ref["source"] == s
            check(len(np.unique(ref["app"][members])) == 1, "source with mixed applications")
            app = str(ref["app"][members][0])
            by_app.setdefault(app, []).append(int(s))
            per_recording[str(s)] = dict(app=app, **describe(kind, values[mask & members]))
        result["recordings"] = per_recording
        result["app_recording_macro"] = {
            app: unweighted(kind, totals[np.isin(sources, members)]) for app, members in by_app.items()
        }
        slices = video_slices(ref)
    result["slices"] = {name: describe(kind, values[mask & which]) for name, which in slices}
    return result


class Cluster:
    """Synchronized component draws for every condition and both fixed training repeats."""

    def __init__(self, kind, groups, draws=DRAWS):
        self.kind = kind
        self.ids, self.inverse = np.unique(groups, return_inverse=True)
        n = len(self.ids)
        check(n > 1, "insufficient independent components")
        rng = np.random.default_rng(BOOT_SEED)
        self.weights = np.empty((draws + 1, n), dtype=np.float64)
        self.weights[0] = 1.
        for j in range(1, draws + 1):
            self.weights[j] = np.bincount(rng.integers(n, size=n), minlength=n)

    def score(self, values):
        check(len(values) == len(self.inverse), "incomplete paired sample")
        totals = group_totals(len(self.ids), self.inverse, values)
        return METRICS[self.kind](self.weights @ totals)


def intervals(kind, draws):
    result = {}
    for name, x in zip(NAMES[kind], draws.T, strict=True):
        valid = x[1:][np.isfinite(x[1:])]
        lo, hi = (np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None))
        result[name] = dict(estimate=number(x[0]), lower=None if lo is None else float(lo),
                            upper=None if hi is None else float(hi), usable=len(valid))
    return result
