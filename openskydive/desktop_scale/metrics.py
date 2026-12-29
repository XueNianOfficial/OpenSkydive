"""Row-paired primary statistic and descriptive diagnostics. No model or file operations."""

from __future__ import annotations

import numpy as np

from openskydive.desktop_data.actions import CLASSES, COORDINATE
from .protocol import (COMPARISONS, DISTANCE, FAR, RESAMPLE_SEED, RESAMPLES, SEEDS, SPLITS,
                       SWAP_SEED, require)

STOP = CLASSES.index("stop")
LOCATIONS = np.array([x in COORDINATE for x in CLASSES])


def swap_indices(part):
    """Seeded, reciprocal, no-replacement swaps of distinct visible instructions across groups."""
    idx = np.arange(len(part))
    candidates = np.flatnonzero(part.tokens[:, 0] != 0)
    pending = np.random.default_rng(SWAP_SEED).permutation(candidates).tolist()
    while pending:
        i = pending.pop()
        for k in range(len(pending)-1, -1, -1):
            j = pending[k]
            if part.groups[i] != part.groups[j] and not np.array_equal(part.tokens[i], part.tokens[j]):
                idx[i], idx[j] = j, i
                pending[k] = pending[-1]
                pending.pop()
                break
    return idx


def slices(part, alternate):
    prior = part.history[..., 3] > 0
    last = prior.shape[1] - 1 - prior[:, ::-1].argmax(1)
    recent = part.history[np.arange(len(part)), last, 1:3]
    far = prior.any(1) & part.point & (np.linalg.norm(part.xy - recent, axis=1) > FAR)
    return {
        "all": np.ones(len(part), dtype=bool), "adjacent": part.prev >= 0,
        "without_adjacent": part.prev < 0, "gap_after_start": (part.prev < 0) & (part.steps > 0),
        "swapped_rows": alternate != np.arange(len(part)), "far_from_last_point": far,
        "no_previous_point": ~prior.any(1), "has_prior_actions": (part.history[..., 0] > 0).any(1),
    }


def ratio(count, total):
    return float(count / total) if total else None


def hits(data, action, xy):
    require(action.shape == (len(data),) and xy.shape == (len(data), 2)
            and np.issubdtype(action.dtype, np.integer)
            and np.all((0 <= action) & (action < len(CLASSES))), "invalid action predictions")
    finite = np.isfinite(xy).all(1)
    require((finite | np.isnan(xy).all(1)).all(), "malformed coordinate")
    diff = xy.astype(np.float64) - data.xy.astype(np.float64)
    hit = data.point & finite & (np.linalg.norm(diff, axis=1) <= DISTANCE)
    emitted = finite & LOCATIONS[action]
    joint = hit & emitted & (action == data.action)
    return hit, emitted, joint


def action_metrics(data, predicted, xy, mask):
    hit, emitted, joint = hits(data, predicted, xy)
    n = len(CLASSES)
    confusion = np.bincount(data.action[mask] * n + predicted[mask], minlength=n*n).reshape(n, n)
    actual, selected, tp = confusion.sum(1), confusion.sum(0), confusion.diagonal()
    supported = actual > 0
    recalls = tp / actual.clip(min=1)
    f1 = 2 * tp / (actual + selected).clip(min=1)
    total = int(mask.sum())
    points = mask & data.point
    count = int(points.sum())
    stop_fp, stop_fn = int(selected[STOP] - tp[STOP]), int(actual[STOP] - tp[STOP])
    paired = int(joint[points].sum())
    return dict(
        n=total, points=count, joint_hits=paired, joint05=ratio(paired, count),
        location_only05=ratio(hit[points].sum(), count),
        emitted_location05=ratio((hit & emitted)[points].sum(), count),
        missing_location=int((points & ~emitted).sum()), accuracy=ratio(tp.sum(), total),
        macro_f1=float(f1[supported].mean()) if total else None,
        balanced_accuracy=float(recalls[supported].mean()) if total else None,
        confusion=confusion.tolist(), label_order=list(CLASSES),
        false_stops=stop_fp, missed_stops=stop_fn, stop_count=int(actual[STOP]),
        false_stop_rate=ratio(stop_fp, total - actual[STOP]),
        missed_stop_rate=ratio(stop_fn, actual[STOP]),
    )


def cluster_draws(groups, points, differences, rng, count):
    """Same group draws for every contrast in one population, including groups without points."""
    _, ids = np.unique(groups, return_inverse=True)
    sizes = np.bincount(ids, weights=points)
    require(sizes.sum() > 0, "no eligible point rows")
    sums = np.stack([np.bincount(ids, weights=d * points) for d in differences], axis=1)
    result = np.empty((count, len(differences)))
    offset = rejected = 0
    while offset < count:
        take = min(128, count-offset)
        draw = rng.integers(len(sizes), size=(take, len(sizes)))
        den = sizes[draw].sum(1)
        ok = den > 0
        num = sums[draw[ok]].sum(1)
        result[offset:offset+len(num)] = num / den[ok, None]
        rejected += take - len(num)
        offset += len(num)
    return result, dict(all_groups=len(sizes), point_groups=int((sizes > 0).sum()),
                        rows=len(points), points=int(points.sum()), zero_denominator_redraws=rejected)


def comparisons(data, joint):
    """Joint arrays are keyed by release, then by (seed, arm). Align before resampling."""
    observed, samples, populations = [], [], {}
    streams = np.random.SeedSequence(RESAMPLE_SEED).spawn(len(SPLITS))
    for name, stream in zip(SPLITS, streams, strict=True):
        part, scores = data[name], joint[name]
        require(all(x.shape == (len(part),) and x.dtype == bool for x in scores.values()),
                "unaligned scores")
        diffs = np.array([[scores[s, a].astype(np.int8) - scores[s, b].astype(np.int8)
                           for s in SEEDS] for a, b in COMPARISONS])
        averaged_rows = diffs.mean(1)
        bootstrap, counts = cluster_draws(part.groups, part.point, averaged_rows,
                                          np.random.default_rng(stream), RESAMPLES)
        populations[name] = counts
        observed.append(diffs[:, :, part.point].mean(2))
        samples.append(bootstrap)
    estimates = np.stack(observed)  # split x contrast x training seed
    draws = np.stack(samples)
    result = {}
    for i, (a, b) in enumerate(COMPARISONS):
        by_split = {}
        for d, name in enumerate(SPLITS):
            by_split[name] = dict(seed_differences=estimates[d, i].tolist(),
                                  delta=float(estimates[d, i].mean()),
                                  ci95=np.quantile(draws[d, :, i], [.025, .975]).tolist())
        seeds = estimates[:, i].mean(0)
        ci = np.quantile(draws[:, :, i].mean(0), [.025, .975])
        delta = float(seeds.mean())
        item = dict(by_split=by_split, seed_differences=seeds.tolist(), delta=delta, ci95=ci.tolist())
        if i == 0:
            item["clear_gain"] = bool(delta >= .01 and ci[0] > 0 and (seeds > 0).all()
                                      and (estimates[:, i].mean(1) >= 0).all())
        result[f"{a}-{b}"] = item
    return dict(primary="XU-LU", results=result, populations=populations, seed_order=SEEDS,
                resamples=RESAMPLES, resample_seed=RESAMPLE_SEED,
                uncertainty="independent dev group draws; fixed training seeds")
