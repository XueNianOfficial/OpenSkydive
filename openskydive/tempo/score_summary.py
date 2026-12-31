"""Recompute primary effects and failure counts from the sealed CSV ledgers on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import product
import json
from operator import itemgetter
from pathlib import Path

import numpy as np

from .scene import BRANCHES, DELAYS, RATES, RECEIPTS
from .pace import FITTED, POLICIES
from .score import LABELS

ARMS = ("raw", "confidence", "lexical", "learned", "agree", "reject")
REGIMES = {"aligned": RATES, "independent": (0.5,)*3, "reversed": RATES[::-1]}
COUNT = ("success", "strict", "understood", "wrong", "wrong_cancel", "presigned", "precompleted",
         "old_effects", "old_ups", "same_tick", "new_moves", "new_up", "new_esc", "new_actions",
         "extras", "up", "cancel", "terminal", "early", "late", "overdue", "repeated", "post_commit",
         "held", "instant", "possible", "delay_limited")


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def _table(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matrix(path, tag, n):
    """Verify branch order and map 1 row per action trajectory to its factorial cell."""
    if tag == "B":
        names = list(product(("p3", "learned"), ARMS))
        trials = [(r, None) for r in RECEIPTS]
    else:
        names = list(product(POLICIES if tag == "A" else FITTED, ("oracle",)))
        trials = [(-1, -1), *product(RECEIPTS, DELAYS)]
    index = [(p, arm, str(r), None if d is None else str(d), str(b), str(h), str(c), str(int(swap)))
             for p, arm in names for r, d in trials for b in range(3) for h, c, swap in BRANCHES]
    fields = (*COUNT, "effect", "lag", "exchange", "permit")
    values = np.empty((n, len(index), len(fields)), np.int16)
    truths = []
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:9] != ["rank", "policy", "arm", "receipt", "delay", "band", "h", "c", "swap"]:
            raise ValueError("Changed index layout")
        extract = itemgetter(*(header.index(k) for k in fields))
        truth = header.index("truth")
        for i in range(n):
            rows = []
            target = None
            for expected in index:
                row = next(reader)
                if expected[3] is None:
                    expected = (*expected[:3], row[4], *expected[4:])
                if row[0] != str(i) or tuple(row[1:9]) != expected:
                    raise ValueError("Incomplete or permuted paired strata")
                if row[3] != "-1":
                    if target is not None and target != row[truth]:
                        raise ValueError("Mixed intentions within scene")
                    target = row[truth]
                rows.append(extract(row))
            values[i] = rows
            truths.append(target)
        if next(reader, None) is not None:
            raise ValueError("Surplus rows")
    shaped = values.reshape(n, len(names), len(trials), 3, 2, 2, 2, len(fields))
    data = {f"{policy}/{arm}": {k: shaped[:, j, ..., z] for z, k in enumerate(fields)}
            for j, (policy, arm) in enumerate(names)}
    return data, np.asarray(truths)


def weighted(values, regime):
    """Inputs [scene, schedule, history stratum, direction, clock, current swap]."""
    if values.shape[2:] != (3, 2, 2, 2):
        raise ValueError("All physical cells must remain paired")
    w = np.asarray(REGIMES[regime])[None, None, :, None, None]
    return (values[..., 0] * (1-w) + values[..., 1] * w).mean((1, 2, 3, 4))


def metrics(cells, tag, regime):
    k = int(tag != "B")
    part = lambda field: weighted(cells[field][:, k:], regime)
    result = dict(R=part("success"), strict=part("strict"), wrong=part("wrong"),
                  wrong_cancel=part("wrong_cancel"), terminal=part("terminal"),
                  new_terminal=part("new_up")+part("new_esc"), new_actions=part("new_actions"))
    if k:
        ordinary = cells["success"][:, :1]
        d = np.where(ordinary, cells["effect"][:, :1], 16)
        result.update(S=weighted(ordinary, regime), D=weighted(d, regime))
        result["U"] = .5 * (result["S"] - result["D"]/16 + result["R"])
    return result


@lru_cache(maxsize=6)
def _resamples(n):
    return np.random.default_rng(31122026).integers(0, n, (10000, n))


def difference(a, b):
    delta = np.asarray(a) - np.asarray(b)
    if delta.ndim != 1 or not len(delta):
        raise ValueError("Expected one result per paired scene")
    ci = np.percentile(delta[_resamples(len(delta))].mean(1), (2.5, 97.5))
    return dict(n=len(delta), difference=float(delta.mean()), low=float(ci[0]), high=float(ci[1]),
                positive=int((delta > 1e-12).sum()), negative=int((delta < -1e-12).sum()))


def _totals(cells, mask):
    def take(name):
        return cells[name][mask]
    success = take("success")
    completed = take("effect")
    times = completed[(success == 1) & (completed >= 0)] * 50
    return dict(n=success.size, **{k: int(take(k).sum()) for k in COUNT},
                both_clocks=int(np.all(success, axis=-2).sum()), clock_pairs=int(success.size//2),
                understood_failed=int(((take("understood") == 1) & (success == 0)).sum()),
                understood_delay_loss=int((take("understood") * take("delay_limited")).sum()),
                extra_episodes=int((take("extras") > 0).sum()),
                successful_terminal_ms_mean=float(times.mean()) if times.size else "",
                successful_terminal_ms_p95=float(np.percentile(times, 95)) if times.size else "")


def strata(tag, name, data, truth, kinds):
    k = int(tag != "B")
    edited = {f: x[:, k:] for f, x in data.items()}
    labels = {"all_updates": np.ones_like(truth, bool), "clear": truth != "unsure",
              **{label: truth == label for label in LABELS}}
    labels.update({f"ambiguous_{kind}": kinds == kind for kind in sorted(set(kinds)) if kind != "clear"})
    counts = {key: _totals(edited, mask) for key, mask in labels.items() if np.any(mask)}
    for i, r in enumerate(RECEIPTS):
        sl = slice(i*3, i*3+3) if k else slice(i, i+1)
        counts[f"receipt_{r}"] = _totals(edited, (slice(None), sl))
        for label in ("clear", "time", "unsure"):
            counts[f"receipt_{r}_{label}"] = _totals(edited, (labels[label], sl))
    if k:
        counts["ordinary"] = _totals(data, (slice(None), slice(1)))
        for i, d in enumerate(DELAYS):
            counts[f"delay_{d}"] = _totals(edited, (slice(None), slice(i, None, 3)))
            for j, r in enumerate(RECEIPTS):
                counts[f"receipt_{r}_delay_{d}"] = _totals(edited, (slice(None), slice(3*j+i, 3*j+i+1)))
    for s in (0, 1):
        counts[f"swap_{s}"] = _totals(edited, (..., slice(s, s+1)))
        if k:
            counts[f"ordinary_swap_{s}"] = _totals(data, (slice(None), slice(1), ..., slice(s, s+1)))
    for b in range(3):
        counts[f"history_{b}"] = _totals(edited, (slice(None), slice(None), slice(b, b+1)))
    for label, entry in counts.items():
        yield dict(experiment=tag, method=name, subset=label, **entry)


def summarize(tag, cells, truth, kinds, out):
    clear, unclear = truth != "unsure", truth == "unsure"
    raw = [row for name, data in cells.items() for row in strata(tag, name, data, truth, kinds)]
    _table(out / f"{tag}-counts.csv", raw)
    reports, scena = {}, []
    for regime in REGIMES:
        grouped = {name: metrics(data, tag, regime) for name, data in cells.items()}
        overall = {}
        for name, scores in grouped.items():
            for i, label in enumerate(truth):
                scena.append(dict(regime=regime, method=name, rank=i, truth=label,
                                  **{key: float(array[i]) for key, array in scores.items()}))
            overall[name] = dict(
                **{key: float(v.mean()) for key, v in scores.items()},
                R_clear=float(scores["R"][clear].mean()),
                strict_clear=float(scores["strict"][clear].mean()),
                terminal_unsure=float(scores["terminal"][unclear].mean()),
                new_terminal_unsure=float(scores["new_terminal"][unclear].mean()),
            )
        if tag == "B":
            a, b = grouped["learned/agree"], grouped["learned/raw"]
            term = difference(a["terminal"][unclear], b["terminal"][unclear])
            strict = difference(a["strict"][clear], b["strict"][clear])
            comparison = dict(terminal_unsure=term, strict_clear=strict,
                              new_terminal_unsure=difference(a["new_terminal"][unclear],
                                                             b["new_terminal"][unclear]),
                              candidate=term["high"] < 0 and strict["difference"] >= -.02)
        else:
            a = grouped["learned/oracle"]
            comparison = {}
            for name, b in grouped.items():
                if name != "learned/oracle":
                    comparison[name] = dict(U=difference(a["U"], b["U"]), S=difference(a["S"], b["S"]),
                                            D=difference(a["D"], b["D"]),
                                            R_clear=difference(a["R"][clear], b["R"][clear]))
            if tag == "A":
                comparison["candidate"] = all(
                    comparison[ref]["U"]["low"] > 0 and comparison[ref]["S"]["difference"] >= 0
                    and comparison[ref]["R_clear"]["difference"] >= 0 for ref in ("p3/oracle", "table/oracle"))
                comparison["best_fixed_descriptive"] = max(
                    (n for n in grouped if n.startswith("p")), key=lambda n: overall[n]["U"])
            comparison["history_better"] = comparison["no_history/oracle"]["U"]["low"] > 0
        reports[regime] = dict(methods=overall, comparison=comparison)
    _table(out / f"{tag}-scenes.csv", scena)
    _save(out / f"{tag}-summary.json", reports)
    return reports["aligned"]["comparison"]


def run(folder, out, labels=None):
    out.mkdir(parents=True, exist_ok=False)
    manifest = _read(folder / "sealed.json")
    n = manifest["scenes"]
    kinds = np.asarray(["clear"]*n if labels is None else [v["kind"] for v in labels])
    conclusions = {}
    for tag, entry in manifest["files"].items():
        path = folder / entry["file"]
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("Corrupt ledger")
        cells, truth = matrix(path, tag, n)
        if labels is not None and truth.tolist() != [v["truth"] for v in labels]:
            raise ValueError("Wrong label order")
        if sum(v["success"].size for v in cells.values()) != entry["n"]:
            raise ValueError("Wrong denominator")
        conclusions[tag] = summarize(tag, cells, truth, kinds, out)
        print(f"Recomputed {tag} from {entry['n']} episodes", flush=True)
    _save(out / "decisions.json", conclusions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, None if args.labels is None else _read(args.labels))


if __name__ == "__main__":
    main()
