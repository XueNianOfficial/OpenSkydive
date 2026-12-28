"""Development-only paired summaries from the registered two-seed schedule.

Statistical functions follow summarize_dev.py (original hash in README.md).
The caller supplies the validated report and fixed private output directory.
"""
from collections import defaultdict

BOOTSTRAPS = 2000
SEED = 210276
SIZES = ("small", "medium", "large")


class Bootstrap:
    """Resample linked task/visual groups after averaging the two training seeds."""
    def __init__(self, groups, seed):
        import numpy as np
        names, self.index = np.unique(groups, return_inverse=True)
        self.n = len(names)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(self.n, np.full(self.n, 1./self.n),
                                       size=BOOTSTRAPS).astype(np.float64)

    def compare(self, left, right, mask):
        import numpy as np
        diff = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
        if diff.shape != (2, len(self.index)):
            raise ValueError("two equal-seed observations per matched row required")
        if not mask.any():
            return dict(n=0)
        avg = diff.mean(0)
        cluster = self.index[mask]
        num = np.bincount(cluster, weights=avg[mask], minlength=self.n)
        den = np.bincount(cluster, minlength=self.n)
        denom = self.weights @ den
        ok = denom > 0
        sample = (self.weights[ok] @ num) / denom[ok]
        lo, hi = np.percentile(sample, (2.5, 97.5))
        return dict(n=int(mask.sum()), groups=int((den > 0).sum()),
                    delta=float(avg[mask].mean()), delta_by_seed=diff[:, mask].mean(1).tolist(),
                    lo=float(lo), hi=float(hi), valid_bootstrap=int(ok.sum()))


def point_statistics(data, action, xy):
    import numpy as np
    ok = data.action == action
    err = xy.astype(np.float64) - data.xy.astype(np.float64)
    hit = np.linalg.norm(err, axis=1) <= .05
    return dict(accuracy=ok, hit05=hit, joint05=ok & hit, xy_mae=np.abs(err).mean(1))


def truth_maps(video):
    import numpy as np
    import torch
    from openskydive.desktop_policy.loss import change_target
    ids = video.eligible
    out = np.empty((len(ids), 14, 24), dtype=np.float32)
    for offset in range(0, len(ids), 32):
        rows = ids[offset:offset+32]
        x = torch.from_numpy(video.frames[video.indices[rows]])
        y = torch.from_numpy(video.frames[video.indices[video.nxt[rows]]])
        out[offset:offset+len(rows)] = change_target(x, y).numpy()
    return out


def video_statistics(actual, predicted):
    import numpy as np
    truth = actual.astype(np.float64).reshape(len(actual), -1)
    pred = predicted.astype(np.float64).reshape(len(actual), -1)
    boundary = np.partition(truth, -34, axis=1)[:, -34, None]
    always = truth > boundary
    at = truth == boundary
    tied_mass = (34.-always.sum(1, keepdims=True))/at.sum(1, keepdims=True)
    membership = always + at * tied_mass
    top = pred == pred.max(1, keepdims=True)
    return dict(nonstatic_mae=np.abs(truth-pred).mean(1),
                nonstatic_top34=(membership*top).sum(1)/top.sum(1))


def contrasts():
    for size in SIZES:
        yield size+"-mixed", size+"-plain"
    for mode in ("plain", "mixed"):
        for a, b in (("large", "small"), ("large", "medium"), ("medium", "small")):
            yield a+"-"+mode, b+"-"+mode


def aggregate(root, report, report_sha, load, digest):
    import numpy as np
    import torch
    from openskydive.desktop_policy.train import read_partition, verify_data
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_data(root)
    dev = root / "policy/dev"
    agent = read_partition(root, "agentnet", "dev")
    video = read_partition(root, "video", "dev")
    actual = truth_maps(video)
    active = actual.astype(np.float64).mean((1, 2)) >= 2/255
    entries = {}
    per_row = defaultdict(dict)
    seeds = sorted({r["seed"] for r in report["runs"]})
    if len(seeds) != 2:
        raise ValueError("expected two training seeds")
    for rec in report["runs"]:
        key = rec["key"]
        scores = load(dev/key/"scores.json")
        archive = dev/key/"predictions.npz"
        if (scores["outputs"] != digest(archive) or scores["checkpoint"] != rec["sha256"]
                or scores["split"] != "dev"):
            raise ValueError("incorrect development inputs")
        condition = rec["size"] + "-" + rec["mode"]
        with np.load(archive, allow_pickle=False) as f:
            if not (np.array_equal(f["agent_indices"], agent.indices) and
                    np.array_equal(f["video_indices"], video.indices[video.eligible])):
                raise ValueError("not matched against the same rows")
            a = point_statistics(agent, f["raw_action"], f["raw_xy"])
            v = video_statistics(actual, f["raw_change"])
        checked = scores["actions"]["scores"]["raw"]["all"]
        for k, values in a.items():
            selective = values if k == "accuracy" else values[agent.point]
            if abs(selective.mean() - checked[k]) > 1.e-7:
                raise ValueError("agent discrepancy " + k)
        for k, values in v.items():
            metric = k.removeprefix("nonstatic_")
            expected = scores["forecasts"]["scores"]["raw"]["nonstatic"][metric]
            if abs(values[active].mean()-expected) > 2.e-5:
                raise ValueError("video discrepancy " + k)
        per_row[condition][rec["seed"]] = {**a, **v}
        entries[key] = scores

    clusters = Bootstrap(agent.groups, SEED)
    clips = Bootstrap(video.groups[video.eligible], SEED+1)
    differences = {}
    for left, right in contrasts():
        results = {}
        for metric in ("accuracy", "hit05", "joint05", "xy_mae", "nonstatic_mae", "nonstatic_top34"):
            movement = metric.startswith("nonstatic")
            mask = active if movement else (np.ones(len(agent), dtype=bool) if metric == "accuracy" else agent.point)
            estimator = clips if movement else clusters
            results[metric] = estimator.compare([per_row[left][s][metric] for s in seeds],
                                                [per_row[right][s][metric] for s in seeds], mask)
        differences[left+"_vs_"+right] = results

    def summarize_condition(condition):
        rows = [entries[r["key"]] for r in report["runs"] if r["size"]+"-"+r["mode"] == condition]
        output = {}
        for name in ("actions", "forecasts"):
            modes = rows[0][name]["scores"]
            output[name] = {}
            for mode, levels in modes.items():
                values = {}
                for level, metrics in levels.items():
                    samples = [row[name]["scores"][mode][level] for row in rows]
                    values[level] = {
                        m: (samples[0][m] if m in ("n", "points") else float(np.mean([s[m] for s in samples])))
                        for m, v in metrics.items() if isinstance(v, (int, float))}
                output[name][mode] = values
        return output
    return dict(report=report_sha, primary_split="dev", training_seeds=seeds,
                bootstrap_seed=SEED, bootstrap_draws=BOOTSTRAPS,
                conditions={k: summarize_condition(k) for k in per_row},
                baselines=next(iter(entries.values()))["baselines"], paired=differences,
                score_files={k: digest(dev/k/"scores.json") for k in entries},
                note="Exploratory clustered bootstrap, average paired training seeds per sample. No multiple-testing adjustment or independent seed uncertainty.")
