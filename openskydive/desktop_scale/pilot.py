"""Training-only, disjoint batch probes for a conservative time projection."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .bench import measure, synchronize, trials
from .evaluate import action_batch, video_batch
from .protocol import EVAL_BATCH, PILOT_SEED, require


@torch.inference_mode()
def probe(net, data, budget):
    require(all(p.split == "train" for p in data.values()), "pilot accessed development partition")
    device = budget.device
    rng = np.random.default_rng(PILOT_SEED + 1)
    times = {}
    for kind, part in (("action", data["v2"]), ("video", data["video"])):
        rows = rng.permutation(part.eligible)[:9 * EVAL_BATCH].reshape(9, EVAL_BATCH)
        durations = []
        for batch in rows:
            budget.check()
            synchronize(device)
            mark = perf_counter()
            if kind == "action":
                action_batch(net, part, batch, None, ("raw",), device)
            else:
                video_batch(net, part, batch, device)
            synchronize(device)
            durations.append(perf_counter() - mark)
        times[kind + "_batch_s"] = float(np.mean(durations[1:]))
        times[kind + "_probe_seconds"] = durations
    part = data["v1"]
    events = trials(part, count=4, split="train")
    synchronize(device)
    start = perf_counter()
    for event in events:
        measure(net, part, event, device)
    synchronize(device)
    return dict(**times, paired_event_s=(perf_counter()-start)/len(events),
                paired_events=len(events), resources=budget.check())
