"""Run python -m research.recurrence_probe from the workspace root (CPU)."""

import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from openskydive.pixels import evaluate as ev


def probe(models, language, reset):
    calls = []

    class MeasuredAgent(ev.Agent):
        def propose(self):
            if reset and self.cache is not None:
                # Keep the exact same observed cells, topology and goal masks.
                self.cache[3:] = self.cache[2] * self.planner.source, 0
            start = self.rounds
            action = super().propose()
            if action is not None:
                calls.append(self.rounds - start)
            return action

    rows = []
    with patch.object(ev, "Agent", MeasuredAgent):
        for seed in range(3000, 3064):
            for arm in (0, 1):
                calls.clear()
                r = ev.run(seed, arm, models, language, trace=True)
                assert len(calls) == len(r["trace"]) and sum(calls) == r["rounds"]
                r["updates"] = calls.copy()
                rows.append(r)
    return rows


def summarize(rows):
    switches = [
        r["updates"][i + 1]
        for r in rows
        for i, step in enumerate(r["trace"])
        if step.get("event") == "switch" and i + 1 < len(r["updates"])
    ]
    return {
        "episodes": len(rows),
        "success": sum(r["success"] for r in rows),
        "switch_success": sum(r["success"] and r["arm"] for r in rows),
        "rounds": sum(r["rounds"] for r in rows),
        "mean_rounds": mean(r["rounds"] for r in rows),
        "switches": len(switches),
        "mean_extra_rounds_first_proposal_after_switch": mean(switches),
        "switches_with_zero_extra_rounds": switches.count(0),
        # Exact for a strict deadline that aborts if propose needs another
        # update. No alternative action, retries or speculative background work.
        "success_with_hard_round_limit_per_proposal": {
            k: sum(r["success"] and max(r["updates"]) <= k for r in rows)
            for k in (1, 2, 4, 8, 16, 32, 64)
        },
    }


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    models, language = ev.load_models(), ev.words()
    cached = probe(models, language, False)
    reset = probe(models, language, True)
    report = {
        "seeds": [3000, 3063],
        "arms": ["reaffirm", "switch"],
        "identical_traces": sum(a["trace"] == b["trace"] for a, b in zip(cached, reset)),
        "cached": summarize(cached),
        "reset_neural_state": summarize(reset),
    }
    data = json.dumps(report, indent=2)
    print(data)
    Path(__file__).with_name("recurrence_results.json").write_text(data + "\n")


if __name__ == "__main__":
    main()
