"""Development-only closed-loop diagnostics, with original-side oracle scores clearly separated."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import PixelController, visible_indices
from .control import VARIANTS, WAIT, LEFT, RIGHT, UP, ESC, HOLD, CANCEL, load_controller
from .scenario import Episode, HORIZON, TICK_MS, make_prefix
from .train_control import digest


@dataclass(frozen=True)
class Case:
    seed: int
    history: int
    swap: bool
    initial: int
    tick: int = -1
    edit: int = -1


def cases(n=16):
    for seed, swap in product(range(n), (False, True)):
        for history, request in product(range(4), range(4)):
            yield Case(seed, history, swap, request)
        for history, tick, edit in product((1, 2), (2, 4), (1, HOLD, CANCEL)):
            yield Case(seed, history, swap, 0, tick, edit)


@lru_cache(64)
def prefix(seed, history):
    return make_prefix(seed, history, split="dev")


def run_chunk(items, factory):
    ps = [prefix(x.seed, x.history) for x in items]
    requests = np.array([x.initial for x in items])
    envs = [Episode(p, x.initial, swap=x.swap) for p, x in zip(ps, items)]
    n = len(items)
    if factory is None:
        reference = []
        for p, x in zip(ps, items):
            idx = visible_indices(p.frames, p.times_ms)
            reference.append(PixelController(p.frames[idx], p.times_ms[idx], x.initial))
    else:
        # Explicitly bypass retrieval here. Correct source sides are *only* a control diagnosis.
        logits = np.eye(2, dtype=np.float32)[np.asarray([p.sides for p in ps])]
        motor = factory.batch_from_logits(logits, requests)
    actions = np.zeros((HORIZON, n), np.int64)
    proposals = actions.copy()
    for t in range(HORIZON):
        changed = False
        for i, case in enumerate(items):
            if case.tick == t:
                envs[i].revise(case.edit)
                requests[i] = case.edit
                if factory is None:
                    reference[i].revise(case.edit)
                changed = True
        previous = actions[t - 1] if t else np.zeros(n, np.int64)
        rgb = np.stack([env.rgb() for env in envs])
        if factory is None:
            actions[t] = [motor_i(x, t*TICK_MS, int(a)) for motor_i, x, a in zip(reference, rgb, previous)]
            proposals[t] = actions[t]
        else:
            if changed:
                motor.revise(requests)
            actions[t] = motor(rgb, np.full(n, t*TICK_MS), previous)
            proposals[t] = motor.last_proposal
        for env, action in zip(envs, actions[t]):
            env.step(int(action))
    for case, env, sent, raw in zip(items, envs, actions.T, proposals.T):
        yield case, env, sent, raw, env.finish()


def record(case, env, sent, raw, result):
    cut = max(0, case.tick)
    past = np.flatnonzero(np.isin(sent[:cut], [LEFT, RIGHT]))
    # These timestamps are used only AFTER the episode. No policy sees the actual queue.
    effect = past + env.p.lag
    after = sent[cut:]
    propose = raw[cut:]
    stop = result.request in (HOLD, CANCEL)
    post = np.flatnonzero(np.isin(sent, [UP, ESC]))
    count = Counter(
        runs=1, success=int(result.success), wrong=int(result.wrong), late=int(result.late),
        early=int(result.early), hold=int(result.held), cancelled=int(result.cancelled),
        damaged=int(not result.preserved), repeated=result.repeated, stop_extras=result.stop_extras,
        terminal_before=int(result.committed_before_revision),
        prior_movement_sent=int(len(past)>0), prior_movement_applied=int(np.any(effect<=cut)),
        prior_movement_strictly_before=int(np.any(effect<cut)),
        prior_movement_at_receipt=int(np.sum(effect==cut)), prior_movement_later=int(np.sum(effect>cut)),
        stop_sent_move=int(stop)*int(np.isin(after, [LEFT, RIGHT]).sum()),
        stop_proposed_move=int(stop)*int(np.isin(propose, [LEFT, RIGHT]).sum()),
        stop_proposed_up=int(stop)*int((propose==UP).sum()), stop_sent_up=int(stop)*int((after==UP).sum()),
        proposal_changes=int((sent!=raw).sum()), changed_runs=int(np.any(sent!=raw)),
        post_commit_moves=int(result.post_commit_moves), overdue_commands=int(result.overdue_commands),
        raw_after_first_terminal=int(np.count_nonzero(raw[post[0]+1:])) if len(post) else 0,
    )
    for phase, array in (("pre", sent[:cut]), ("post", after), ("proposed_pre", raw[:cut]),
                         ("proposed_post", propose)):
        for code, label in enumerate(("wait", "left", "right", "up", "escape")):
            count[f"{phase}_{label}"] = int((array == code).sum())
    return count


def evaluate(factory, n=16, batch_size=64):
    metrics = defaultdict(Counter)
    grouped = defaultdict(list)
    single = {}
    rows = list(cases(n))
    traces = {}
    for first in range(0, len(rows), batch_size):
        for case, env, sent, raw, verdict in run_chunk(rows[first:first+batch_size], factory):
            section = "base" if case.tick < 0 else "revision"
            seq = record(case, env, sent, raw, verdict)
            metrics[section].update(seq)
            metrics[f"{section}_request{verdict.request}"].update(seq)
            metrics[f"{section}_swap{int(case.swap)}"].update(seq)
            metrics[f"{section}_lag{env.p.lag}"].update(seq)
            if case.initial < HOLD:
                metrics[f"{section}_origin{env.p.sides[case.initial]}"].update(seq)
            key = (case.seed, case.history, case.swap)
            if case.tick < 0:
                grouped[key].append(verdict.success)
                single[case.seed,case.swap,case.history,case.initial] = verdict.success
                if case.initial == 0:
                    traces[key] = (sent.copy(), raw.copy())
            else:
                metrics[f"revision_t{case.tick}"].update(seq)
                metrics[f"revision_t{case.tick}_request{case.edit}"].update(seq)
                actual = traces[key]
                assert np.array_equal(sent[:case.tick], actual[0][:case.tick])
                assert np.array_equal(raw[:case.tick], actual[1][:case.tick])
    assert len(grouped)==n*8 and all(len(v)==4 for v in grouped.values())
    all_sixteen = sum(all(single[seed,swap,h,r] for h,r in product(range(4),range(4)))
                      for seed,swap in product(range(n),(False,True)))
    return dict(all_four=sum(all(v) for v in grouped.values()), groups=len(grouped),
                all_sixteen=all_sixteen, scenes=n*2, counts={k:dict(v) for k,v in metrics.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    home=Path(__file__).resolve().parent
    train=json.loads((args.run/"train.json").read_text(encoding="utf8"))
    report=dict(split="dev", oracle_sides_for_neural=True, seed=train["seed"],
                sources={p:digest(home/p) for p in ("control.py","control_dev.py","benchmark.py","scenario.py")},
                weights={d["variant"]:d["sha256"] for d in train["arms"]}, methods={})
    for method in (*VARIANTS, "raw", "pixel"):
        if method=="pixel":
            factory=None
        else:
            name="full" if method=="raw" else method
            path=args.run/f"{name}.pt"
            assert digest(path)==report["weights"][name]
            factory=load_controller(path, mode="raw" if method=="raw" else "neural")
        result=evaluate(factory)
        report["methods"][method]=result
        print(method, "base, 4, 16, revisions", result["counts"]["base"]["success"],
              result["all_four"],result["all_sixteen"],result["counts"]["revision"]["success"],
              "guard changes", result["counts"]["base"]["proposal_changes"],
              result["counts"]["revision"]["proposal_changes"],flush=True)
    with args.out.open("x",encoding="utf8") as fd:
        json.dump(report,fd,indent=2)
        fd.write("\n")


if __name__=="__main__":
    main()
