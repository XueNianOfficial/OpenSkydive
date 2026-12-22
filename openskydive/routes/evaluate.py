"""Paired closed-loop evaluation. World transitions never receive predicted labels."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Event
from time import perf_counter
from collections import Counter
import json
import statistics

import torch
from safetensors.torch import load_file

from ..scene import TEST_LAYOUTS
from .world import Case, cases, distances, best, close
from .model import Planner
from .session import Session
from .train import inputs, DIR


def require(condition):
    if not condition:
        raise RuntimeError('Action or update violated the simulation contract')


def racing_update(pool, s, move, layout, adj, command):
    """Actuator is in flight, inference is in progress, input arrives on caller."""
    moving, computed, resume = Event(), Event(), Event()

    def execute():
        require(s.begin(move))
        moving.set()
        if not resume.wait(10):
            raise TimeoutError('actuator')
        return s.finish(move, layout, adj)

    def barrier():
        computed.set()
        if not resume.wait(10):
            raise TimeoutError('planner')

    action = pool.submit(execute)
    try:
        require(moving.wait(10))
        plan = pool.submit(s.advance, barrier)
        require(computed.wait(10))
        s.instruct(command)
    finally:
        resume.set()
    require(not action.result(timeout=10))
    require(not plan.result(timeout=10))


def trial(case, arm, model, slots, text, example, mode='online', pool=None, trace=False):
    adj, (a, b, home) = case.adj, case.bindings
    target = (a, b)[arm]
    s = Session(model, slots, adj, case.start, trace, parallel_goals=mode != 'active_only')
    # All commands in test use held-out Chinese wordings. Bindings are transient.
    for i in case.order:
        s.instruct(text[(example+i) % 2, i], case.bindings[i])
    s.instruct(text[example % 2, 3])
    result = dict(first_correct=False, picked=False, returned=False, optimal=False,
                  extra_commits=0, old_edge_attempts=0, revision_rounds=None)

    def done(reason):
        result.update(reason=reason, steps=s.frame, rounds=s.ticks, drops=s.rejected,
                      discarded_states=s.stale_updates)
        if trace:
            result['trace'] = s.log
        return result

    def layout():
        return TEST_LAYOUTS[(example+s.frame) % len(TEST_LAYOUTS)]

    def propose():
        if mode == 'recompute':
            # Preserve all explicit bindings and the same trained weights.
            # Only discard the recurrent field between actions.
            s.observe_map(adj)
        return s.propose(layout(), limit=1 if mode == 'one_round' else None)

    def execute(move):
        if move is None or not s.begin(move):
            return False
        # Continue reasoning while the pointer moves.
        s.advance()
        return s.finish(move, layout(), adj)

    for _ in range(case.switch):
        if not execute(propose()):
            return done('prefix_failed')

    origin = s.pos
    # Evaluator only. No oracle values enter Session or Planner.
    outbound = distances(adj, target)
    old = propose()
    if old is None:
        return done('no_pending_move')
    command = text[(example+1) % 2, 3+arm]
    if mode == 'late_input':
        if not execute(old):
            return done('old_move_failed')
        result['extra_commits'] = int(arm == 1)
        result['first_correct'] = outbound[s.pos] == outbound[origin]-1
        s.instruct(command)
    else:
        if pool:
            racing_update(pool, s, old, layout(), adj, command)
        else:
            require(s.begin(old))
            s.instruct(command, forget=mode == 'last_only')
            require(not s.finish(old, layout(), adj))
        if mode == 'last_only' and s.memory.goal is None:
            return done('lost_binding')
        tick = s.ticks
        revised = propose()
        result['revision_rounds'] = s.ticks - tick
        if not execute(revised):
            return done('no_revised_move')
        result['first_correct'] = outbound[s.pos] == outbound[origin]-1

    for _ in range(len(adj)):
        if s.pos == target:
            break
        if not execute(propose()):
            return done('wrong_or_unreachable_station')
    if s.pos != target or s.memory.goal != target:
        return done('pickup_failed')
    result['picked'] = True
    s.pickup()
    # Pose a second challenge: the sole shortest exit is closed during motion.
    old_return = propose()
    if old_return is None:
        return done('lost_return_goal')
    exit_color = best(adj, target, distances(adj, home))[0]
    adj = close(adj, target, adj[target][exit_color])
    require(s.begin(old_return))
    if mode != 'ignore_screen':
        s.observe_map(adj)
    blocked_attempt = s.rejected
    if s.finish(old_return, layout(), adj):
        return done('stale_commit')
    if s.rejected == blocked_attempt:
        result['old_edge_attempts'] += 1
        return done('ignored_closure')
    for _ in range(len(adj)):
        if s.pos == home:
            break
        if not execute(propose()):
            return done('return_failed')
    result['returned'] = s.pos == home
    shortest = case.switch + outbound[origin] + distances(adj, home)[target]
    result['optimal'] = result['returned'] and s.frame == shortest
    return done('complete' if result['returned'] else 'timeout')


def load_cases():
    path = DIR/'cases.json'
    if not path.exists():
        path.write_text(json.dumps([asdict(c) for c in cases(512)]))
    return [Case(**c) for c in json.loads(path.read_text())]


def load_agent():
    model = Planner().eval()
    model.load_state_dict(load_file(DIR/'planner.safetensors'))
    text, slots = inputs()
    return model, slots, text[6:]


def summarize(rows):
    extra = [r['revision_rounds'] for r in rows if r['revision_rounds'] is not None]
    return dict(episodes=len(rows), reasons=dict(Counter(r['reason'] for r in rows)),
                ready_without_more_rounds=extra.count(0),
                mean_revision_rounds=statistics.mean(extra) if extra else None,
                **{k: sum(int(r[k]) for r in rows) for k in
                   ('first_correct', 'picked', 'returned', 'optimal', 'extra_commits',
                    'old_edge_attempts', 'drops', 'discarded_states')},
                mean_steps=statistics.mean(r['steps'] for r in rows),
                max_steps=max(r['steps'] for r in rows),
                mean_rounds=statistics.mean(r['rounds'] for r in rows))


def main():
    torch.set_num_threads(1)
    agent, batch = load_agent(), load_cases()
    report = dict(pairs=len(batch), train_nodes=16, test_nodes=49)
    torch.manual_seed(880)
    random_model = Planner().eval()
    random_model.input_head.load_state_dict(agent[0].input_head.state_dict())
    for mode in ('online', 'last_only', 'one_round', 'late_input', 'ignore_screen',
                 'recompute', 'untrained_messages', 'active_only'):
        start = perf_counter()
        selected = (random_model, *agent[1:]) if mode == 'untrained_messages' else agent
        rows = [trial(c, arm, *selected, i, mode) for i, c in enumerate(batch) for arm in (0, 1)]
        report[mode] = summarize(rows)
        report[mode]['both_arms_optimal'] = sum(r['optimal'] and q['optimal']
            for r, q in zip(rows[::2], rows[1::2]))
        report[mode]['switch_only'] = summarize(rows[1::2])
        print(mode, report[mode]['reasons'], report[mode]['optimal'],
              round(perf_counter()-start, 2), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        races = [trial(c, 1, *agent, i, pool=pool, trace=True)
                 for i, c in enumerate(batch[:64])]
    report['threaded'] = summarize(races)
    print('threaded', report['threaded'])
    (DIR/'trace.json').write_text(json.dumps(races, indent=2))
    (DIR/'results.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
