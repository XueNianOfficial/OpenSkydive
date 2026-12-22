"""Real wall-clock interruptions with online Qwen features, simulated buttons only."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter, sleep
import json

import torch
from safetensors.torch import load_file

from ..encode import Encoder, OUT
from ..policy import DualPolicy, POINT
from ..scene import TEST_LAYOUTS, render
from .features import DIR, PHRASES, PREFIX
from .evaluate import load_cases
from .model import Planner
from .session import Session
from .world import distances, close, best


class LiveButtons:
    """Fresh image per proposal, with a four-token action vocabulary."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.colors = encoder.text(["指向红色", "指向蓝色", "指向绿色", "指向黄色"])
        self.policy = DualPolicy().cuda().eval()
        self.policy.load_state_dict(load_file(OUT/'policy.safetensors'))
        self.frames = 0

    @torch.no_grad()
    def __getitem__(self, key):
        layout, pointer, color = key
        self.frames += 1
        pixels = self.encoder.images([render(layout, pointer)])
        obs = self.policy.observe(pixels, self.colors[[int(color)]], torch.tensor([True], device='cuda'),
                                  self.policy.initial(1), torch.tensor([pointer], device='cuda'))
        op, slot = self.policy.fast(obs)
        return int(slot.argmax()) if int(op.argmax()) == POINT else -1


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_case(index, case, model, buttons, pool):
    adj = case.adj
    s = Session(model, buttons, adj, case.start, trace=True)
    phrases = PHRASES[6 + index % 2]
    def encode(kind):
        return buttons.encoder.text([phrases[kind]], prefix=PREFIX)[0].cpu()
    for role in case.order:
        s.instruct(encode(role), case.bindings[role])
    s.instruct(encode(3))

    def layout():
        return TEST_LAYOUTS[(index+s.frame) % len(TEST_LAYOUTS)]

    def move():
        action = s.propose(layout())
        check(action is not None and s.begin(action), 'missing action')
        s.advance()
        check(s.finish(action, layout(), adj), 'move failed')

    for _ in range(case.switch):
        move()
    before = s.pos
    old = s.propose(layout())
    check(old is not None, 'missing old plan')
    moving, done = Event(), Event()
    # No release barrier. A task that fails to interrupt in time will commit.
    start = perf_counter()
    def cycle_ms():
        return round((perf_counter()-start) * 1000, 3)

    def actuator():
        check(s.begin(old), 'could not start motion')
        moving.set()
        # 100 ms simulated button hold; progress is sampled every 5 ms.
        steps = 0
        try:
            for _ in range(20):
                sleep(.005)
                with s.lock:
                    if s.held is not old:
                        break
                    steps += 1
            return s.finish(old, layout(), adj), steps, cycle_ms()
        finally:
            done.set()

    def reason():
        count = 0
        while not done.is_set() and s.advance():
            count += 1
            sleep(.002)
        return count

    motion = pool.submit(actuator)
    check(moving.wait(3), 'motion failed to start')
    thinking = pool.submit(reason)
    sleep(.020 + .010 * (index % 5))
    arrived = cycle_ms()
    token = s.interrupt()
    invalidated = cycle_ms()
    text = encode(4)
    check(s.instruct(text, token=token), 'input superseded')
    decoded = cycle_ms()
    committed, progress, stopped = motion.result(timeout=3)
    rounds = thinking.result(timeout=3)
    check(not committed and s.pos == before and progress > 0 and rounds > 0,
          'did not interrupt a moving actuator with concurrent inference')
    move()
    first_move = cycle_ms()
    station, home = case.bindings[1:]
    d = distances(adj, station)
    check(d[s.pos] == d[before] - 1, 'incorrect revised action')

    def travel(goal):
        for _ in range(len(adj)):
            if s.pos == goal:
                return
            move()
        raise RuntimeError('step budget exceeded')
    travel(station)
    s.pickup()
    pending = s.propose(layout())
    check(pending is not None and s.begin(pending), 'missing return move')
    blocked = best(adj, station, distances(adj, home))[0]
    adj = close(adj, station, adj[station][blocked])
    s.observe_map(adj)
    check(not s.finish(pending, layout(), adj), 'stale return move')
    travel(home)
    shortest = case.switch + d[before] + distances(adj, home)[station]
    check(s.frame == shortest, 'nonoptimal route')
    return dict(case_index=index, instruction=phrases[4], steps=s.frame, progress_ticks=progress,
                overlapping_rounds=rounds, stale_committed=committed, arrival_ms=arrived,
                invalidated_ms=invalidated, stopped_ms=stopped, decoded_ms=decoded,
                first_new_commit_ms=first_move, trace=s.log)


def main():
    torch.set_num_threads(1)
    model = Planner().eval()
    model.load_state_dict(load_file(DIR/'planner.safetensors'))
    buttons = LiveButtons(Encoder())
    runs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, case in enumerate(load_cases()[:10]):
            row = run_case(i, case, model, buttons, pool)
            runs.append(row)
            print(i, row['steps'], row['overlapping_rounds'],
                  round(row['first_new_commit_ms'] - row['arrival_ms'], 2), flush=True)
    (DIR/'live.json').write_text(json.dumps(dict(frames=buttons.frames, runs=runs),
                                           ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
