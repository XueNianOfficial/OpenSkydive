"""T2 causal writer contract. The optional development checkpoint is never a test requirement."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from openskydive.revision_memory.memory_episode import make_episode
from openskydive.revision_memory.memory_robust import load_robust
from openskydive.revision_memory.memory_shared import SharedMemory, SharedNet, SharedWriter
from openskydive.revision_memory.onset_memory import OnsetMemory, OnsetWriter, _rank_and_inherit


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Count:
    """External instrumentation of each relevant forward only."""
    def __init__(self, net):
        self.net = net
        self.calls = Counter()

    def describe(self, images):
        self.calls["describe"] += 1
        return self.net.describe(images)

    def complement(self, code):
        self.calls["complement"] += 1
        return self.net.complement(code)

    def single(self, h):
        self.calls["single"] += 1
        return self.net.single(h)


def test_stepwise_m5_images_and_memory_size():
    use_checkpoint = os.getenv("OPENSKYDIVE_ONSET_DEV") == "1"
    if use_checkpoint:
        path = Path("artifacts/memory/robust/79501.pt")
        assert sha(path) == "b13dce37816237df320b2da6601604b49ba57a4ecfb4fcada3e1d9000d3a4418"
        memory = load_robust(path, "full_aug")
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(79501)
            memory = SharedMemory(SharedNet(), "cpu", False)
    samples = [make_episode(i, h, "dev") for i in range(4 if use_checkpoint else 1) for h in range(4)]
    n = len(samples)
    frames = np.stack([p.frames for p in samples])
    elapsed = np.stack([p.elapsed_ms for p in samples])
    net = memory.nets["direct"]
    old = SharedWriter("learned", Count(net), n, "cpu")
    updated = OnsetMemory(memory)
    new = updated.new_writer(batch=n)
    assert new.net is net
    new.net = Count(net)
    assert old.state_bytes() == new.state_bytes() == n*23088
    assert not hasattr(new, "indices")
    assert {k for k,v in vars(new).items() if isinstance(v, torch.Tensor)} == {"images","stamps","onsets","clock"}
    for tick in range(24):
        for writer in (old, new):
            writer.push(frames[:,tick], elapsed[:,tick]+100)
        assert torch.equal(old.stamps, new.stamps) and torch.equal(old.images, new.images)
        assert torch.equal(old.clock, new.clock)
        assert old.net.calls == new.net.calls == Counter({k:max(0,tick-1) for k in ("describe","complement","single")})
        if tick:
            _, stamps, onsets = new.snapshot()
            assert (onsets >= 0).all() and (onsets <= stamps).all()
            for i in range(n):
                assert set(onsets[i]) <= set(elapsed[i,:tick+1])
    images, times, positions = old.snapshot()
    current = np.stack([p.current for p in samples])
    target = memory.batch_read(images, times, current)
    assert np.array_equal(updated.batch_read(*new.snapshot()[:2], current), target)
    if use_checkpoint:
        report = Counter()
        for i,p in enumerate(samples):
            for j, pos in enumerate(positions[i]):
                active = next((event for event in p.evidence if pos in event), ())
                if not active:
                    report["outside"] += 1
                    continue
                start = elapsed[i,active[0]]
                report["retained"] += 1
                report["same_side"] += int(p.sides[0] == p.sides[1])
                report["stamp_exact"] += int(start == times[i,j])
                report["onset_exact"] += int(start == onsets[i,j])
                report["cross_event"] += int(onsets[i,j] < start)
        assert sha(path) == "b13dce37816237df320b2da6601604b49ba57a4ecfb4fcada3e1d9000d3a4418"
        print(json.dumps(dict(dev=list(range(4)), n=n, frames=n*24, slots=report, calls=new.net.calls,
                              bytes=new.state_bytes(), sha256=sha(path)), sort_keys=True))


class Fixture:
    def __init__(self, q, diff):
        self.q, self.diff = q, diff

    def describe(self, images):
        return None, None

    def complement(self, _):
        x = torch.zeros((1, 3, 3))
        x[:,[0,0,1],[1,2,2]] = torch.tensor(self.diff, dtype=torch.float)
        return x

    def single(self, _):
        return torch.tensor(self.q, dtype=torch.float).reshape(1,3,1)


@pytest.mark.parametrize("q,diff,expected", [
    ([1,1,1],[-1,1,-1],[11,11,27]),    # No within-step transitive closure.
    ([1,1,1],[1,-1,-1],[11,27,11]),    # Both old frames directly match the incoming frame.
    ([1,1,1],[0,0,0],[11,27,49]),      # A tie in complement does not match.
    ([1,0,1],[-1,1,-1],[11,27,49]),    # A tie in quality does not match.
    ([1,1,1],[-1,-1,-1],[11,11,11]),
])
def test_inheritance_is_direct_and_strict(q,diff,expected):
    net = Fixture(q,diff)
    _, result = _rank_and_inherit(net, None, torch.tensor([[11,27,49]]))
    assert result.tolist() == [expected]


def test_first_two_frames_reset_and_no_look_ahead():
    net = Count(Fixture([2,2,2],[-2,2,2]))
    new = OnsetWriter(net, 1, "cpu")
    x = np.zeros((1,3,48,80), np.uint8)
    with pytest.raises(ValueError):
        new.snapshot()
    new.push(x,[13])
    new.push(x,[27])
    saved = new.snapshot()
    assert saved[2].tolist() == [[0,14]] and not net.calls
    with pytest.raises(ValueError):
        new.push(x,[27])
    new.push(x+8,[30])
    assert saved[2].tolist() == [[0,14]] and saved[0].sum() == 0
    new.reset()
    assert not new.step_count and not new.images.any() and (new.onsets == -1).all()
    new.push(x,[120])
    new.push(x,[134])
    assert all(np.array_equal(a,b) for a,b in zip(saved,new.snapshot()))
    new.push(x+200,[140])
    assert saved[0].sum() == 0
    with pytest.raises(ValueError):
        new.push(x.astype(np.float32),[150])
