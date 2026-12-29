"""Synthetic checks at the registered schedule length and on the operational refusal paths."""

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openskydive.desktop_policy.loss import objective
from openskydive.desktop_policy.model import bytes_array
from openskydive.desktop_policy.train import learning_rate
from openskydive.desktop_scale import evidence, protocol, train
from openskydive.desktop_scale.bench import trials
from openskydive.desktop_scale.schedule import schedule


class Population:
    """Only integer metadata. No real split, frame store, instruction or weights are needed."""

    def __init__(self, name, size):
        self.name, self.split = name, "train"
        self.indices = 3 * np.arange(size) + 1
        self.eligible = np.arange(1, size-1) if name == "video" else np.arange(size)
        self.prev = np.arange(-1, size-1)
        self.nxt = np.arange(1, size+1)
        self.nxt[-1] = -1

    def __len__(self):
        return len(self.indices)


def test_full_duration_and_matching_without_images():
    data = {k: Population(k, size) for k, size in protocol.TRAIN_ROWS.items()}
    data["video"] = Population("video", 257)
    table, actions, triples = {}, 0, 0
    assert list(protocol.RUNS) == [(s, a) for s, order in (
        (51271, ["LV", "XU", "X0", "LU", "XV"]), (51272, ["XV", "LU", "X0", "XU", "LV"]))
                                 for a in order]
    for seed, arm in protocol.RUNS:
        plan = schedule(data, arm, 6000, seed)
        stats = plan.stats()
        train.verify_matching(table, seed, arm, f"{seed}/{arm[0]}", stats, [1])
        actions += stats["action_observations"]
        triples += stats["video_triples"]
        n = 47685 if arm.endswith("V") else 82124
        assert stats["unique_actions"] == n
        assert sum(stats["action_observations_by_release"].values()) == 192000
        assert stats["expected_frame_reads"]["video"] == (0 if arm == "X0" else 288000)
        assert (np.diff(np.sort(plan.order, axis=1), axis=1) > 0).all()
        for i in range(0, plan.order.size, n):
            chunk = plan.order.ravel()[i:i+n]
            assert len(np.unique(chunk)) == len(chunk)
        if plan.triples is not None:
            assert (np.diff(np.sort(plan.triples, axis=1), axis=1) > 0).all()
    assert actions == 1920000 and triples == 768000
    assert table["51271/actions/U"] != table["51272/actions/U"]
    assert table["51271/video"] != table["51272/video"]
    with pytest.raises(ValueError, match="drift"):
        train.verify_matching(table, 51271, "LU", "different", stats, [1])


def test_exact_learning_rate_schedule():
    lr = lambda step: learning_rate(step, protocol.STEPS, protocol.WARMUP, protocol.LR)
    assert lr(1) == pytest.approx(.0004 * .105)
    assert lr(180) == pytest.approx(.0004)
    assert lr(6000) == pytest.approx(.00004)
    assert lr(3000) > learning_rate(3000, 3000, 180, .0004)


def test_video_cannot_supply_action_or_pointer_gradients():
    # Every ignored classification and point field is deliberately varied.
    rgb = torch.zeros((1, 224, 384, 3), dtype=torch.uint8)
    target = dict(action=torch.tensor([-100]), point=torch.tensor([True]),
                  xy=torch.tensor([[.41, .17]]), next_rgb=rgb + 255, next_valid=torch.tensor([True]))
    result = dict(action=torch.zeros((1, 9), requires_grad=True),
                  heatmap=torch.zeros((1, 28, 48), requires_grad=True),
                  offsets=torch.zeros((1, 2, 28, 48), requires_grad=True), xy=torch.zeros((1, 2)),
                  change_logits=torch.zeros((1, 14, 24), requires_grad=True))
    result["change"] = result["change_logits"].sigmoid()
    loss, stats = objective(result, rgb, target, torch.ones(9))
    loss.backward()
    assert stats["video_change"] > 0 and stats["agent_change"] == 0
    for key in ("action", "heatmap", "offsets"):
        assert torch.count_nonzero(result[key].grad) == 0
    assert torch.count_nonzero(result["change_logits"].grad) > 0


def test_gradient_elements_counted_once_and_disconnect_refused():
    net = torch.nn.Linear(2, 1)
    audit = train.GradientAudit(net)
    with pytest.raises(ValueError, match="disconnected"):
        audit.observe(net)
    for x, count in (([1., 0.], 2), ([1., 0.], 2), ([0., 1.], 3)):
        net.zero_grad(set_to_none=True)
        net(torch.tensor(x)).sum().backward()
        audit.observe(net)
        assert audit.active() == count


def test_real_trial_counts_pairing_and_cache_order():
    pop = Population("v1", 128 * 3)
    pop.split = "dev"
    pop.sources = pop.groups = np.repeat(np.arange(128), 3)
    pop.tokens = bytes_array([f"Example {i}" for i in pop.sources])
    pop.steps = np.tile([0, 1, 3], 128)
    pop.prev[pop.steps != 1] = -1
    cases = trials(pop)
    grouped = {kind: [x for x in cases if x.scenario == kind] for kind in protocol.SCENARIOS}
    for rows in grouped.values():
        assert len(rows) == len({x.row for x in rows}) == 96
        assert sum(x.cached_first for x in rows) == 48
    assert {x.row for x in grouped["changed"]} == {x.row for x in grouped["steady"]}
    assert all(pop.groups[t.row] != pop.groups[t.instruction] for t in grouped["changed"])
    assert all(pop.steps[x.row] == 0 for x in grouped["reset"])
    assert all(pop.steps[x.row] == 3 for x in grouped["gap"])
    with pytest.raises(ValueError, match="population"):
        trials(pop, split="train")
    with pytest.raises(ValueError, match="insufficient"):
        trials(pop, count=130)


def test_projection_and_reservation_accounting():
    sizes = {k: {"dev": 33} for k in ("v1", "v2", "video")}
    probes = dict(seconds_per_update=.06, action_batch_s=.02, video_batch_s=.03, paired_event_s=.04)
    inputs = {key: {"train_seconds": 9., "probes": probes} for key in protocol.PILOT_ARMS}
    measured = train.projection(inputs, sizes, 3.)
    per_arm = 9 + 5900*.06 + 5*4*.02 + 2*.03 + (4*96 + 12)*.04
    assert measured["nominal_seconds"] == pytest.approx(per_arm*10 + 9.)
    assert measured["projected_seconds"] == pytest.approx(1.15 * (per_arm * 10 + 9.) + 600)
    assert measured["checkpoint_tensor_bytes"] == 5_516_213_424 and measured["admitted"]
    probes["seconds_per_update"] = .24
    assert not train.projection(inputs, sizes, 3.)["admitted"]


def test_budget_expiry_and_memory_refusal_with_fake_counters(monkeypatch):
    now = evidence.utc()
    fake = SimpleNamespace(empty_cache=lambda: None, reset_peak_memory_stats=lambda _: None,
                           max_memory_reserved=lambda _: 7, max_memory_allocated=lambda _: 5,
                           mem_get_info=lambda _: (17, 100))
    monkeypatch.setattr(evidence, "torch", SimpleNamespace(device=lambda name: "mock", cuda=fake))
    monkeypatch.setattr(evidence, "host_memory", lambda: (2, 4))
    clock = SimpleNamespace(time=lambda: now.timestamp(), perf_counter=lambda: 0.)
    monkeypatch.setattr(evidence, "time", clock)
    until = now + timedelta(days=1)
    pilot = evidence.Budget(now, until, pilot=True)
    study = evidence.Budget(now, until)
    assert pilot.remaining == 1800 and study.remaining == 14400
    assert study.check()["device_max_sampled_used_bytes"] == 83
    with pytest.raises(ValueError, match="expired"):
        evidence.Budget(now, now)
    with pytest.raises(ValueError, match="time zone"):
        evidence.parse_time("2026-12-28T10:00:00")
    fake.max_memory_reserved = lambda _: 22 * 1024**3 + 1
    with pytest.raises(MemoryError):
        study.check()
    clock.perf_counter = lambda: study.remaining
    with pytest.raises(TimeoutError):
        study.check()


def test_registration_lock_rejects_drift_even_if_file_is_rehashed(tmp_path):
    path = tmp_path / "lock.json"
    key = protocol.save(path, protocol.protocol())
    evidence.check_plan(path, key)
    with pytest.raises(ValueError, match="unregistered"):
        evidence.check_plan(path, "0" * 64)
    alternate = tmp_path / "different.json"
    other = protocol.save(alternate, {"schema": "other"})
    with pytest.raises(ValueError, match="unregistered"):
        evidence.check_plan(alternate, other)


def test_prefetch_preserves_order_with_one_outstanding_batch(monkeypatch):
    # A synchronous stand-in exercises the production iterator without starting a second CPU thread.
    calls = []

    class Executor:
        def __init__(self, max_workers):
            assert max_workers == 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, index):
            calls.append(index)
            return SimpleNamespace(result=lambda: fn(index))

    monkeypatch.setattr(train, "ThreadPoolExecutor", Executor)
    plan = SimpleNamespace(order=np.arange(8), batch=lambda k: (k, 10-k))
    for step, value in enumerate(train.batches(plan)):
        assert value == (step, 10-step)
        assert calls == list(range(min(step + 2, 8)))


def test_host_memory_counter_is_local_and_nonzero():
    import sys
    if sys.platform == "win32" or sys.platform.startswith("linux"):
        current, peak = evidence.host_memory()
        assert 0 < current <= peak


@pytest.mark.parametrize("size", ["L", "X"])
def test_production_graph_shapes_and_backward_connectivity_without_storage(size):
    from openskydive.desktop_scale.model import ScalePolicy

    with torch.device("meta"):
        net = ScalePolicy(size)
        for b in (1, 32, 48):
            image = torch.empty((b, 224, 384, 3), dtype=torch.uint8)
            pred = net(image, torch.zeros((b, 256), dtype=torch.long), torch.zeros((b, 8, 4)),
                       image, torch.zeros(b, dtype=torch.bool), torch.zeros(b))
            assert pred["action"].shape == (b, 9) and pred["xy"].shape == (b, 2)
            assert pred["heatmap"].shape == (b, 28, 48) and pred["offsets"].shape == (b, 2, 28, 48)
            assert pred["change"].shape == pred["change_logits"].shape == (b, 14, 24)
            assert all(t.is_meta for t in pred.values())
            if b == 48:
                target = dict(action=torch.zeros(b, dtype=torch.long), point=torch.ones(b, dtype=torch.bool),
                              xy=torch.zeros((b, 2)), next_rgb=image, next_valid=torch.ones(b, dtype=torch.bool))
                loss, _ = objective(pred, image, target, torch.ones(9))
                loss.backward()
                assert all(p.grad is not None and p.grad.is_meta for p in net.parameters())
