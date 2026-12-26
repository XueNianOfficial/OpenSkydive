"""Online vs recorded event routing and independent frozen counts."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from openskydive.flow import activation as act
from openskydive.flow.resume_model import ResumePolicy


def partial():
    obs = np.zeros((1, 7, 12), np.float32)
    obs[:, :, 0] = 1
    obs[:, 0, 8] = obs[:, 2, 9] = obs[:, 5, 11] = 1
    times = np.array([[0, 7100, 8200, 11500, 22900, 26000, -1]])
    sources = np.array([[0, 3000, 3000, -1, 21000, 26000, -1]])
    packed = obs, times, sources
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(70)
        model = ResumePolicy(True).eval()
    return model, packed


def test_command_and_source_are_distinct_controls_and_suffix_is_not_visible():
    net, packed = partial()
    episodes = act.episodes(*packed)
    assert len(episodes[0]) == 6
    run = act.infer(net, episodes)
    _, masks = act.validate_codes(*packed, run["steps"])
    for mode, indices in {
        "skip": [1],
        "masked": [1],
        "ignore_command": [1, 2, 5],
        "ignore_source": [1, 3, 4],
        "blind": [1, 2, 3, 4, 5],
    }.items():
        assert np.flatnonzero(masks[mode][0]).tolist() == indices
    prefix = act.infer(net, [episodes[0][:4]])
    for name in act.ARMS:
        assert prefix["steps"][name][0] == run["steps"][name][0][:8]


def test_archive_cannot_change_route_flags_actions_or_lengths():
    net, packed = partial()
    codes = act.infer(net, act.episodes(*packed))["steps"]

    def corrupt(at, mask):
        damaged = deepcopy(codes)
        buf = bytearray.fromhex(damaged["skip"][0])
        buf[at] ^= mask
        damaged["skip"][0] = buf.hex()
        return damaged

    for at, mask in [(0, 16), (1, 8), (1, 1), (1, 32), (2, 8)]:
        with pytest.raises(ValueError):
            act.validate_codes(*packed, corrupt(at, mask))
    codes["masked"][0] += "00"
    with pytest.raises(ValueError):
        act.validate_codes(*packed, codes)


def test_recompute_decisions_and_metrics_from_archive():
    archive = act.load(act.ARCHIVE.with_name("activation.json.gz"))
    report, _, _ = act.execute(archive)
    assert len(report["runs"]) == 3
    first = act.totals(report["runs"][0])
    # Counts from a separate prefit scorer over frozen deadline outputs.
    full = first["full"]
    assert (
        full["decisions"],
        full["correct"],
        full["false_actions"],
        full["wrong_target"],
    ) == (79224, 1055, 188, 0)
    assert (full["within_30ms"], full["all_resumes"], full["all_opportunities"]) == (
        125,
        242,
        346,
    )
    assert first["skip"]["reused"] == 46978
    assert first["skip"]["reused_age_over_30ms"] == 8440
    assert first["blind"]["missed_commands"] == 4636
    for run in report["runs"]:
        stats = act.totals(run)
        assert stats["masked"]["executed"] == stats["full"]["decisions"]
        for name in ("skip", *act.LIMITS):
            assert stats[name]["missed_commands"] == 0
            assert (
                stats[name]["reused"] + stats[name]["executed"]
                == stats[name]["decisions"]
            )


def test_both_timing_files_cover_the_same_first_pair_and_recorded_decisions():
    # Recreate both fingerprints from frozen actions without refitting a GRU.
    import hashlib

    from openskydive.flow import activation_timing as timing
    from openskydive.flow import deadlines, delivery

    seed, visual, _, tracks = next(deadlines.experiments())
    run = act.load(act.ARCHIVE.with_name("activation.json.gz"))["runs"][0]
    assert run["seed"] == seed
    inputs = []
    digest = hashlib.sha256()
    for world, x, _ in delivery.worlds():
        obs = delivery.visual(x, visual)
        for name, track in tracks.items():
            packed = act.build(obs, track, "arrival")
            pair = act.episodes(*packed)[:2]
            inputs.extend(pair)
            codes = run["groups"][f"{world}/{name}"]["steps"]
            for i in range(2):
                for mode in timing.MODES:
                    policy = "full" if mode == "raw" else mode
                    digest.update(bytes.fromhex(codes[policy][i]))
    assert len(inputs) == 18
    for archive in ("activation_timing", "activation_retiming"):
        data = act.load(act.ARCHIVE.with_name(f"{archive}.json.gz"))
        assert data["inputs"] == timing._inputs(inputs)
        assert data["decisions"] == digest.hexdigest()
        order = [
            (r, i, m)
            for r in range(timing.ROUNDS)
            for i in range(len(inputs))
            for m in timing.order(i, r)
        ]
        for key, (r, i, m, t) in zip(order, data["samples"], strict=True):
            assert key == (r, i, m)
            assert len(t) == len(inputs[i]) and all(
                type(v) is int and v >= 0 for v in t
            )
