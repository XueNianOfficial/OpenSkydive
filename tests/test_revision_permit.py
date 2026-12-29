"""No checkpoints or holdouts required."""
import hashlib
import json

import numpy as np
import pytest
import torch

from openskydive.revision_memory.permit import (FORMAT, MODELS, SEEDS, Gate, PixelNet, load_permit)
from openskydive.revision_memory.permit_train import family


def test_quadruple_keeps_reference_and_same_visual_intervention():
    for domain, sample in (("train", 0), ("train", 191), ("dev", 384), ("dev", 415)):
        images, targets = family(sample, domain)
        assert np.array_equal(images, family(sample, domain)[0])
        assert targets.tolist() == [0, 1, 0, 1]
        assert images.shape == (5, 3, 48, 80)
        strip = (images[1] != images[2]).any(0)
        extra = (images[1] != images[3]).any(0)
        assert strip.sum() == extra.sum() == 35 and not np.any(strip & extra)
        assert np.array_equal(strip, (images[3] != images[4]).any(0))
        assert np.array_equal(extra, (images[2] != images[4]).any(0))
        assert np.array_equal(images[0][:, extra], images[1][:, extra])
    with pytest.raises(ValueError):
        family(192, "train")


def test_veto_does_not_introduce_or_change_non_release_commands():
    rgb = np.zeros((10, 3, 48, 80), np.uint8)
    before = rgb.copy()
    before[:, :, 4, 40] = [176, 121, 35]
    rgb[5:, :, 4, 40] = [53, 224, 111]
    commands = np.tile(np.arange(5), 2)
    times = np.repeat([6, 7], 5)
    sensor = np.repeat([-1., 0.], 5)
    for arm in ("tick7", "sensor", "pixel", "green", "transition"):
        gate = load_permit(None, arm)
        out = gate.filter(commands, rgb, before, times, sensor)
        assert out.tolist() == [0, 1, 2, 0, 4, 0, 1, 2, 3, 4]
        assert not np.shares_memory(out, commands)
    assert np.array_equal(commands, Gate("none").filter(commands, rgb, None, None, None))
    with pytest.raises(ValueError):
        Gate("sensor")(rgb, before, times, np.full(10, np.nan))
    with pytest.raises(ValueError):
        Gate("missing")


def test_transition_rejects_identical_green_patch_and_uses_aligned_history():
    a = np.zeros((1, 3, 48, 80), np.uint8)
    b = a.copy()
    a[0, :, 17, 14] = [176, 121, 35]
    b[0, :, 17, 13] = [53, 224, 111]
    assert Gate("green")(b, None, None, None)[0]
    assert not Gate("transition")(b, a, None, None)[0]
    assert Gate("transition")(np.roll(b, 1, 3), a, None, None)[0]
    # uint8 subtraction would spuriously accept this red field.
    b[:, 0] = 255
    assert not Gate("green")(b, None, None, None)[0]


def test_max_pooling_monotonicity_and_single_image_sign_flip():
    x, _ = family(91, "train")
    current = torch.tensor(x[3:])
    before = torch.tensor(x[:1]).repeat(2, 1, 1, 1)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(SEEDS[0])
        rgb, locked, pair = (PixelNet(name) for name in MODELS)
        locked.load_state_dict(rgb.state_dict())
        assert [sum(p.numel() for p in n.parameters()) for n in (rgb, locked, pair)] == [41, 41, 65]
        assert torch.equal(rgb(current), -locked(current))
        assert rgb(current)[0] >= rgb(current)[1] - 1e-6
        assert torch.equal(rgb(current, before), rgb(current))
        assert torch.allclose(pair(current, before), pair(current.roll(7, 3), before.roll(7, 3)))


def test_three_members_and_checkpoint_integrity(tmp_path):
    lock = "sample"
    meta = dict(format=FORMAT, lock=lock, seeds=SEEDS, weights={})
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            file = tmp_path/f"{seed}.pt"
            nets = {a:PixelNet(a).state_dict() for a in MODELS}
            torch.save(dict(format=FORMAT, seed=seed, lock=lock, nets=nets), file)
            meta["weights"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (tmp_path/"trained.json").write_text(json.dumps(meta), encoding="utf-8")
    data, _ = family(7, "train")
    current, ref = data[1:], np.broadcast_to(data[:1], data[1:].shape)
    for name in MODELS:
        gate = load_permit(tmp_path, name)
        votes = gate.members(current, ref)
        assert votes.shape == (3, 4)
        assert np.allclose(votes.mean(0), gate.probability(current, ref, None, None))
        assert np.array_equal(votes.mean(0) >= .5, gate(current, ref, None, None))
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_permit(tmp_path, "pair")
