"""Reader-focused checks. No formal data, weights, GPU or desktop required."""
from io import BytesIO

import numpy as np
import pytest
import torch

from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.memory_dev_reader import compare, count_parameters
from openskydive.revision_memory.memory_episode import make_episode
from openskydive.revision_memory.memory_fit_reader import augment, initialize, objective, schedule
from openskydive.revision_memory.memory_reader import (
    READER_ARMS, READER_FORMAT, Reader, load_reader,
)


@pytest.fixture(scope="module")
def arms():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield initialize(574)
    torch.set_num_threads(prior)


def test_seed_pairing_and_module_sizes(arms):
    for key in ("relative", "flat"):
        assert all(torch.equal(arms[key+"_aug"].state_dict()[k], v)
                   for k, v in arms[key].state_dict().items())
    assert all(torch.equal(v, arms["flat"].trunk.state_dict()[k])
               for k, v in arms["relative"].trunk.state_dict().items())
    counts = count_parameters({k: Reader(v) for k, v in arms.items()})
    assert counts["flat"]["loaded"] == 59579
    assert abs(counts["relative"]["loaded"]-counts["flat"]["loaded"]) < 10
    assert counts["relative"]["direction_path"] < counts["relative"]["loaded"]


def test_augmentation_uses_family_level_draws():
    (rows, shift, gain, bias), digests = schedule(518, 2, 3)
    assert digests == schedule(518, 2, 3)[1] and digests != schedule(519, 2, 3)[1]
    assert np.all(np.diff(rows.numpy().reshape(2, 3, 4), axis=2) == 1)
    assert torch.all(shift.abs() <= 2) and torch.all(bias.abs() <= 5)
    assert torch.all((gain >= .94) & (gain <= 1.06))
    image = torch.arange(18, dtype=torch.uint8).reshape(1, 1, 3, 2, 3)*14
    pixels = image.repeat(8, 3, 1, 1, 1)
    moves = torch.tensor([[1, -1], [-1, 0]])
    gains = torch.tensor([[1., 1., 1.], [1., 1.04, .96]])
    offsets = torch.tensor([[0., 0., 0.], [0., -3., 1.]])
    result = augment(pixels, moves, gains, offsets)
    assert torch.equal(result[0], result[3]) and torch.equal(result[4], result[7])
    assert torch.equal(result[:, 0], result[:, 2])
    assert torch.equal(result[0, 0, :, 0], image[0, 0, :, 1, [0, 0, 1]])
    assert torch.equal(result[4, 0, 0, 1], image[0, 0, 0, 1, [1, 2, 2]])
    assert torch.equal(augment(pixels, moves*0, gains*0+1, offsets*0), pixels)


def test_direction_moment_alone_reverses_under_mirror(arms):
    model = arms["relative"]
    scores = torch.zeros((3, 1, 6, 10))
    scores[0, 0, 2, 1] = 20.
    scores[1, 0, 4, 8] = 20.
    output = model.direction_from_map(scores)
    assert output[0].argmax() == 0 and output[1].argmax() == 1
    assert torch.allclose(output[2], torch.zeros(2), atol=1e-6)
    assert torch.allclose(model.direction_from_map(scores.flip(-1)), output.flip(-1), atol=1e-6)


@pytest.mark.parametrize("arm", READER_ARMS)
def test_reader_ignores_timestamp_magnitude_and_activates_expected_gradients(arms, arm):
    p = make_episode(9, 1, "train")
    net = arms[arm]
    reader = Reader(net)
    idx = list(p.cue_indices)
    cache, times = p.frames[idx], p.times_ms[idx]
    logits = reader.read(cache, times, p.current)
    assert logits.shape == (2, 2) and np.isfinite(logits).all()
    assert np.array_equal(reader.read(cache, times+100000, p.current), logits)
    assert np.allclose(reader.read(cache[::-1], times, p.current), logits[::-1])
    with pytest.raises(ValueError):
        reader.read(cache, times[::-1], p.current)
    with pytest.raises(ValueError):
        reader.read(p.frames[:3], p.times_ms[:3], p.current)
    raw = torch.from_numpy(np.concatenate([p.frames, p.current[None]], axis=0)[None])
    truth = torch.full((1, len(p.frames)), -1, dtype=torch.long)
    for indices, side in zip(p.evidence, p.sides):
        truth[0, list(indices)] = side
    net.zero_grad(set_to_none=True)
    value, parts = objective(net, raw, truth)
    assert torch.isfinite(value) and parts.shape == (2,)
    value.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())
    assert np.allclose(net(torch.from_numpy(cache[None]), torch.from_numpy(p.current[None]))[1][0]
                       .detach().numpy(), logits)


def test_readout_loader_and_unchanged_control_adapter(arms):
    buffer = BytesIO()
    torch.save({"format": READER_FORMAT, "nets": {k: v.state_dict() for k, v in arms.items()}}, buffer)
    buffer.seek(0)
    reader = load_reader(buffer, "relative_aug")
    p = make_episode(1, 2, "dev")
    idx = list(p.cue_indices)
    cache = p.frames[idx]
    times = p.times_ms[idx]
    scores = reader.read(cache, times, p.current)
    with torch.random.fork_rng(devices=[]):
        factory = ControlFactory(ControlNet(), reader, "neural", "cpu")
    controller = factory(cache, times, 0)
    action = controller(p.current, 0, 0)
    controller.revise(1)
    controller(p.current, 50, action)
    assert np.array_equal(scores, controller.batch.logits[0])


def test_paired_recovery_and_damage_counts():
    assert compare([True, True, False, False], [True, False, True, False]) == {
        "n": 4, "retained": 1, "gained": 1, "lost": 1, "both_wrong": 1}
