"""Geometry, order, error paths and evidence binding without historical inference."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import pairwise, permutations
from threading import Barrier, Event

import numpy as np
import pytest
import torch

from openskydive.relay import CLASSES
from openskydive.relay.model import Reader, read_grid
from openskydive.stripe_study import design, run, stripes, workers


@pytest.mark.parametrize("n,work", [(1, 30), (2, 36), (3, 42), (4, 48)])
def test_every_column_gets_the_full_receptive_field(n, work):
    blocks = stripes.pieces(n)
    assert sum(b.right - b.left for b in blocks) == work
    keep = []
    for block in blocks:
        for col in range(block.first, block.last):
            keep.append(col)
            assert block.left * 16 <= max(0, col * 16 - 45)
            assert block.right * 16 > min(479, col * 16 + 45)
    assert keep == list(range(30))


def test_negative_control_cuts_out_contributing_pixels():
    parts = stripes.pieces(4, omit_halo=True)
    assert sum(b.right - b.left for b in parts) == 30
    assert parts[1].left * 16 > parts[1].first * 16 - 45
    with pytest.raises(ValueError):
        stripes.pieces(3, omit_halo=True)


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "2", 5, None])
def test_unregistered_partition(bad):
    with pytest.raises(ValueError):
        stripes.pieces(bad)


@pytest.mark.parametrize("layer", [0, 1, 2, 6, 24])
def test_different_receptive_field_or_normalization_is_rejected(layer):
    with torch.random.fork_rng(devices=[]):
        m = Reader()
        with pytest.raises(ValueError):
            stripes.geometry(m)
        assert stripes.geometry(m.eval()) == (16, 45)
        if layer % 3 == 0:
            m.body[layer].stride = (1, 2)
        elif layer % 3 == 1:
            m.body[layer].running_var = None
        else:
            m.body[layer] = torch.nn.Softmax2d().eval()
        with pytest.raises(ValueError):
            stripes.geometry(m)


@torch.inference_mode()
def test_full_logits_then_pool_once_on_synthetic_input():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(57129)
        m = Reader().eval().to(memory_format=torch.channels_last)
        x = torch.randint(0, 256, (1, 288, 480, 3), dtype=torch.uint8)
        baseline = m(x)
        prior = x.clone()

        def synthetic(piece):
            return m(piece), piece.shape[2]

        for n in (2, 3, 4):
            grid, widths = stripes.forward(x, n, synthetic)
            assert widths == [(b.right - b.left) * 16 for b in stripes.pieces(n)]
            torch.testing.assert_close(grid, baseline, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                read_grid(grid).values, read_grid(baseline).values
            )
        broken, _ = stripes.forward(x, 4, synthetic, omit_halo=True)
        assert (broken - baseline).abs().max() > 1e-6
        assert torch.equal(x, prior)


def test_parallel_assembly_is_in_spatial_order():
    x = torch.zeros((1, 288, 480, 3), dtype=torch.uint8)
    x[0, 0, ::16, 0] = torch.arange(30)
    barrier = Barrier(4, timeout=5)

    def worker(inp):
        assert torch.is_inference_mode_enabled()
        value = inp[0, 0, ::16, 0].float()
        barrier.wait()
        return value.view(1, 1, 1, -1).expand(1, CLASSES, 18, -1), int(value[0])

    with ThreadPoolExecutor(max_workers=3) as executor:
        output, firsts = stripes.forward(x, 4, worker, executor)
    assert firsts == [0, 6, 12, 18]
    assert output[0, 0, 0].tolist() == list(range(30))


@pytest.mark.parametrize("owner_fails", [True, False])
def test_error_drains_already_submitted_work(owner_fails):
    x = torch.zeros((1, 288, 480, 3), dtype=torch.uint8)
    x[0, 0, 0, 0] = 1
    barrier = Barrier(2, timeout=5)
    done = Event()

    def worker(inp):
        barrier.wait()
        if bool(inp[0, 0, 0, 0]) == owner_fails:
            raise ArithmeticError("intentional")
        done.set()
        return torch.zeros((1, CLASSES, 18, 18)), None

    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ArithmeticError, match="intentional"):
            stripes.forward(x, 2, worker, executor)
        assert done.is_set()


def test_reject_bad_input_and_bad_partial_logits():
    x = torch.zeros((1, 288, 480, 3), dtype=torch.uint8)
    for other in [x.float(), x[:, :, :-1], x.transpose(1, 2), x.expand(2, -1, -1, -1)]:
        with pytest.raises(ValueError):
            stripes.forward(other, 2, None)
    with pytest.raises(ValueError):
        stripes.forward(x, 2, lambda _: (torch.zeros((1, CLASSES, 18, 30)), None))
    with pytest.raises(ValueError):
        workers.threads("X2")


def test_canonical_grid_bytes_are_deduplicated_and_exclusive(tmp_path):
    tensor = torch.arange(30 * 18 * 30, dtype=torch.float32).view(1, 30, 18, 30)
    scores, cells = read_grid(tensor)
    digest = sha256(tensor.numpy().astype("<f4").tobytes()).hexdigest()
    items = [
        ({"arm": arm}, (grid, scores[0], cells[0]))
        for arm, grid in zip(
            ("H", "P2"),
            (tensor, tensor.contiguous(memory_format=torch.channels_last)),
            strict=True,
        )
    ]
    saved = run.store(items, tmp_path, set())
    assert [x["grid"] for x in saved] == [digest, digest]
    assert list(tmp_path.iterdir()) == [tmp_path / (digest + ".f32")]
    assert len((tmp_path / (digest + ".f32")).read_bytes()) == 64800
    with pytest.raises(FileExistsError):
        run.store(items, tmp_path, set())
    for bad in [tensor[:, :, :, :20], tensor.half(), tensor * float("nan")]:
        with pytest.raises(ValueError):
            run.grid_bytes(bad)


def test_vision_handoff_measures_the_entire_path_without_a_real_model():
    clock = workers.stopwatch()

    def worker(x):
        assert torch.is_inference_mode_enabled()
        return torch.zeros(1, CLASSES, 18, x.shape[2] // 16), {"width": x.shape[2]}

    rgb = np.zeros((576, 960, 3), dtype=np.uint8)
    end = 0
    with workers.pool(clock) as (v, h, pool_ns):
        assert pool_ns > 0
        for a, total in zip(design.ARMS, (30, 48, 36, 42, 48, 30), strict=True):
            rec, (grid, scores, cells) = workers.measure(a, rgb, worker, v, h, clock)
            assert rec["arm"] == a
            assert len(rec["times"]) == 6 and sorted(rec["times"]) == rec["times"]
            assert rec["times"][0] >= end
            end = rec["times"][-1]
            assert sum(t["width"] for t in rec["workers"]) == 16 * total
            assert grid.shape == (1, CLASSES, 18, 30)
            assert cells.tolist() == [0] * 29
            torch.testing.assert_close(scores, torch.full((29,), 1 / 30))


def test_every_position_and_directed_neighbor_per_rgb():
    keys = ["g", "b", "c", "d", "a", "f", "e"]
    rows = list(design.order(keys))
    assert [r[:2] for r in rows[:3]] == [(-1, k) for k in "abc"]
    by_key = defaultdict(list)
    for r, k, arms in rows[3:]:
        assert r == len(by_key[k])
        by_key[k].append(arms)
    assert set(by_key) == set(keys)
    for orders in by_key.values():
        assert len(orders) == 6
        assert all(set(a) == set(design.ARMS) for a in zip(*orders, strict=True))
        assert sorted(t for a in orders for t in pairwise(a)) == sorted(
            permutations(design.ARMS, 2)
        )
    with pytest.raises(ValueError):
        design.schedule(keys)
    with pytest.raises(ValueError):
        list(design.order(keys + keys))


def test_original_public_cohort_and_pinned_order():
    _, samples = design.records()
    assert len(samples) == 328
    assert Counter(d["layout"] for d in samples.values()) == dict(
        enumerate((51, 59, 51, 56, 60, 51), 416332)
    )
    jobs = design.schedule(samples)
    assert len(jobs) == 1971
    assert all(
        design.reader_study.DESIGN[d["batch"]][0] == "H" for d in samples.values()
    )


@pytest.mark.parametrize("occupied", ["PRIVATE", "FOLDER"])
def test_single_use_before_preflight(tmp_path, monkeypatch, occupied):
    monkeypatch.setattr(run, "FOLDER", tmp_path / "run")
    monkeypatch.setattr(run, "PRIVATE", tmp_path / "trace")
    getattr(run, occupied).mkdir()
    with pytest.raises(ValueError, match="occupied"):
        run.supervise("unused")
