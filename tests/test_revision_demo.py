"""Replay tests run with generated training-independent examples and untrained CPU fixtures."""
from io import BytesIO
from types import SimpleNamespace
from dataclasses import asdict
import json

import numpy as np
from PIL import Image
import pytest
import torch

from openskydive.revision_memory.control import ControlFactory, ControlNet
from openskydive.revision_memory.demo import examples, render
from openskydive.revision_memory.memory import ARMS, FrameModel, Memory
from openskydive.revision_memory.memory_shared import SharedMemory, SharedNet
from openskydive.revision_memory.replay import (
    Archive, EDITS, WRITERS, choices, example, png_bytes, record_branch, record_memory,
)
from openskydive.revision_memory.scenario import Episode, HORIZON


@pytest.fixture(scope="module")
def models():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(102)
        reader = SharedMemory(SharedNet(), "cpu", False)
        control = ControlFactory(ControlNet(), reader, "neural", "cpu")
    yield SimpleNamespace(reader=reader, factory=control)
    torch.set_num_threads(threads)


def test_cases_are_only_new_dev_and_lossless():
    for variant in ("mixed", "single", "repeat"):
        cases = examples(variant)
        assert sorted(h for _, h in cases) == [0, 1, 2, 3]
        for seed, h in cases:
            p = example(seed, h, variant)
            assert p.split == "dev" and p.seed >= 32
            raster = np.array(Image.open(BytesIO(png_bytes(p.frames[2]))))
            assert np.array_equal(raster, p.frames[2].transpose(1, 2, 0))
    with pytest.raises(ValueError):
        example(0, 1, "mixed")
    assert len(set(choices())) == 56


@pytest.mark.parametrize("method", WRITERS)
@pytest.mark.parametrize("variant", ("mixed", "single", "repeat"))
def test_online_capture_cannot_rewrite_cache(models, method, variant):
    p = example(32, 1, variant)
    if variant == "mixed":
        reader = models.reader
    else:
        with torch.random.fork_rng(devices=[]):
            reader = Memory({key: FrameModel() for key in ARMS})
    report, logits = record_memory(p, SimpleNamespace(reader=reader), method)
    keep = reader.select(p.frames, p.elapsed_ms, method)
    assert report["stream"][-1]["keep"] == keep.tolist()
    assert np.allclose(logits, reader.read(p.frames[keep], p.times_ms[keep], p.current))
    assert report["stateBytes"] == 23088
    for idx, data in enumerate(report["stream"]):
        assert max(data["keep"]) <= idx
        assert data["us"] >= 0
        assert (data["scores"] is None) == (idx < 2)


@pytest.mark.parametrize("swap", [True, False])
def test_real_emitted_commands_revision_and_drain(models, swap):
    p = example(35, 2, "mixed")
    _, logits = record_memory(p, models, "learned")
    archive = Archive()
    base = record_branch(p, models.factory, logits, archive, 0, swap)
    for at in EDITS:
        branch = record_branch(p, models.factory, logits, archive, 0, swap, 3, at)
        reference = Episode(p, 0, swap)
        for tick, step in enumerate(branch["frames"][:HORIZON]):
            if tick == at:
                reference.revise(3)
            if tick < at:
                assert step["sent"] == base["frames"][tick]["sent"]
                assert step["result"] == base["frames"][tick]["result"]
            assert archive.image(reference.rgb()) == step["image"]
            assert step["request"] == reference.request
            assert step["guard"] == (step["sent"] != step["proposal"])
            assert len(step["us"]) == 5 and min(step["us"]) >= 0
            raw = archive.outputs[step["result"]]
            assert len(raw["hidden"]) == 40 and len(raw["sensors"]) == 13
            assert int(np.argmax(raw["scores"][step["head"]])) == step["proposal"]
            reference.advance(step["sent"])
        assert branch["verdict"] == asdict(reference.finish())
        assert len(branch["frames"]) == HORIZON+p.lag
        assert branch["frames"][-1]["effect"][0] == HORIZON-1
        assert "sent" not in branch["frames"][-1]
    assert not models.factory.model._forward_hooks and not models.factory.model._forward_pre_hooks


def test_local_template_encodes_embedded_json_safely():
    token = {"probe": "</script><script>alert(1)</script>"}
    html = render(token)
    assert token["probe"] not in html
    start = '<script id="replay" type="application/json">'
    assert json.loads(html.split(start)[1].split("</script>")[0]) == token
    assert "connect-src 'none'" in html and "https://" not in html and "http://" not in html
    for fn in ("fetch(", "XMLHttpRequest", "sendBeacon", "localStorage", "document.cookie"):
        assert fn not in html
