"""Decision replay, ablation and archive contracts. No model weights required."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openskydive.flow import resume, resume_stress
from openskydive.flow import resume_model as rm

DATA = Path(__file__).resolve().parents[1] / "research" / "flow" / "resume.json"


def test_archive_replays_counterfactuals():
    benchmark = json.loads(DATA.read_text(encoding="utf8"))
    stress = json.loads(DATA.with_name("resume_stress.json").read_text(encoding="utf8"))
    resume.verify(benchmark)
    resume_stress.verify(stress)
    for base, repeat in zip(benchmark["runs"], stress["runs"], strict=True):
        assert base["seed"] == repeat["seed"]
        for name, record in repeat["suites"].items():
            assert (
                record["arms"]["full"]["outputs"]
                == base["suites"][name]["arms"]["stack"]["outputs"]
            )


@pytest.mark.parametrize(
    "change", ["rows", "timing", "truth", "count", "control", "calls"]
)
def test_verifier_rejects_inconsistency(change):
    data = json.loads(DATA.read_text(encoding="utf8"))
    group = data["runs"][0]["suites"]["once"]
    if change == "rows":
        data["runs"].pop()
    elif change == "timing":
        group["arms"]["events"]["cpu_step_us_p50_p95"] = [2.0, 1.0]
    elif change == "truth":
        data["evaluation"]["twice"]["truth"][0] = "." * 128
    elif change == "count":
        group["scores"]["stack"]["exact"] += 1
    elif change == "control":
        group["arms"]["events"]["outputs"][0] = "." * 128
    else:
        group["arms"]["stack"]["slow_calls"] += 1
    with pytest.raises(ValueError):
        resume.verify(data)


def test_switching_off_the_stack_only_changes_retrieval():
    x, _ = resume.evaluation()["nested3"]
    end = int(np.flatnonzero(x[0, :, 11])[0])
    net = rm.ResumePolicy(True).eval()
    off = rm.ResumePolicy(False).eval()
    off.load_state_dict(net.state_dict())
    a, b = resume.stream(net), resume.stream(off)
    with torch.inference_mode():
        for obs in torch.from_numpy(x[0, :end]):
            torch.testing.assert_close(a.step(obs), b.step(obs), atol=0, rtol=0)
        assert len(a.parents) == 3 and b.parents is None
        prev = a.parents[-1]
        before = b.slow
        a.step(torch.from_numpy(x[0, end]))
        b.step(torch.from_numpy(x[0, end]))
        assert a.slow is prev and b.slow is before


def test_no_first_visible_credit_for_always_waiting():
    x, y = resume.evaluation()["occluded"]
    results = resume.cases.score(x, y, np.zeros_like(y))
    assert results["paired_resume"] == 32 and results["resume_visible_total"] == 0
    assert results["paired_first_visible"] == results["exact"] == 0
