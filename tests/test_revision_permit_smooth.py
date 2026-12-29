"""Numerical checks of the single smooth-training contrast without fitting."""
import math

import pytest
import torch

from openskydive.revision_memory.permit import MODELS, PixelNet
from openskydive.revision_memory.permit_smooth import field, pooled
from openskydive.revision_memory.permit_train import family


@pytest.mark.parametrize("arm", MODELS)
def test_endpoints_and_sign_match_explicit_pooling(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        m = PixelNet(arm)
    images, _ = family(27, "train")
    screens = torch.tensor(images)
    x, init = screens[1:], screens[0:1].expand(4,-1,-1,-1)
    scores = field(m,x,init)
    sign = -1 if arm == "locked" else 1
    assert torch.equal(sign * m(x,init), scores.amax(1))
    for step,tau in ((0,.2),(255,.02)):
        y = sign * pooled(m,x,init,step)
        expected = tau * (scores.double()/tau).exp().mean(1).log()
        assert torch.allclose(y.double(), expected, atol=2e-6, rtol=0)
        assert (y <= scores.amax(1) + 2e-6).all()
        assert (y >= scores.amax(1) - tau*math.log(3840) - 2e-6).all()
        y.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters())
