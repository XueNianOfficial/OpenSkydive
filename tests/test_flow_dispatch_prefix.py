"""What evidence could have reached the controller before the deadline?"""

import pytest

from openskydive.flow.dispatch_prefix import reason


def sample(*captures, loss=0):
    r = {
        "pop": 10,
        "slot": 0,
        "scene": "bounce",
        "loss": loss,
        "stop": 40,
        "arms": {"refresh8": {"scheduled_ms": 10}},
    }
    plan = {
        "effects": [[3, 5]],
        "timing": {"captures": captures},
        "images": {
            "bounce": ["origin" if s >= 18 else "spare" for s, _, _ in captures],
            "move": ["spare" for _ in captures],
        },
    }
    return r, plan


@pytest.mark.parametrize(
    "start,fast,slow,label",
    [
        (18, 2, None, "distinguishable"),
        (18, 3, None, "in_flight"),
        (18, 5, 2, "distinguishable"),
        (20, 3, None, "in_flight"),
        (21, 1, None, "no_capture"),
        (17, 1, None, "no_capture"),
    ],
)
def test_separate_capture_and_delivery(start, fast, slow, label):
    assert reason(*sample((12, 3, None), (start, fast, slow))) == label


def test_no_difference_before_return_and_drop_both_channels():
    assert reason(*sample((18, 1, 2), loss=1)) == "dropped"
    assert reason(*sample((18, 1, 2), (19, 4, None), loss=1)) == "in_flight"
    row, plan = sample((12, 3, None), (18, 2, None))
    plan["images"]["bounce"][0] = "altered"
    with pytest.raises(ValueError, match="contrast"):
        reason(row, plan)
    plan["effects"][0] = [4, 9]
    with pytest.raises(ValueError, match="precede"):
        reason(row, plan)
    with pytest.raises(ValueError, match="outside"):
        reason({**row, "scene": "move"}, plan)
