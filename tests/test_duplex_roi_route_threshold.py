"""Threshold-boundary CPU fixture through real DuplexEyes and public View classes."""
import asyncio
from dataclasses import replace

import numpy as np
import pytest
import torch

from openskydive.duplex import ViewPrediction
from openskydive.duplex.runtime import DuplexPipeline
from openskydive.duplex.streams import MODES, DuplexEyes, frame_delta_fast
from openskydive.relay import BUTTONS, WIDTH
from openskydive.relay.model import View as RelayView
from tools.duplex_stream_priority_probe import LatestFeed


TARGET = "app_notes"
TARGET_XY, PAGE_XY = (16, 16), (48, 48)
CODES = {TARGET: "A", "page_flip": ">"}


class RelayFixtureAdapter:
    """Only the test vocabulary is adapted; action threshold is public Relay's."""

    def __init__(self, target_score, page_score):
        scores = torch.zeros(len(BUTTONS))
        cells = torch.zeros(len(BUTTONS), dtype=torch.long)
        scores[BUTTONS.index("A")] = target_score
        scores[BUTTONS.index(">")] = page_score
        cells[BUTTONS.index(">")] = WIDTH // 32 + 1
        self.relay = RelayView(scores, cells)

    def score_of(self, target):
        return float(self.relay.scores[BUTTONS.index(CODES[target])])

    def xy_of(self, target):
        row, col = divmod(int(self.relay.cells[BUTTONS.index(CODES[target])]), WIDTH // 32)
        return 32 * col + 16, 32 * row + 16

    def locate(self, target):
        return self.relay.locate(CODES[target])


class Reader:
    def __init__(self, view_type, target_score):
        self.view_type, self.target_score = view_type, target_score
        self.calls = 0

    def see(self, rgb):
        self.calls += 1
        # A 1-value change at the page ROI changes page evidence only.
        page_score = int(rgb[PAGE_XY[1], PAGE_XY[0], 0]) / 100
        if self.view_type == "relay":
            return RelayFixtureAdapter(self.target_score, page_score)
        return ViewPrediction(
            target_scores={TARGET: self.target_score, "page_flip": page_score},
            target_xy={TARGET: TARGET_XY, "page_flip": PAGE_XY},
        )


def image_for(page=90):
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[PAGE_XY[1], PAGE_XY[0], 0] = page
    return rgb


@pytest.mark.parametrize(
    "view_type,target_score,expected_route",
    [
        ("duplex", 0.44, "page_flip"),
        ("duplex", 0.47, TARGET),
        ("relay", 0.44, "page_flip"),
        ("relay", 0.47, "page_flip"),
        ("relay", 0.49, "page_flip"),
        ("relay", 0.50, TARGET),
    ],
)
def test_roi_matches_public_motor_route_at_threshold_boundary(
    view_type, target_score, expected_route
):
    async def scenario():
        feed = LatestFeed()
        mode = replace(
            MODES["duplex_full"], priority_vision=True, priority_watchdog_interval=1
        )
        reader = Reader(view_type, target_score)
        first, second = image_for(90), image_for(91)
        assert not frame_delta_fast(first, second)[0]  # Global gate sees no change.
        async with DuplexEyes(feed, reader, mode) as eyes:
            feed.push(1, first)
            one = await eyes.get(0)
            route, xy = DuplexPipeline._locate_on_view(one.view, TARGET)
            assert route == expected_route
            assert xy == (PAGE_XY if route == "page_flip" else TARGET_XY)
            eyes.set_priority_target(1, TARGET)
            feed.push(2, second)
            two = await eyes.get(0, seq=1)
            assert two.frame.seq == 2
            if expected_route == "page_flip":
                assert not two.cached and two.source_seq == 2
                assert two.view.score_of("page_flip") == pytest.approx(0.91)
                assert reader.calls == 2 and eyes.priority_roi_encodes == 1
            else:
                # Direct target really is the selected action. A page-only
                # change does not allocate additional direct target encodes.
                assert two.cached and two.source_seq == 1
                assert reader.calls == 1
            feed.close()

    asyncio.run(asyncio.wait_for(scenario(), 3))

@pytest.mark.parametrize("view_style", ["legacy", "lower_threshold", "invalid_route"])
def test_route_contract_does_not_guess_action_threshold_or_invalid_xy(view_style):
    class LegacyView:
        # No route discriminator. Both qualified ROIs may be scheduled.
        def __init__(self, prediction):
            self.prediction = prediction

        def score_of(self, target):
            return self.prediction.score_of(target)

        def xy_of(self, target):
            return self.prediction.xy_of(target)

    class LowerThresholdPrediction(ViewPrediction):
        def locate(self, target):
            return super().locate(target, threshold=0.35)

    class InvalidRoutePrediction(ViewPrediction):
        def locate(self, target):
            return TARGET, (float("nan"), 16.0)

    class BoundaryReader:
        def see(self, image):
            target_score = 0.40 if view_style == "lower_threshold" else 0.9
            cls = {
                "legacy": ViewPrediction,
                "lower_threshold": LowerThresholdPrediction,
                "invalid_route": InvalidRoutePrediction,
            }[view_style]
            result = cls(
                target_scores={TARGET: target_score, "page_flip": 0.9},
                target_xy={TARGET: TARGET_XY, "page_flip": PAGE_XY},
            )
            return LegacyView(result) if view_style == "legacy" else result

    async def scenario():
        feed = LatestFeed()
        mode = replace(
            MODES["duplex_full"], priority_vision=True, priority_watchdog_interval=1
        )
        first = image_for(90)
        second = first.copy()
        changed_xy = PAGE_XY if view_style == "legacy" else TARGET_XY
        second[changed_xy[1], changed_xy[0], 0] += 1
        assert not frame_delta_fast(first, second)[0]
        async with DuplexEyes(feed, BoundaryReader(), mode) as eyes:
            feed.push(1, first)
            obs = await eyes.get(0)
            if view_style == "lower_threshold":
                assert DuplexPipeline._locate_on_view(obs.view, TARGET) == (TARGET, TARGET_XY)
            eyes.set_priority_target(1, TARGET)
            feed.push(2, second)
            updated = await eyes.get(0, seq=1)
            if view_style == "invalid_route":
                assert updated.cached and eyes.priority_roi_encodes == 0
            else:
                assert not updated.cached and updated.source_seq == 2
                assert eyes.priority_roi_encodes == 1
            feed.close()

    asyncio.run(asyncio.wait_for(scenario(), 3))