import numpy as np
import pytest
import torch
from PIL import Image

from openskydive.pilot import ACTIONS, OUT, ROOT
from openskydive.pilot.agent import Pilot
from openskydive.pilot.model import Controller
from openskydive.pilot.read import Reader
from openskydive.pilot.vision import Unreadable, meter


def test_causal_equivalence():
    torch.manual_seed(11)
    net = Controller(torch.randn(12, 6, 32), width=16).eval()
    images = torch.randn(2, 9, 6, 32)
    prev = torch.randint(len(ACTIONS), (2, 9))
    prev[:, 0] = len(ACTIONS)
    with torch.inference_mode():
        x = net.project(images)
        teacher = net(x, prev)
        state = None
        output = []
        for i in range(9):
            logits, state = net.step(x[:, i : i + 1], prev[:, i : i + 1], state)
            output.append(logits)
        torch.testing.assert_close(
            teacher, torch.stack(output, 1), atol=1e-5, rtol=1e-5
        )
        assert state[1].size(1) == 9
        changed = x.clone()
        changed[:, 5:] = torch.randn_like(changed[:, 5:])
        torch.testing.assert_close(
            teacher[:, :5], net(changed, prev)[:, :5], atol=1e-5, rtol=1e-5
        )


def test_meter_responds_to_visible_pixels():
    frame = np.zeros((900, 1440, 3), np.uint8)
    dark = meter(frame)
    frame[782:786, 664:776] = [21, 46, 71]
    pending = meter(frame)
    assert np.any(dark != pending)
    frame[782:786, 664:776] = [70, 224, 197]
    np.testing.assert_array_equal(pending, meter(frame))


@pytest.fixture
def screenshots():
    path = ROOT / "artifacts" / "desktop" / "demos" / "split"
    if not (OUT / "font.npz").exists() or not (path / "000.png").exists():
        pytest.skip("run desktop.collect and pilot.calibrate first")

    def get(i):
        with Image.open(path / f"{i:03d}.png") as im:
            return np.array(im.convert("RGB"))

    return get


def test_read_for_copy(screenshots):
    reader = Reader()
    assert reader.brief(screenshots(0), True) == ("YG-4040", "PW-32", "R4", 10)
    assert reader.lot(screenshots(5), 10)[-1] == 7
    assert reader.lot(screenshots(14), 10)[-1] == 3
    assert reader.document(screenshots(25)) == ("7916", 3)
    assert reader.document(screenshots(40)) == ("9433", 2)
    with pytest.raises(Unreadable):
        reader.document(np.full((900, 1440, 3), 255, dtype=np.uint8))


def test_no_submission_without_code(screenshots):
    agent = Pilot(None, None)
    calls = []
    with pytest.raises(Unreadable):
        agent.execute("dispatch", screenshots(0), lambda: None, calls.append)
    assert not calls
    agent.seal = ("7916", 3)
    agent.execute("amend", screenshots(33), lambda: screenshots(35), calls.append)
    assert agent.seal is None
    assert agent.fields[:3] == ("YG-4040", "PW-32", "R5")


def test_saved_unseen_episode_pixels(screenshots):
    path = OUT / "live" / "split-51013" / "00.png"
    if not path.exists():
        pytest.skip("run pilot.evaluate to save a live rollout")
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    assert Reader().brief(rgb, True)[0].startswith("YG-")
