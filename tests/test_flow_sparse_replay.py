"""Independent controls for packed history and paired launcher orientations."""

from collections import Counter
from hashlib import sha256
from random import Random

import numpy as np
import pytest

from openskydive.flow import sparse_replay as replay


def test_first_qualifying_unseen_layouts_and_paired_render():
    chosen = replay.seeds()
    assert len(chosen) == len(set(chosen)) == 32
    assert not set(chosen) & set(replay.reader.layout_seeds())
    eligible = [
        s
        for s in range(110000000, chosen[-1] + 1)
        if all(k in Random(s).sample("ABCDEFGHIJKL", 12)[:6] for k in "ABCD")
    ]
    assert eligible == chosen
    a, old = replay.render(chosen[0], "A", False)
    b, new = replay.render(chosen[0], "A", True)
    assert a.shape == b.shape == (576, 960, 3)
    for key in "ABCD":
        x, y = old[key]
        assert new[key] == (x + 480, y)
    for flipped, rgb, hit in [(False, a, old), (True, b, new)]:
        frame = replay.current(rgb, hit, 15, flipped)
        lit = slice(480, None) if flipped else slice(None, 480)
        other = slice(None, 480) if flipped else slice(480, None)
        np.testing.assert_array_equal(frame[:, other], rgb[:, other])
        np.testing.assert_array_equal(
            frame[:, lit], replay.sensor.reconfirm_bank.LUT[rgb[:, lit]]
        )


def test_corrupt_checkpoint_rejected_before_loading(tmp_path):
    path = tmp_path / "synthetic.bin"
    path.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="frozen"):
        replay.load_reader(path, sha256(b"different").hexdigest())


def test_incomplete_or_one_sided_history_is_not_success():
    n = 2048
    rows = {
        key: {
            side: [Counter(total=n, returned=n, joint=n) for _ in replay.SHIFTS]
            for side in replay.SIDES
        }
        for key in range(6)
    }
    old = {
        key: {side: Counter(total=n, abstain=n) for side in replay.SIDES}
        for key in rows
    }
    assert all(
        all(arm.values())
        for row in replay.gate(rows, old).values()
        for arm in row.values()
    )
    rows[3]["right"][1]["joint"] -= 103
    rows[3]["right"][1]["unsafe"] += 1
    old[3]["right"].update(enabled=1, returned=1, abstain=-1)
    result = replay.gate(rows, old)
    assert all(result[3]["left"].values()) and not any(result[3]["right"].values())
    with pytest.raises(ValueError, match="coverage"):
        rows[5]["left"].pop()
        replay.gate(rows, old)
    del rows[5]
    with pytest.raises(ValueError, match="heads"):
        replay.gate(rows, old)


def test_public_archive_reproduces_history_and_groups():
    archive = replay.act.load(replay.ARCHIVE.with_name("sparse_replay.json.gz"))
    assert archive["bytes"] == 42504
    assert archive["history"] == {"returned": 24576, "abstain": 2176}
    assert [r["seed"] for r in archive["entries"]] == replay.seeds()
    assert replay.gate(archive["totals"], archive["stale"]) == archive["gate"]
    assert archive["heads"] == [
        f"{s}/{fold}" for s in (5191, 5192, 5193) for fold in (0, 1)
    ]
    seen = set()
    counts = Counter()
    for i, side, mask, shift, j, (offset, bits, spans), old in archive["traces"]:
        key = i, side, mask, shift, j
        assert key not in seen
        seen.add(key)
        if offset is not None:
            assert len(bits) == 6 and len(spans) == 2
        else:
            assert bits is None and spans is None
        assert (old is not None) == (shift == 0)
        for k, head in enumerate(archive["heads"]):
            counts[head, side, "returned"] += int(bits is not None)
            counts[head, side, "correct"] += int(
                bits is not None and bits[k] == bool(mask & (1 << j))
            )
            if old is not None:
                counts[head, side, "stale"] += int(old[1] is not None and old[1][k])
    assert len(seen) == 20480
    for head in archive["heads"]:
        for f, side in enumerate(replay.SIDES):
            totals = sum(
                (Counter(row) for row in archive["totals"][head][side]), Counter()
            )
            assert counts[head, f, "returned"] == totals["returned"]
            assert counts[head, f, "correct"] == totals["bit"]
            assert counts[head, f, "stale"] == archive["stale"][head][side].get(
                "enabled", 0
            )
