"""Independent two-site pixel check. No information flows back to the producer."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..relay.desk import Scene, render

SIDE = 56
SIZE = SIDE * SIDE * 3


def tile(image, center):
    x, y = center
    r = SIDE // 2
    out = image[y - r : y + r, x - r : x + r]
    require(out.shape == (SIDE, SIDE, 3), "site outside image")
    return out.astype(np.int16)


def judge(errors):
    """Require agreement at both sites; ties or weak evidence remain unknown."""
    require(
        len(errors) == 2
        and all(
            len(pair) == 2
            and all(type(v) is int and 0 <= v <= SIZE * 255 for v in pair)
            for pair in errors
        ),
        "invalid pixel distances",
    )
    for state in range(2):
        if all(
            pair[state] <= 8 * SIZE and pair[1 - state] - pair[state] >= 10 * SIZE
            for pair in errors
        ):
            return state
    return None


def classify(rgb, normal, centers):
    templates = [tile(normal, c) for c in centers]
    # Site 1 should show the reverse ordering of the same pair of icons.
    errors = []
    for j, c in enumerate(centers):
        value = tile(rgb, c)
        errors.append(
            [int(np.abs(value - templates[j ^ state]).sum()) for state in (0, 1)]
        )
    return {"site_l1_sums": errors, "state": judge(errors)}


def check_images(rows, folder: Path):
    """Compute raw integer residuals for every distinct layout/image, including warmup."""
    result = {}
    for r in rows:
        seed = r["seed"]
        rendered, buttons, _ = render(Scene(seed, tick=1))
        centers = [list(buttons[k]) for k in ("A", "B")]
        require(centers == r["expected_centers"], "different sites")
        images = result.setdefault(str(seed), {})
        for frame in r["captures"]:
            key = frame["rgb"]
            if key in images:
                continue
            require(
                type(key) is str
                and len(key) == 64
                and set(key) <= set("0123456789abcdef"),
                "RGB key",
            )
            bgr = cv2.imread(str(folder / "images" / (key + ".png")), cv2.IMREAD_COLOR)
            require(
                bgr is not None and bgr.shape == (HEIGHT, WIDTH, 3),
                "missing or resized RGB",
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            require(sha256(rgb).hexdigest() == key, "unexpected captured pixels")
            images[key] = classify(rgb, rendered, centers)
    return result
