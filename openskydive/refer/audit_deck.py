"""Independent Refer visual holdout and exact-pixel audit, no classifier imports."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations

import numpy as np

from . import canvas

STYLES = ("challenge", "default")


def waves(key, i):
    """Seven motifs share a smooth wash and family of continuous sinuous strokes."""
    rng = np.random.default_rng(np.random.SeedSequence([key, i, 9137]))
    yy, xx = np.mgrid[0:96, 0:96] / 95.
    angle = rng.uniform(-np.pi, np.pi)
    u = (xx-.5)*np.cos(angle) - (yy-.5)*np.sin(angle) + .5
    v = (xx-.5)*np.sin(angle) + (yy-.5)*np.cos(angle) + .5
    tint = rng.uniform(0, 80, 3)
    wash = 151 + tint + 28 * v[..., None] - tint * u[..., None] * .35
    pigment = rng.uniform(24, 145, size=(3, 3))
    pigment[1] += 87
    frequency = rng.uniform(4, 9, size=3)
    picture = []
    for _ in range(7):
        rgb = wash.copy()
        for j, f in enumerate(frequency):
            curve = (j + 1) * .25 + rng.uniform(-.10, .10)
            curve += rng.uniform(.08, .21) * np.sin(u*f + rng.uniform(-np.pi, np.pi))
            curve += .05 * np.cos(u*10 + rng.uniform(0, 6))
            distance = v - curve
            width = rng.uniform(.04, .12)
            stroke = np.clip((width - np.abs(distance)) * 70, 0, 1)[..., None]
            color = pigment[j] + 34*np.sin(u*4)[..., None]
            rgb = rgb*(1-stroke) + color*stroke
            rim = np.exp(-((distance-width-.025)/.012)**2)[..., None]
            rgb = rgb*(1-rim) + 247*rim
        picture.append(np.clip(rgb.reshape(32, 3, 32, 3, 3).mean((1, 3)), 0, 255).astype(np.uint8))
    return np.stack(picture)


def material(style, i, nonce):
    if style not in STYLES:
        raise ValueError("Unregistered style")
    split = "dev" if nonce is None else "formal"
    key = canvas._key(i, split, nonce)
    return (waves if style == "challenge" else canvas._illustrations)(key, i)


def scene(style, i, nonce, case, flip, patches=None):
    if patches is None:
        patches = material(style, i, nonce)
    return canvas.make_scene(i, "dev" if nonce is None else "formal", case, flip,
                             nonce=nonce, patches=patches)


def fingerprint(array):
    return sha256(array.tobytes(order="C")).hexdigest()


def frame_id(frame):
    return [fingerprint(arr) for arr in (frame.before, frame.proposals, frame.overlay, frame.now)]


def pixel_sets(split, n, nonce=None):
    thumbnails, frames = set(), set()
    for i in range(n):
        if split in STYLES:
            patches = material(split, i, nonce)
            name = "formal" if nonce is not None else "dev"
        else:
            name = split
            patches = canvas._illustrations(canvas._key(i, name, nonce), i)
        redraw = canvas._redraw(patches, canvas._key(i, name, nonce), i)
        for arr in [*patches, *redraw]:
            thumbnails.add(fingerprint(arr))
        for case in canvas.CASES:
            obj = canvas.make_scene(i, name, case, False, nonce=nonce, patches=patches)
            frames.update(fingerprint(arr) for arr in (obj.frame.before, obj.frame.now))
    if len(thumbnails) != n*14 or len(frames) != n*(len(canvas.CASES)+1):
        raise ValueError(f"Duplicate thumbnails or scenes within {split}")
    return {"thumbnails": thumbnails, "frames": frames}


def intersections(deck):
    sets = {name: pixel_sets(name, n) for name, n in canvas.SIZES.items() if name != "formal"}
    for style in STYLES:
        sets[style] = pixel_sets(style, canvas.SIZES["formal"], int(deck[style]))
    summary = {name: {key: {"distinct": len(values),
                            "sha256": sha256("".join(sorted(values)).encode()).hexdigest()}
                      for key, values in record.items()} for name, record in sets.items()}
    counts = {f"{a}/{b}": {key: len(values & sets[b][key]) for key, values in sets[a].items()}
              for a, b in combinations(sets, 2)}
    return {"sets": summary, "overlap": counts}
