"""Synthetic, scrollable courier panel. Used by environment and training only."""

import random

import numpy as np
from PIL import Image, ImageDraw

TILE = 48
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
BG = (17, 24, 37)
ROLES = ((139, 163, 186), (53, 163, 254), (251, 163, 53), (62, 215, 152))
INVENTORY = ((48, 61, 79), ROLES[1], ROLES[2], (221, 107, 228))


def swatch(rgb, rng, jitter):
    return tuple(max(0, min(255, c + rng.randint(-jitter, jitter))) for c in rgb)


def tile(rng, kind, exits, cargo, jitter=9):
    # kind: 0 outside, 1 junction, 2 main, 3 backup, 4 home.
    # cargo: 0 not player, 1 empty, 2 main, 3 backup, 4 delivered.
    im = Image.new("RGB", (TILE, TILE), swatch(BG, rng, 3))
    if not kind:
        return np.asarray(im)
    draw = ImageDraw.Draw(im)
    base = swatch((41, 57, 76), rng, jitter)
    draw.rounded_rectangle((1, 1, 46, 46), 7, fill=base)
    for _ in range(9):
        x, y = rng.randrange(5, 43), rng.randrange(5, 43)
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=swatch(base, rng, 19))
    for (dx, dy), open_ in zip(DIRECTIONS, exits):
        if open_:
            draw.line(
                (24, 24, 24 + dx * 25, 24 + dy * 25),
                swatch((138, 169, 196), rng, jitter),
                width=rng.choice((5, 6, 7)),
            )
    x, y = rng.randint(23, 25), rng.randint(23, 25)
    ink = swatch(ROLES[kind - 1], rng, jitter)
    draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(25, 36, 54))
    if kind == 1:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=ink)
    elif kind == 2:
        draw.rounded_rectangle((x - 8, y - 8, x + 8, y + 8), 3, fill=ink)
    elif kind == 3:
        draw.polygon([(x, y - 10), (x + 10, y), (x, y + 10), (x - 10, y)], fill=ink)
    else:
        draw.polygon(
            [
                (x, y - 10),
                (x + 10, y - 1),
                (x + 7, y),
                (x + 7, y + 8),
                (x - 7, y + 8),
                (x - 7, y),
                (x - 10, y - 1),
            ],
            fill=ink,
        )
    if cargo:
        draw.ellipse((9, 9, 39, 39), outline="white", width=2)
        draw.rounded_rectangle(
            (30, 30, 45, 45),
            4,
            fill=swatch(INVENTORY[cargo - 1], rng, jitter),
            outline="white",
            width=2,
        )
    return np.asarray(im)


def samples(n, seed, jitter):
    rng = random.Random(seed)
    for _ in range(n):
        kind = rng.randrange(5)
        exits = [rng.randrange(2) if kind else 0 for _ in DIRECTIONS]
        cargo = rng.randrange(5) if kind else 0
        yield tile(rng, kind, exits, cargo, jitter), [kind, cargo, *exits]
