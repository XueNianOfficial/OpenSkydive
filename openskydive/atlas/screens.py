"""Synthetic desktop renderer and oracle for supervision/scoring only."""

import math
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import CODES, HEIGHT, WIDTH

NEXT = ">"


@lru_cache(maxsize=64)
def font(pt):
    return ImageFont.truetype(
        str(Path(os.environ["WINDIR"]) / "Fonts" / "msyh.ttc"), pt
    )


@lru_cache(maxsize=64)
def glyph(k, bold):
    im = Image.new("L", (100, 100))
    d = ImageDraw.Draw(im)
    w = 10 if bold else 7

    def path(*pts):
        d.line(pts, fill=255, width=w, joint="curve")

    def rect(box, r=8):
        d.rounded_rectangle(box, r, outline=255, width=w)

    def circle(box):
        d.ellipse(box, outline=255, width=w)

    if k == "A":
        circle((8, 8, 73, 73))
        path((61, 61), (91, 91))
    elif k == "B":
        path((5, 47), (50, 9), (95, 47))
        path(
            (19, 38),
            (19, 86),
            (41, 86),
            (41, 60),
            (59, 60),
            (59, 86),
            (81, 86),
            (81, 38),
        )
    elif k == "C":
        pts = [
            (50 + r * math.sin(i * math.pi / 5), 52 - r * math.cos(i * math.pi / 5))
            for i in range(10)
            for r in [44 if i % 2 == 0 else 21]
        ]
        path(*pts, pts[0])
    elif k == "D":
        rect((6, 17, 94, 83))
        path((11, 25), (50, 54), (89, 25))
    elif k == "E":
        rect((10, 17, 90, 91))
        path((30, 5), (30, 31))
        path((70, 5), (70, 31))
        path((13, 41), (87, 41))
        for a in (28, 49, 70):
            path((a, 57), (a, 69))
    elif k == "F":
        rect((5, 24, 95, 85))
        circle((32, 36, 68, 72))
        path((28, 27), (35, 14), (65, 14), (72, 27))
    elif k == "G":
        circle((5, 5, 95, 95))
        d.polygon([(41, 28), (41, 72), (75, 50)], 255)
    elif k == "H":
        path((50, 7), (50, 62))
        path((23, 39), (50, 65), (77, 39))
        path((10, 66), (10, 86), (90, 86), (90, 66))
    elif k == "I":
        for color, off in [(255, 0), (0, w)]:
            for x, y, r in [(28, 56, 23), (50, 43, 29), (73, 57, 22)]:
                d.ellipse((x - r + off, y - r + off, x + r - off, y + r - off), color)
            d.rectangle((27, 50 + off, 74, 79 - off), color)
    elif k == "J":
        rect((14, 39, 86, 93))
        d.arc((27, 6, 73, 67), 180, 360, 255, width=w)
        path((50, 56), (50, 74))
    elif k == "K":
        pts = [
            (
                50 + 2.65 * 16 * math.sin(t) ** 3,
                46
                - 2.65
                * (
                    13 * math.cos(t)
                    - 5 * math.cos(2 * t)
                    - 2 * math.cos(3 * t)
                    - math.cos(4 * t)
                ),
            )
            for t in np.linspace(0, 2 * math.pi, 100)
        ]
        path(*pts)
    elif k == "L":
        path((7, 23), (93, 23))
        path((33, 23), (33, 10), (67, 10), (67, 23))
        path((19, 24), (25, 89), (75, 89), (81, 24))
        for x in (40, 60):
            path((x, 38), (x, 74))
    elif k == NEXT:
        path((12, 50), (86, 50))
        path((54, 15), (89, 50), (54, 85))
    else:
        raise ValueError(k)
    return im


def layout(seed, style):
    rng = random.Random(seed)
    if style == "bar":
        y = rng.choice([113, 179, 275])
        return [(56 + 88 * i, y + rng.randrange(-6, 7)) for i in range(7)]
    if style == "rail":
        return [(x, y) for x in (86, 281, 491) for y in (109, 203, 297)][:7]
    if style == "orbit":
        return [
            (int(320 + 222 * math.cos(i * 0.9)), int(203 + 111 * math.sin(i * 0.9)))
            for i in range(7)
        ]
    pts = [
        (80 + 158 * i + rng.randint(-28, 28), 132 + 137 * j + rng.randint(-18, 18))
        for i in range(4)
        for j in range(2)
    ]
    rng.shuffle(pts)
    return pts[:7]


def render(seed, keys, style="grid", dark=False, page=0, count=0):
    rng = random.Random(seed)
    bg, fg, muted, face, edge = (
        ("#151a25", "#e2ecfc", "#9cacc7", "#253040", "#354458")
        if dark
        else ("#edf1f7", "#1a2941", "#61718a", "#ffffff", "#cdd6e3")
    )
    image = Image.new("RGB", (WIDTH, HEIGHT), bg)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, WIDTH, 55), fill=face)
    d.text(
        (22, 15),
        "云港   /   "
        + {"bar": "快捷栏", "grid": "工作区", "rail": "应用列表", "orbit": "环形菜单"}[
            style
        ],
        font=font(17),
        fill=fg,
    )
    d.text((502, 17), f"工具面板   {page + 1} / 2", font=font(14), fill=muted)
    if style == "bar":
        for y in (103, 193, 283):
            d.rounded_rectangle((19, y - 29, 621, y + 29), 14, fill=edge)
    if style == "orbit":
        d.ellipse((98, 92, 542, 314), outline=edge, width=2)
    d.text((24, 350), f"已打开  {count}  项", font=font(13), fill=muted)
    d.text((520, 350), "点击箭头翻页", font=font(13), fill=muted)
    codes = list(keys) + [NEXT]
    rng.shuffle(codes)
    centers = {}
    for k, (x, y) in zip(codes, layout(seed, style)):
        size = rng.randrange(35, 49)
        r = rng.randint(31, 37)
        if style == "rail":
            d.rounded_rectangle(
                (x - 34, y - 33, x + 117, y + 33), 12, fill=face, outline=edge
            )
            for j in range(2):
                d.rounded_rectangle(
                    (x + 40, y + j * 14 - 9, x + rng.randint(77, 105), y + j * 14 - 5),
                    2,
                    fill=edge,
                )
        else:
            d.rounded_rectangle(
                (x - r, y - r, x + r, y + r),
                rng.choice([9, 15, 36]),
                fill=face,
                outline=edge,
            )
        ink = (
            rng.choice([fg, fg, fg, muted, "#679efe" if dark else "#375dbb"])
            if style == "grid"
            else fg
        )
        mask = glyph(k, rng.choice([True, False])).resize(
            (size, size), Image.Resampling.LANCZOS
        )
        image.paste(
            ink,
            (x - size // 2, y - size // 2, x - size // 2 + size, y - size // 2 + size),
            mask,
        )
        centers[k] = (x, y)
    return np.asarray(image), centers


def training(i):
    rng = random.Random(i)
    return render(
        i, rng.sample(CODES, 6), dark=rng.choice([True, False]), page=i % 2, count=i % 7
    )
