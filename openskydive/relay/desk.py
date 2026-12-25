"""Synthetic workstation. Only the simulator and offline trainer see the hit map."""

import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from ..atlas import NAMES
from ..atlas.screens import font, glyph
from . import APPS, BUTTONS, HEIGHT, STATES, STRIDE, WIDTH

NAVY = "#142541"
INK = "#172b48"
MUTED = "#637893"
LINE = "#d7e1ed"
BLUE = "#265ba8"
WHITE = "#ffffff"


@dataclass(frozen=True)
class Scene:
    seed: int
    page: int = 0
    window: str = "B"
    status: str = "ready"
    tick: int = 0
    note: str = ""
    flipped: bool = False


@lru_cache(maxsize=128)
def mask(key, size, bold):
    return glyph(key, bold).resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=8)
def wallpaper(flipped):
    im = Image.new("RGB", (WIDTH, HEIGHT), "#e6edf6")
    d = ImageDraw.Draw(im)
    d.ellipse((486, -325, 1152, 375), fill="#d8e6f7")
    d.ellipse((-122, 291, 476, 906), fill="#dce7f4")
    d.rectangle((0, 0, WIDTH, 51), fill=NAVY)
    for i, fill in enumerate(("#58d6c0", "#86b6ff", "#fff")):
        d.rounded_rectangle((25 + i * 8, 23 - 4 * i, 29 + i * 8, 35), 2, fill)
    d.text((60, 12), "云港   /   工作台", font=font(18), fill=WHITE)
    d.text((794, 16), "RELAY    /    沙盒桌面", font=font(14), fill="#c1d2ef")
    return im


def render(scene):
    im = wallpaper(scene.flipped).copy()
    d = ImageDraw.Draw(im)
    grid = np.zeros((HEIGHT // STRIDE, WIDTH // STRIDE), np.uint8)
    hit = {}
    rng = random.Random(scene.seed)
    order = rng.sample(APPS, len(APPS))
    tools = order[6 * scene.page : 6 * scene.page + 6] + [">"]
    rng = random.Random(scene.seed * 71 + scene.page * 23)
    rng.shuffle(tools)

    def text(x, y, s, pt=15, fill=INK):
        d.text((x, y), s, font=font(pt), fill=fill)

    def box(x, y, w, h, color, r=13, edge=None):
        d.rounded_rectangle((x, y, x + w, y + h), r, color, outline=edge)

    def glyph_at(k, x, y, color):
        size = rng.choice([42, 46, 48])
        im.paste(
            color,
            (x - size // 2, y - size // 2, x + size // 2, y + size // 2),
            mask(k, size, rng.choice([False, True])),
        )

    # Both stacks can be on either side. All positions are supervision-only.
    left = (512 if scene.flipped else 32) + rng.choice([0, 32])
    top = 96 + rng.choice([0, 32])
    box(left + 3, top - 10, 384, 362, "#c4d0e0", 18)
    box(left, top - 16, 384, 362, "#f6f9fd", 18, LINE)
    text(left + 20, top - 1, "应用启动台", 17)
    text(left + 290, top + 1, f"第 {scene.page + 1} / 2 页", 14, MUTED)
    for x in range(3):
        for y in range(3):
            i = y * 3 + x
            cx, cy = left + 80 + x * 112, top + 80 + y * 96
            # Alternate between nearby 32-pixel cells.
            if x == 1:
                cx += rng.choice([-16, 16])
            if i >= 7:
                if i == 7:
                    text(left + 153, top + 249, "切换页面，查找更多工具", 14, MUTED)
                    for a in (0, 1):
                        box(
                            left + 154 + a * 38,
                            top + 282,
                            28,
                            4,
                            BLUE if a == scene.page else LINE,
                            2,
                        )
                continue
            key = tools[i]
            cx += rng.randint(-5, 5)
            cy += rng.randint(-5, 5)
            box(cx - 38, cy - 38, 76, 76, WHITE, 16, LINE)
            glyph_at(key, cx, cy, rng.choice((INK, BLUE)))
            hit[key] = (cx, cy)
            grid[cy // 32, cx // 32] = BUTTONS.index(key) + 1

    wx = (32 if scene.flipped else 480) + rng.choice([0, 32])
    wy = rng.choice([96, 128, 160])
    box(wx + 21, wy - 31, 400, 312, "#a9bad2", 16)
    box(wx + 20, wy - 34, 400, 310, "#f0f5fb", 16, "#cbd8e8")
    text(wx + 40, wy - 29, "最近使用   /   工作记录", 13, MUTED)
    box(wx + 4, wy + 6, 398, 323, "#b4c3da", 17)
    box(wx, wy, 398, 323, WHITE, 17, LINE)
    cx, cy = wx + 80, wy + 80
    box(cx - 38, cy - 38, 76, 76, BLUE, 18)
    glyph_at(scene.window, cx, cy, WHITE)
    grid[cy // 32, cx // 32] = 14 + APPS.index(scene.window)
    text(wx + 140, wy + 43, NAMES[APPS.index(scene.window)], 25)
    text(wx + 140, wy + 86, "当前窗口   /   本地便签", 14, MUTED)
    for i in range(3):
        box(wx + 343 + 11 * i, wy + 17, 5, 5, "#abbdd4", 3)
    text(wx + 40, wy + 146, "工作备注", 15)
    text(wx + 282, wy + 149, "回车保存", 13, MUTED)
    box(wx + 40, wy + 178, 316, 54, "#f5f8fc", 10, LINE)
    text(
        wx + 56,
        wy + 193,
        scene.note[:16] or "在此输入…",
        16,
        INK if scene.note else MUTED,
    )
    idx = STATES.index(scene.status)
    title, color = [
        ("已就绪", "#435ac6"),
        ("处理中", "#b77910"),
        ("操作未生效", "#c44d43"),
        ("已保存", "#00836b"),
    ][idx]
    cx, cy = wx + 80, wy + 272
    box(cx - 40, cy - 18, 112, 36, color, 10)
    text(cx - 29, cy - 11, title, 15, WHITE)
    grid[cy // 32, cx // 32] = 26 + idx
    text(wx + 245, wy + 261, "仅限模拟操作", 14, MUTED)
    # Independent notification changes even for a rejected click.
    box(24, 510, 912, 48, NAVY, 14)
    text(45, 522, "活动中心", 15, WHITE)
    for i in range(7):
        box(
            147 + i * 30,
            529,
            21,
            8,
            "#57ceb7" if (scene.tick + i) % 4 < 2 else "#405879",
            4,
        )
    text(
        392,
        522,
        ["项目索引已更新", "后台同步完成", "收到新的提醒", "本地缓存已刷新"][
            scene.tick % 4
        ],
        14,
        "#bed2ed",
    )
    text(787, 522, "本地服务    ·    在线", 14, "#9cdccd")
    return np.asarray(im), hit, grid


def sample(seed):
    rng = random.Random(seed * 103 + 19)
    return Scene(
        seed,
        rng.randrange(2),
        rng.choice(APPS),
        rng.choice(STATES),
        rng.randrange(25),
        rng.choice(("", "确认材料", "周五 14:00", "初稿")),
        rng.choice((False, True)),
    )
