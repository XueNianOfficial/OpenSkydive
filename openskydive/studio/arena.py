"""Test-only board generation, input transport and independent event assertions."""

import random
from contextlib import asynccontextmanager
from pathlib import Path

from playwright.async_api import async_playwright

from .capture import browser_feed
from .language import format_task
from .vision import ALPHABET

PAGE = Path(__file__).with_name("board.html").resolve().as_uri()


@asynccontextmanager
async def board(visible=False):
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=not visible)
        try:
            page = await browser.new_page(
                viewport={"width": 960, "height": 600}, device_scale_factor=1
            )

            async def isolate(route):
                if route.request.url == PAGE:
                    await route.continue_()
                else:
                    await route.abort()

            await page.route("**/*", isolate)
            await page.goto(PAGE)
            await page.evaluate("document.fonts.ready.then(()=>true)")
            session = await page.context.new_cdp_session(page)
            async with browser_feed(session) as feed:
                yield page, feed
        finally:
            await browser.close()


def scene(seed, count=8):
    rng = random.Random(seed)
    grid = [(114 + 238 * i, 82 + 158 * j) for i in range(4) for j in range(3)]
    rng.shuffle(grid)
    hue = rng.randrange(360)
    labels = set()
    result = []
    for i, (x, y) in enumerate(grid[:count]):
        while True:
            label = "".join(rng.choices(ALPHABET, k=rng.randint(2, 4)))
            if label not in labels:
                break
        labels.add(label)
        result.append(
            {
                "label": label,
                "x": x + rng.randint(-31, 31),
                "y": y + rng.randint(-24, 24),
                "w": rng.randrange(116, 151, 2),
                "h": rng.randrange(58, 87, 2),
                "size": rng.randint(20, 26),
                "hue": (hue + i * 360 / count) % 360,
                "shape": rng.randrange(4),
            }
        )
    return result


async def reset(page, items, title):
    await page.evaluate("([items,title])=>window.setup(items,title)", [items, title])


def case(kind, seed):
    items = scene(seed, 6 + seed % 5)
    args = [a["label"] for a in items[: {"drag": 2, "draw": 3}.get(kind, 1)]]
    if kind == "type":
        args.append("".join(random.Random(seed).choices(ALPHABET, k=3 + seed % 5)))
    return items, args, format_task(kind, args, items[-1]["label"])


class Device:
    def __init__(self, page):
        self.page = page
        self.keys = set()
        self.down = False

    async def send(self, cmd):
        op, *params = cmd
        m, k = self.page.mouse, self.page.keyboard
        if op == "move":
            x, y = params
            if not (0 <= x < 960 and 0 <= y < 600):
                raise ValueError("off screen")
            await m.move(x, y, steps=3 if self.down else 1)
        elif op == "down":
            if self.down:
                raise ValueError("already held")
            self.down = True
            await m.down()
        elif op == "up":
            if not self.down:
                raise ValueError("not held")
            await m.up()
            self.down = False
        elif op == "click":
            if self.down:
                raise ValueError("already held")
            self.down = True
            await m.down()
            await m.up()
            self.down = False
        elif op in ("key_down", "key_up", "press"):
            key = params[0]
            if key not in ("Control", "Shift", "Enter", "a", *ALPHABET):
                raise ValueError("unsupported key")
            if op == "key_down":
                if key in self.keys:
                    raise ValueError("duplicate key")
                self.keys.add(key)
                await k.down(key)
            elif op == "key_up":
                if key not in self.keys:
                    raise ValueError("unpaired key")
                await k.up(key)
                self.keys.remove(key)
            else:
                await k.press(key)
        elif op not in ("remember", "done"):
            raise ValueError(op)

    async def release(self):
        try:
            if self.down:
                await self.page.mouse.up()
        finally:
            self.down = False
            for key in list(self.keys):
                await self.page.keyboard.up(key)
                self.keys.remove(key)


def grade(kind, args, result):
    if result["active"] or result["held"]:
        return False
    if kind == "hover":
        return result["moves"][-1:] == args and not result["clicks"]
    if kind in ("click", "shift", "recall"):
        return result["clicks"] == [[args[0], kind == "shift"]]
    if kind == "type":
        keys = [v[:2] for v in result["events"] if v[0] in ("keydown", "keyup")]
        expected = [
            ["keydown", "Control"],
            ["keydown", "a"],
            ["keyup", "a"],
            ["keyup", "Control"],
        ]
        expected += [
            [op, c] for c in [*args[1], "Enter"] for op in ("keydown", "keyup")
        ]
        return (
            result["clicks"] == [[args[0], False]]
            and keys == expected
            and result["submitted"] == args[1]
        )
    if kind == "drag":
        return result["drops"] == [args] and len(result["lines"][0]) >= 3
    if kind == "draw":
        # A stroke must pass through all three anchors without releasing.
        line = result["lines"]
        return (
            len(line) == 1
            and len(line[0]) >= 7
            and result["drops"] == [[args[0], args[-1]]]
            and args[1] in result["points"][1:-1]
        )
    raise ValueError(kind)
