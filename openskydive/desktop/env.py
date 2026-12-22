"""Local desktop simulator. Only pass screen() results and action methods to a policy."""

import io
import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from .build import PAGE

TASKS = ("transfer", "reroute", "recall", "split")
SIZE = (1440, 900)
KEYS = {
    "Enter",
    "Backspace",
    "Tab",
    "Shift+Tab",
    "Escape",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "Home",
    "End",
    "Delete",
    "Control+a",
    "1",
    "2",
    "3",
    "4",
    "Space",
}


class Desktop:
    """One isolated headless browser, one virtual clock. No host input events."""

    def __init__(self, channel="msedge"):
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(
                channel=channel, headless=True
            )
            self._page = self._browser.new_page(
                viewport={"width": SIZE[0], "height": SIZE[1]},
                device_scale_factor=1,
                locale="zh-CN",
                accept_downloads=False,
            )
            self._page.set_default_timeout(2500)
            self._errors = []
            self._page.on("pageerror", lambda err: self._errors.append(str(err)))
            self._page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.split("?")[0] == PAGE.as_uri()
                    else route.abort()
                ),
            )
        except Exception:
            self._playwright.stop()
            raise
        self.actions = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._browser.close()
        self._playwright.stop()

    def _check(self):
        if self._errors:
            raise RuntimeError(self._errors[0])

    def reset(self, task="reroute", seed=4217, *, layout=0):
        if task not in TASKS or not isinstance(seed, int) or not 1 <= seed <= 999999:
            raise ValueError("Invalid scenario or seed")
        if type(layout) is not int or not 0 <= layout <= 999999:
            raise ValueError("Invalid layout")
        self.task, self.seed, self.layout = task, seed, layout
        self.actions = []
        self._errors.clear()
        params = urlencode({"manual": 1, "task": task, "seed": seed, "layout": layout})
        self._page.goto(PAGE.as_uri() + "?" + params)
        self._check()
        self._page.evaluate("document.fonts.ready.then(()=>true)")
        return self.screen()

    def png(self):
        self._check()
        return self._page.screenshot(type="png", animations="disabled", timeout=5000)

    def screen(self):
        with Image.open(io.BytesIO(self.png())) as image:
            return np.array(image.convert("RGB"))

    @staticmethod
    def _point(x, y):
        if not (
            isinstance(x, int)
            and isinstance(y, int)
            and 0 <= x < SIZE[0]
            and 0 <= y < SIZE[1]
        ):
            raise ValueError("Point outside desktop")

    def click(self, xy):
        x, y = xy
        self._point(x, y)
        self._page.mouse.click(x, y)
        self.actions.append(["click", [x, y]])

    def drag(self, start, end):
        self._point(*start)
        self._point(*end)
        m = self._page.mouse
        m.move(*start)
        m.down()
        try:
            m.move(*end, steps=8)
        finally:
            m.up()
        self.actions.append(["drag", list(start), list(end)])

    def scroll(self, xy, dy):
        self._point(*xy)
        if not isinstance(dy, int) or abs(dy) > 5000:
            raise ValueError("Invalid wheel offset")
        self._page.mouse.move(*xy)
        self._page.mouse.wheel(0, dy)
        self._page.evaluate(
            "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
        self.actions.append(["scroll", list(xy), dy])

    def type_text(self, text):
        if not isinstance(text, str) or len(text) > 100:
            raise ValueError("Invalid input")
        self._page.keyboard.insert_text(text)
        self.actions.append(["type_text", text])

    def key(self, key):
        if key not in KEYS:
            raise ValueError("Unsupported key")
        self._page.keyboard.press(key)
        self.actions.append(["key", key])

    def wait(self, ms):
        if not isinstance(ms, int) or not 0 <= ms <= 60000:
            raise ValueError("Invalid duration")
        self._page.evaluate("n=>window.sim.step(n)", ms)
        self.actions.append(["wait", ms])

    def perform(self, action):
        name, *args = action
        if name not in {"click", "drag", "scroll", "key", "type_text", "wait"}:
            raise ValueError("Invalid policy action")
        getattr(self, name)(*args)
        self._check()

    def signal(self, kind):
        """Environment-side interrupt. Never a policy action."""
        if kind not in {"pause", "resume", "reroute"}:
            raise ValueError(kind)
        self._page.evaluate("kind=>window.sim.signal(kind)", kind)
        self.actions.append(["signal", kind])

    def score(self):
        """Evaluator access only."""
        self._check()
        return self._page.evaluate("window.sim.score()")

    def redirect(self, station):
        """Publish an external dispatch update. Never a policy action."""
        if type(station) is not int or station not in range(4):
            raise ValueError("Invalid station")
        accepted = self._page.evaluate("site=>window.sim.redirect(site)", station)
        self.actions.append(["redirect", station])
        return accepted

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                {
                    "task": self.task,
                    "seed": self.seed,
                    "layout": self.layout,
                    "actions": self.actions,
                    "score": self.score(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf8",
        )

    def replay(self, trace):
        self.reset(trace["task"], trace["seed"], layout=trace.get("layout", 0))
        for action in trace["actions"]:
            if action[0] == "signal":
                self.signal(action[1])
            elif action[0] == "redirect":
                self.redirect(action[1])
            else:
                self.perform(action)
        return self.score()
