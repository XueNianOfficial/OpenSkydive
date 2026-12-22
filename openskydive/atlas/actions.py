"""Unified Atlas+Studio action primitives, fast preemption detector, and visual transition verification."""

import re

import numpy as np

# Pure stop utterances that can halt execution immediately without waiting for Qwen.
_HARD_STOP_PATTERNS = (
    re.compile(r"^\s*(停|停止|暂停|算了|取消|别点了|不要点了|不用了|先别动|先别操作|停下|停手|住手|中止)[！!。.\s]*$"),
    re.compile(r"^\s*(现在先不要做操作|暂停，?不要点击任何东西)[！!。.\s]*$"),
)

# Preemption cues that should immediately freeze in-flight clicks while Qwen replans.
_PREEMPT_CUES = (
    "算了",
    "等一下",
    "等等",
    "不对",
    "取消",
    "改成",
    "改为",
    "换成",
    "不用",
    "别点",
    "不要",
    "停",
)


class FastInterrupt:
    """Sub-millisecond interrupt detector for concurrent streaming user input."""

    @staticmethod
    def is_hard_stop(text: str) -> bool:
        s = text.strip()
        if not s or s == "-":
            return True
        return any(p.match(s) for p in _HARD_STOP_PATTERNS)

    @staticmethod
    def is_preempt_cue(text: str) -> bool:
        s = text.strip()
        return FastInterrupt.is_hard_stop(s) or any(cue in s for cue in _PREEMPT_CUES)


class ActionExecutor:
    """Unified pointer/keyboard executor with safe interrupt rollback (Atlas + Studio)."""

    def __init__(self, page):
        self.page = page
        self.mouse_down = False
        self.held_keys = set()

    async def hover(self, xy):
        await self.page.mouse.move(xy[0], xy[1], steps=1)

    async def click(self, xy):
        if self.mouse_down:
            await self.cancel_active()
        await self.page.mouse.click(xy[0], xy[1])

    async def shift_click(self, xy):
        if self.mouse_down:
            await self.cancel_active()
        await self.page.keyboard.down("Shift")
        self.held_keys.add("Shift")
        try:
            await self.page.mouse.click(xy[0], xy[1])
        finally:
            if "Shift" in self.held_keys:
                await self.page.keyboard.up("Shift")
                self.held_keys.remove("Shift")

    async def drag(self, start_xy, end_xy, steps=3):
        if self.mouse_down:
            await self.cancel_active()
        await self.page.mouse.move(start_xy[0], start_xy[1], steps=1)
        await self.page.mouse.down()
        self.mouse_down = True
        try:
            await self.page.mouse.move(end_xy[0], end_xy[1], steps=steps)
            await self.page.mouse.up()
        finally:
            self.mouse_down = False

    async def type_text(self, xy, text, submit=True):
        await self.click(xy)
        await self.page.keyboard.down("Control")
        self.held_keys.add("Control")
        try:
            await self.page.keyboard.press("a")
        finally:
            if "Control" in self.held_keys:
                await self.page.keyboard.up("Control")
                self.held_keys.remove("Control")
        for ch in text:
            await self.page.keyboard.down(ch)
            self.held_keys.add(ch)
            await self.page.keyboard.up(ch)
            self.held_keys.discard(ch)
        if submit:
            await self.page.keyboard.press("Enter")

    async def cancel_active(self):
        """Release any held pointer or modifier keys safely upon user preemption."""
        try:
            if self.mouse_down:
                await self.page.keyboard.press("Escape")
                await self.page.mouse.up()
        finally:
            self.mouse_down = False
            for key in list(self.held_keys):
                try:
                    await self.page.keyboard.up(key)
                finally:
                    self.held_keys.discard(key)


def verify_transition(before_rgb, after_rgb, xy, radius=36, threshold=1.5):
    """Verify whether an action produced observable visual change on screen."""
    if before_rgb is None or after_rgb is None or before_rgb.shape != after_rgb.shape:
        return True, {"global_l1": 0.0, "local_l1": 0.0, "skipped": True}
    diff = np.abs(after_rgb.astype(np.float32) - before_rgb.astype(np.float32))
    global_l1 = float(diff.mean())
    h, w = before_rgb.shape[:2]
    x, y = int(xy[0]), int(xy[1])
    y0, y1 = max(0, y - radius), min(h, y + radius)
    x0, x1 = max(0, x - radius), min(w, x + radius)
    local_l1 = float(diff[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else global_l1
    verified = max(global_l1, local_l1) >= threshold
    return verified, {"global_l1": round(global_l1, 3), "local_l1": round(local_l1, 3)}
