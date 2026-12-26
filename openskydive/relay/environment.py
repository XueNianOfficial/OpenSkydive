"""Edge-only test desktop. The actor receives frames and input methods, never the oracle."""

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import replace

import cv2
from playwright.async_api import async_playwright

from ..studio.capture import browser_feed
from . import APPS, HEIGHT, WIDTH
from .desk import Scene, render

HTML = """<!doctype html><meta charset=utf-8><title>云港 · Relay</title>
<style>body{margin:0;background:#142541}img{display:block}
input{position:fixed;left:-1000px;top:0}</style>
<img draggable=false><input autocomplete=off aria-label="工作备注">
<script>
const field=document.querySelector('input'), img=document.querySelector('img')
let events=[]
document.onclick=e=>{events.push([e.clientX,e.clientY]);field.focus()}
field.onkeydown=e=>{if(e.key==='Enter') events.push(field.value)}
window.show=async url=>{img.src=url;await img.decode()}
window.take=()=>events.shift()
window.reset=()=>{events=[];field.value='';field.focus()}
</script>"""


def encode(scene):
    rgb, buttons, _ = render(scene)
    png = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
    return "data:image/png;base64," + base64.b64encode(png).decode(), buttons


class Desktop:
    """The simulator can reject, misroute or finish an operation after a delay."""

    def __init__(self, page):
        self.page = page
        self.timer = None

    async def settle(self):
        if self.timer is not None:
            await self.timer
            self.timer = None

    async def reset(self, seed, flipped=False, faults=()):
        await self.settle()
        self.scene = Scene(seed, flipped=flipped)
        self.faults = dict(faults)
        self.log = []
        self.notes = {}
        self.opens = []
        self.saves = []
        await self.page.evaluate("window.reset()")
        await self.draw()

    async def draw(self):
        url, self.buttons = await asyncio.to_thread(encode, self.scene)
        await self.page.evaluate("url=>window.show(url)", url)

    async def dispatch(self, action, value, valid, preview):
        # Completion of this method means only that input was dispatched.
        if action == "save":
            await self.page.keyboard.press("Control+a")
            if not valid():
                return
            await self.page.keyboard.insert_text(value)
            draft = await self.page.evaluate("field.value")
            if self.scene.status != "busy":
                self.scene = replace(self.scene, note=draft, status="ready")
                await self.draw()
            await preview()
            if not valid():
                return
            await self.page.keyboard.press("Enter")
        else:
            await self.page.mouse.click(*value)
        event = await self.page.evaluate("window.take()")
        if isinstance(event, str):
            key = "save"
        elif event is not None:
            key = next(
                (
                    k
                    for k, (x, y) in self.buttons.items()
                    if abs(event[0] - x) <= 36 and abs(event[1] - y) <= 36
                ),
                "miss",
            )
        else:
            key = "miss"
        kind = "open" if key in APPS else key
        record = {"event": key, "window": self.scene.window}
        self.log.append(record)
        if self.timer is not None:
            if not self.timer.done():
                record["outcome"] = "busy_drop"
                return
            await self.settle()
        fault = self.faults.pop(kind, None)
        self.scene = replace(self.scene, tick=self.scene.tick + 1)
        if fault == "silent":
            record["outcome"] = "ignored"
            await self.draw()
            return
        if fault == "corrupt":
            record["truncated"] = True
            event = event[:-1]
        if key == "miss" or fault == "refuse":
            self.scene = replace(self.scene, status="refused")
            record["outcome"] = "refused"
            await self.draw()
            return
        if fault == "delay":
            self.scene = replace(self.scene, status="busy")
            await self.draw()

            async def complete():
                await asyncio.sleep(0.16)
                await self.apply(key, event, record)

            self.timer = asyncio.create_task(complete())
            return
        if fault == "wrong":
            key = APPS[(APPS.index(key) + 3) % len(APPS)]
            record["redirected"] = key
        await self.apply(key, event, record)

    async def apply(self, key, event, record):
        if key == ">":
            self.scene = replace(self.scene, page=1 - self.scene.page, status="ready")
        elif key == "save":
            self.notes[self.scene.window] = event
            self.saves.append((self.scene.window, event))
            self.scene = replace(self.scene, note=event, status="saved")
        else:
            self.opens.append(key)
            self.scene = replace(
                self.scene, window=key, status="ready", note=self.notes.get(key, "")
            )
        await self.draw()
        record["outcome"] = "applied"


@asynccontextmanager
async def desktop(show=False):
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=not show)
        try:
            page = await browser.new_page(
                viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1
            )
            await page.route("**/*", lambda route: route.abort())
            await page.set_content(HTML)
            cdp = await page.context.new_cdp_session(page)
            desk = Desktop(page)
            try:
                yield desk, cdp
            finally:
                await desk.settle()
        finally:
            await browser.close()


@asynccontextmanager
async def feed(cdp, continuous):
    grabber = browser_feed(cdp)
    if continuous:
        async with grabber:
            yield grabber
    else:
        yield grabber
