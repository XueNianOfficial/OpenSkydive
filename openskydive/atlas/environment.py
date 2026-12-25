"""Isolated browser test fixture. The policy never receives the page or hit map."""

import base64
import random
from contextlib import asynccontextmanager
from time import perf_counter as now

import cv2
from playwright.async_api import async_playwright

from ..studio.capture import browser_feed
from . import CODES, HEIGHT, WIDTH
from .actions import ActionExecutor
from .screens import NEXT, render

HTML = """<!doctype html><meta charset=utf-8><title>云港 · 工具面板</title>
<style>body{margin:0;overflow:hidden}img{display:block;user-select:none}</style>
<img draggable=false><script>
let point=null;
let state={moves:[],drags:[],keys:[],cancelled:false,down:null};
document.onclick=e=>point=[e.clientX,e.clientY];
document.onmousemove=e=>state.moves.push([e.clientX,e.clientY]);
document.onmousedown=e=>state.down=[e.clientX,e.clientY];
document.onmouseup=e=>{if(state.down){state.drags.push([state.down,[e.clientX,e.clientY]]);state.down=null}};
document.onkeydown=e=>{state.keys.push(e.key);if(e.key==='Escape'){state.cancelled=true;state.down=null}};
window.openImage=async src=>{const img=document.querySelector('img');img.src=src;await img.decode();point=null};
window.resetState=()=>{state={moves:[],drags:[],keys:[],cancelled:false,down:null}};
window.readState=()=>state;
</script>"""


class Panel:
    def __init__(self, page, feed):
        self.page = page
        self.feed = feed
        self.executor = ActionExecutor(page)

    async def reset(self, seed, style):
        self.seed = seed
        self.style = style
        self.page_no = self.version = 0
        self.hits = []
        self.misses = 0
        self.actions = []
        await self.page.evaluate("window.resetState()")
        await self.draw()

    async def draw(self):
        order = random.Random(self.seed).sample(CODES, 12)
        start = 6 * self.page_no
        rgb, self.buttons = render(
            self.seed + 379 * self.version,
            order[start : start + 6],
            self.style,
            bool((self.version + self.seed) % 2),
            self.page_no,
            len(self.hits),
        )
        png = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
        data = "data:image/png;base64," + base64.b64encode(png).decode()
        await self.page.evaluate("src=>window.openImage(src)", data)
        self.boundary = now()

    async def observe(self):
        return await self.feed.get(after=self.boundary)

    async def observe_next(self, seq):
        return await self.feed.get(after=self.boundary, seq=seq)

    async def cancel_active(self):
        await self.executor.cancel_active()

    async def hover(self, xy):
        await self.executor.hover(xy)

    async def shift_click(self, xy):
        await self.executor.shift_click(xy)

    async def drag(self, start_xy, end_xy, steps=3):
        await self.executor.drag(start_xy, end_xy, steps=steps)

    async def type_text(self, xy, text, submit=True):
        await self.executor.type_text(xy, text, submit=submit)

    async def click(self, xy):
        await self.executor.click(xy)
        point = await self.page.evaluate("point")
        if not point:
            raise RuntimeError("missing click")
        pressed = next(
            (
                k
                for k, (x, y) in self.buttons.items()
                if (x - point[0]) ** 2 + (y - point[1]) ** 2 <= 30**2
            ),
            None,
        )
        self.actions.append(pressed)
        if pressed == NEXT:
            self.page_no = 1 - self.page_no
        elif pressed is None:
            self.misses += 1
        else:
            self.hits.append(pressed)
        self.version += 1
        await self.draw()


@asynccontextmanager
async def panel(visible=False):
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="msedge", headless=not visible)
        try:
            page = await b.new_page(
                viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1
            )
            await page.route("**/*", lambda route: route.abort())
            await page.set_content(HTML)
            session = await page.context.new_cdp_session(page)
            async with browser_feed(session) as feed:
                yield Panel(page, feed)
        finally:
            await b.close()
