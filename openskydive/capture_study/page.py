"""Opt-in browser flags on an owned, network-blocked headless Relay page."""

from contextlib import asynccontextmanager

from playwright.async_api import async_playwright

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..relay.environment import HTML, Desktop

RATE = "--disable-frame-rate-limit"
VSYNC = "--disable-gpu-vsync"
FLAGS = {"A": (), "L": (RATE,), "V": (VSYNC,), "B": (RATE, VSYNC)}


def switches(arguments):
    """Keep only the two flag observations. Never retain an Edge command line."""
    require(
        type(arguments) is list
        and all(type(x) is str for x in arguments)
        and [x for x in arguments if x.split("=")[0] == "--headless"]
        in (["--headless"], ["--headless=new"])
        and all(
            not any(x.startswith(flag + "=") for x in arguments)
            and arguments.count(flag) <= 1
            for flag in (RATE, VSYNC)
        ),
        "ambiguous browser options or headless mode",
    )
    return [flag for flag in (RATE, VSYNC) if flag in arguments]


@asynccontextmanager
async def page(arm):
    """Match relay.environment.desktop's page, scale, content and CDP target."""
    require(arm in FLAGS, "unknown browser arm")
    args = list(FLAGS[arm])
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="msedge", headless=True, args=args)
        try:
            control = await browser.new_browser_cdp_session()
            try:
                actual = switches(
                    (await control.send("Browser.getBrowserCommandLine"))["arguments"]
                )
            finally:
                await control.detach()
            require(set(args) <= set(actual), "requested switch absent from Edge")
            target = await browser.new_page(
                viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1
            )
            await target.route("**/*", lambda route: route.abort())
            await target.set_content(HTML)
            cdp = await target.context.new_cdp_session(target)
            desk = Desktop(target)
            try:
                yield desk, cdp, {"edge": browser.version, "switches": actual}
            finally:
                await desk.settle()
        finally:
            await browser.close()
