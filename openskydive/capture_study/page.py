"""Opt-in browser flags on an owned, network-blocked headless Relay page."""

from contextlib import asynccontextmanager

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..relay.environment import HTML, Desktop

AUTOMATION = "--enable-automation"
RATE = "--disable-frame-rate-limit"
VSYNC = "--disable-gpu-vsync"
FLAGS = {"A": (), "L": (RATE,), "V": (VSYNC,), "B": (RATE, VSYNC)}


def switches(arguments):
    """Require the common flag and headless mode; return only experimental flags."""
    require(
        type(arguments) is list
        and all(type(x) is str for x in arguments)
        and [x for x in arguments if x.split("=")[0] == "--headless"]
        in (["--headless"], ["--headless=new"])
        and arguments.count(AUTOMATION) == 1
        and all(
            not any(x.startswith(flag + "=") for x in arguments)
            and arguments.count(flag) <= 1
            for flag in (AUTOMATION, RATE, VSYNC)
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
        try:
            browser = await pw.chromium.launch(
                channel="msedge", headless=True, args=[AUTOMATION, *args]
            )
        except PlaywrightError as exc:
            # Launch errors can contain a complete command line.
            raise RuntimeError("Edge launch failed: " + type(exc).__name__) from None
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
                yield (
                    desk,
                    cdp,
                    {
                        "edge": browser.version,
                        "automation": True,
                        "headless": True,
                        "switches": actual,
                    },
                )
            finally:
                await desk.settle()
        finally:
            await browser.close()
