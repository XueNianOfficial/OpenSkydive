"""Optional local rendering check. Requires the isolated test Headless Shell and generated replay."""
import os
from pathlib import Path
import tempfile

import pytest

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"artifacts"/"demo"


def test_replay_in_offline_headless_shell(monkeypatch):
    shell = os.getenv("OPENSKYDIVE_DEMO_SHELL")
    if not shell or not (OUT/"index.html").is_file():
        pytest.skip("Set OPENSKYDIVE_DEMO_SHELL to a test-only shell after building the replay")
    assert Path(shell).is_file() and Path(shell).stem == "chrome-headless-shell"
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    blocked, errors = [], []
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        for name in ("TEMP", "TMP", "TMPDIR"):
            monkeypatch.setenv(name, temp)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shell, headless=True,
                args=["--disable-gpu", "--disable-background-networking", "--disable-sync"])
            context = browser.new_context(viewport={"width": 1366, "height": 768},
                                          service_workers="block", offline=True)
            def refuse(route):
                blocked.append(route.request.url)
                route.abort()
            context.route("**/*", refuse)
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_content((OUT/"index.html").read_text(encoding="utf-8"))
            page.wait_for_function("document.querySelector('#screen').naturalWidth === 80", timeout=6000)
            page.screenshot(path=OUT/"desktop.png")
            assert page.locator(".result").bounding_box()["y"] < 730
            assert page.locator("#slot1 img").count() == 1
            assert page.locator("#clock").inner_text().endswith("ms")
            page.locator("#details").click()
            assert "GRU" in page.locator("#dialogBody").inner_text()
            page.locator("#close").click()
            for request in range(4):
                page.locator(f'button[data-req="{request}"]').click()
                assert page.locator(f'button[data-req="{request}"]').get_attribute("aria-pressed") == "true"
            page.locator('button[data-req="0"]').click()
            page.locator("#edit").select_option("3")
            page.locator("#late").select_option("10")
            assert page.locator("#clock").inner_text() == "+500 ms"
            assert "取消" in page.locator("#intent").inner_text()
            page.locator("#swap").uncheck()
            page.locator("#writers button").last.click()
            page.locator("#fork").click()
            assert page.locator("#clock").inner_text() == "0 ms"
            page.locator("#prev").click()
            assert page.locator("#clock").inner_text().startswith("-")
            page.locator("#next").click()
            page.locator("#slot0").click()
            assert "写入" in page.locator("#phase").inner_text()
            page.locator("#play").click()
            page.wait_for_timeout(80)
            page.locator("#play").click()
            page.locator("#case").select_option("3")
            page.locator("#edit").select_option("-1")
            page.locator("#swap").check()
            page.locator("#writers button").first.click()
            for width, height in ((1366, 768), (1024, 768), (360, 788), (390, 844)):
                page.set_viewport_size({"width": width, "height": height})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                assert page.locator("#start").bounding_box()["height"] <= 34
                assert page.locator("#fork").bounding_box()["height"] <= 34
            page.wait_for_timeout(160)
            page.screenshot(path=OUT/"mobile.png", full_page=True)
            context.close()
            browser.close()
    assert not errors, errors
    assert not blocked, blocked
