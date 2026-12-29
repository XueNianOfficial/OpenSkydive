"""Optional offline rendering and keyboard checks in a test-only headless binary."""
import os
from pathlib import Path
import tempfile

import pytest


def test_language_replay_in_isolated_shell(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    folder = root/"artifacts"/"demo"
    shell = os.getenv("OPENSKYDIVE_DEMO_SHELL")
    source = os.getenv("OPENSKYDIVE_LANGUAGE_PREVIEW", "language.html")
    if source not in ("language.html", "language-preview.html", "language-candidate.html"):
        raise ValueError("Use an offline L3 replay generated in this tree")
    html = folder/source
    if not shell or not html.is_file():
        pytest.skip("Build the L3 replay and set the isolated headless executable path")
    assert Path(shell).is_file() and Path(shell).stem == "chrome-headless-shell"
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    blocked, errors = [], []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for key in ("TEMP", "TMP", "TMPDIR"):
            monkeypatch.setenv(key, temp)
        with sync_playwright() as browser:
            process = browser.chromium.launch(
                executable_path=shell, headless=True,
                args=["--disable-gpu", "--disable-background-networking", "--disable-sync"])
            ctx = process.new_context(viewport={"width": 1366, "height": 768},
                                      offline=True, service_workers="block")

            def refuse(route):
                blocked.append(route.request.url)
                route.abort()

            ctx.route("**/*", refuse)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content(html.read_text(encoding="utf-8"))
            page.wait_for_function("document.querySelector('#left img').naturalWidth===80", timeout=6500)
            assert page.locator("#which option").count() == 96
            assert page.locator("#which").input_value() == "4"
            assert page.locator("#left .outcome").inner_text() == "最终失败"
            assert page.locator("#right .outcome").inner_text() == "最终成功"
            assert page.locator("#audit").bounding_box()["y"] < 730
            page.screenshot(path=folder/"language-desktop.png")
            page.keyboard.press("Home")
            assert page.locator("#scrub").input_value() == "0"
            page.keyboard.press("ArrowRight")
            assert page.locator("#scrub").input_value() == "1"
            page.keyboard.press("ArrowLeft")
            assert page.locator("#scrub").input_value() == "0"
            page.keyboard.press("Space")
            assert page.locator("#play").inner_text() == "暂停"
            page.keyboard.press("Space")
            assert page.locator("#play").inner_text() == "播放"
            page.keyboard.press("End")
            assert "排空" in page.locator("#phase").inner_text()
            page.locator("#atText").click()
            assert page.locator("#scrub").input_value() == "4"
            page.locator("#atSlow").click()
            assert "采纳" in page.locator("#phase").inner_text()
            for control, target in (("info", "跳转规则"), ("audit", "本批进入"), ("modelData", "原始分数")):
                page.locator("#"+control).click()
                assert target in page.locator("#body").inner_text()
                page.locator("#close").click()
            for pick, number in (("loss", 69), ("twice", 3), ("unclear", 25), ("rescue", 4)):
                page.locator('[data-pick="'+pick+'"]').click()
                assert page.locator("#which").input_value() == str(number)
                if pick == "loss":
                    assert page.locator("#right .outcome").inner_text() == "最终失败"
                elif pick == "unclear":
                    assert page.locator("#left .outcome").inner_text() == "只看风险"
            page.locator("#role").select_option("rule")
            assert "规则" in page.locator("#fastLabel").inner_text()
            page.locator("#swap").select_option("0")
            page.locator("#order").select_option("2")
            page.locator("#receipt").select_option("2")
            page.locator("#atText").click()
            assert page.locator("#scrub").input_value() == "2"
            page.locator("#which").select_option("95")
            assert page.locator("#nextCase").is_disabled()
            for size in (768, 390, 360):
                page.set_viewport_size(dict(width=size, height=812))
                page.locator('[data-pick="loss"]').click()
                page.wait_for_function("Array.from(document.images).every(img=>img.naturalWidth===80)")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert page.locator("#play").bounding_box()["y"] < 775
                if size == 390:
                    page.screenshot(path=folder/"language-mobile.png", full_page=True)
                page.locator("#modelData").click()
                assert page.locator("#dialogTitle").is_visible()
                page.keyboard.press("Escape")
            assert not errors and not blocked
            ctx.close()
            process.close()
