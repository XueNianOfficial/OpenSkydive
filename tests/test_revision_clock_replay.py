"""Portable, model-free T1 reader and optional offline visual checks."""
import os
from pathlib import Path
import tempfile

import pytest

from openskydive.revision_memory import clock_replay as viewer


def test_mock_reader_preserves_counterfactual_clock_and_evidence():
    if not viewer.MOCK.exists():
        pytest.skip("Only the local CPU simulation supplies this optional mock")
    data = viewer.build_mock()
    assert data["mock"] and len(data["items"]) == 1
    pairs = data["items"][0]["pairs"]
    assert len(pairs) == 8
    for p in pairs:
        a, b = p["twins"]
        assert a["target"] != b["target"]
        assert a["times"] != b["times"] and a["source"] == b["source"]
        assert a["run"]["uniform"]["tape"] == b["run"]["uniform"]["tape"]
    html = viewer.build_page(data).decode("utf-8")
    assert "default-src 'none'" in html and "__CLOCK_DATA__" not in html
    assert 'src="http' not in html and 'href="http' not in html


def test_first_eligible_example_selection():
    def trial(values):
        return dict(run={key:dict(ok=bool(value)) for key, value in zip(viewer.ACTIVE, values)})
    pairs = [dict(twins=[trial([1, 1, 1, 1]), trial([0, 1, 0, 0])]),
             dict(twins=[trial([1, 1, 1, 0]), trial([1, 1, 0, 1])])]
    counts, picked = viewer.summary([dict(pred="time", pairs=pairs)])
    assert counts == dict(learned=1, nearest=2, uniform=0, reply_time=0)
    assert picked == dict(failure=[0, 0, "learned"], simple=[0, 0, "nearest"],
                          success=[0, 1, "learned"], delay=[0, 1, "reply_time"])


def test_checked_clock_page():
    if not (viewer.SCORES/"verified.json").exists():
        pytest.skip("Public paired-clock evidence is not present")
    data = viewer.build_public()
    assert not data["mock"] and len(data["items"]) == 48
    assert sum(len(row["pairs"]) for row in data["items"]) == 384
    assert data["totals"]["uniform"] == 0
    if viewer.DEFAULT.exists():
        assert viewer.DEFAULT.read_bytes() == viewer.build_page(data)


def test_optional_browser(monkeypatch):
    shell = os.getenv("OPENSKYDIVE_DEMO_SHELL")
    mode = os.getenv("OPENSKYDIVE_CLOCK_PREVIEW", "public")
    assert mode in ("mock", "public")
    file = viewer.DEFAULT if mode == "public" else viewer.DEFAULT.with_name("clock-mock.html")
    if not shell or not file.is_file():
        pytest.skip("Generate the page first and set a test-only headless shell")
    assert Path(shell).stem == "chrome-headless-shell" and Path(shell).is_file()
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    failures, attempts = [], []
    with tempfile.TemporaryDirectory(dir=file.parent) as root:
        for name in ("TMP", "TEMP", "TMPDIR"):
            monkeypatch.setenv(name, root)
        with sync_playwright() as pw:
            proc = pw.chromium.launch(executable_path=shell, headless=True,
                args=["--disable-gpu", "--disable-background-networking", "--disable-sync"])
            ctx = proc.new_context(offline=True, service_workers="block", viewport={"width":1366,"height":768})

            def refuse(route):
                attempts.append(route.request.url)
                route.abort()

            ctx.route("**/*", refuse)
            page = ctx.new_page()
            page.on("pageerror", lambda e: failures.append(str(e)))
            page.set_content(file.read_text(encoding="utf8"))
            page.wait_for_function("document.querySelectorAll('.twin .live').length===2")
            assert page.locator("#which option").count() == (1 if mode == "mock" else 48)
            assert page.locator(".tape button").count() == 32
            page.screenshot(path=file.with_name(file.stem+"-desktop.png"), full_page=True)
            assert page.locator("#numbers").bounding_box()["y"] < 748
            page.keyboard.press("Home")
            assert page.locator("#scrub").input_value() == "0"
            page.keyboard.press("ArrowRight")
            assert page.locator("#scrub").input_value() == "1"
            page.keyboard.press("End")
            assert int(page.locator("#scrub").input_value()) >= 16
            page.locator('[data-role="uniform"]').click()
            assert page.locator(".estimated").count() == 4
            assert page.locator("#status").inner_text() == "未能两钟全对"
            page.locator('[data-role="reply_time"]').click()
            assert page.locator(".lateRef").count() == 2
            page.locator('[data-role="nearest"]').click()
            page.locator("#order").select_option("2")
            page.locator("#receipt").select_option("4")
            page.locator("#swap").select_option("1")
            page.locator("#text").click()
            assert page.locator("#scrub").input_value() == "4"
            page.locator("#panel1 .tape button").nth(9).click()
            assert page.locator("#scrub").input_value() == "9"
            page.locator("#numbers").click()
            assert "时钟乙" in page.locator("#body").inner_text()
            page.keyboard.press("Escape")
            if mode == "public":
                page.locator("#which").select_option("47")
                assert page.locator("#next").is_disabled()
            for width in (768, 390, 360):
                page.set_viewport_size(dict(width=width, height=812))
                page.locator('[data-role="learned"]').click()
                page.wait_for_function("Array.from(document.images).every(img=>img.naturalWidth===80)")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                if width == 390:
                    page.screenshot(path=file.with_name(file.stem+"-mobile.png"), full_page=True)
                page.locator("#help").click()
                page.locator("#close").click()
            assert not failures and not attempts
            ctx.close()
            proc.close()
