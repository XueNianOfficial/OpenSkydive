"""Offline HTML replay packager and overview screenshot renderer for Stage 15 Duplex."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from . import ARENA_SHAPE, OUT, ROOT

LIVE = OUT / "live"


def _referenced_frames(row: dict) -> set[int]:
    indices: set[int] = set()
    if row.get("initial_frame") is not None:
        indices.add(int(row["initial_frame"]))
    for act in row.get("actions", []):
        for key in ("frame", "draft_frame"):
            if act.get(key) is not None:
                indices.add(int(act[key]))
        for chk in act.get("checks", []):
            if chk.get("frame") is not None:
                indices.add(int(chk["frame"]))
    return indices


def store_trial(row: dict, images: list[np.ndarray], base_dir: Path | None = None) -> Path:
    """Persist real mss RGB frames and the trial trace JSON for offline HTML playback."""
    live_dir = base_dir or LIVE
    dest = live_dir / str(row["case"])
    dest.mkdir(parents=True, exist_ok=True)
    for old_png in dest.glob("*.png"):
        old_png.unlink()
    for i, rgb in enumerate(images):
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB image, got {arr.shape}")
        if arr.shape != ARENA_SHAPE:
            raise ValueError(f"Expected arena frame {ARENA_SHAPE}, got {arr.shape}")
        if not cv2.imwrite(str(dest / f"{i}.png"), arr[:, :, ::-1]):
            raise OSError(f"Failed writing frame {i} to {dest}")
    (dest / "trace.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    return dest


def export(
    rows: list[dict],
    mode: str = "duplex_full",
    base_dir: Path | None = None,
) -> list[dict]:
    """Validate frame-to-trace integrity and generate standalone offline index.html."""
    live_dir = base_dir or LIVE
    payload = [
        row
        for row in rows
        if row.get("mode") == mode and len(_referenced_frames(row)) > 0
    ]
    if not payload:
        return []
    payload.sort(key=lambda r: int(r["case"]))
    for row in payload:
        directory = live_dir / str(row["case"])
        trace_file = directory / "trace.json"
        if not trace_file.is_file():
            raise FileNotFoundError(trace_file)
        saved = json.loads(trace_file.read_text(encoding="utf8"))
        current = json.loads(json.dumps(row))
        if saved != current:
            raise ValueError(f"Stale or mixed replay trace in {directory}")
        for idx in sorted(_referenced_frames(row)):
            png = directory / f"{idx}.png"
            if not png.is_file():
                raise FileNotFoundError(png)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    serialized = (
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        .replace("<", r"\u003c")
        .replace("</", r"<\/")
    )
    live_dir.mkdir(parents=True, exist_ok=True)
    index_path = live_dir / "index.html"
    index_path.write_text(template.replace("/*DATA*/", serialized), encoding="utf8")
    print(index_path)
    return payload


def package(
    rows: list[dict],
    mode: str = "duplex_full",
    base_dir: Path | None = None,
    zip_path: Path | None = None,
) -> Path:
    """Export viewer index.html and bundle all referenced screenshots into Duplex-15.zip."""
    live_dir = base_dir or LIVE
    payload = export(rows, mode=mode, base_dir=live_dir)
    if not payload:
        raise ValueError("No replay frames available to package")
    out_zip = zip_path or (OUT / "Duplex-15.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    live_root = live_dir.resolve()
    with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(live_dir / "index.html", "index.html")
        for row in payload:
            case = int(row["case"])
            for idx in sorted(_referenced_frames(row)):
                rel = f"{case}/{idx}.png"
                full = (live_dir / rel).resolve()
                if not full.is_relative_to(live_root):
                    raise ValueError(f"Unsafe archive path {rel}")
                archive.write(full, rel)
    with ZipFile(out_zip) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt zip archive {out_zip}")
        print(out_zip, len(payload), "cases", len(archive.namelist()) - 1, "frames")
    return out_zip


async def render_viewer_png(
    index_html: Path | None = None,
    out_path: Path | None = None,
    case_id: int | None = None,
    frame_idx: int | None = None,
    viewport: tuple[int, int] = (1440, 1020),
) -> Path:
    """Render offline viewer.html into a crisp overview PNG (docs/duplex.png) via headless Edge."""
    from playwright.async_api import async_playwright

    html_path = (index_html or (LIVE / "index.html")).resolve()
    if not html_path.is_file():
        raise FileNotFoundError(html_path)
    target_png = (out_path or (ROOT / "docs" / "duplex.png")).resolve()
    target_png.parent.mkdir(parents=True, exist_ok=True)

    query = []
    if case_id is not None:
        query.append(f"case={int(case_id)}")
    if frame_idx is not None:
        query.append(f"frame={int(frame_idx)}")
    url = html_path.as_uri() + (("?" + "&".join(query)) if query else "")

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        try:
            page = await browser.new_page(
                viewport={"width": viewport[0], "height": viewport[1]},
                device_scale_factor=1.5,
            )
            await page.goto(url, wait_until="load")
            await page.wait_for_timeout(180)
            await page.screenshot(path=str(target_png), full_page=True)
        finally:
            await browser.close()
    print(target_png)
    return target_png


if __name__ == "__main__":
    results_path = ROOT / "research" / "duplex_results.json"
    trials = json.loads(results_path.read_text(encoding="utf8"))["trials"]
    package(trials)
    asyncio.run(render_viewer_png())
