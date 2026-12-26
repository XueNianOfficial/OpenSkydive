"""Measure stimulus-to-Reader latency on isolated Edge canvas updates."""

import argparse
import asyncio
import base64
import gzip
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from playwright.async_api import async_playwright

from ..recall import load_reader
from ..recall.train import digest
from ..relay import APPS, BUTTONS, HEIGHT, WIDTH
from ..relay import OUT as RELAY
from ..relay.desk import render, sample
from ..relay.model import read_grid, shrink
from ..studio.capture import browser_feed, screencast_feed
from . import OUT
from .metrics import script, summarize, trial_modes
from .transport import clean, identify, now, page_source


def images(seed):
    base = sample(seed)
    encoded = []
    for app in APPS:
        rgb, _, _ = render(replace(base, window=app))
        png = cv2.imencode(".png", rgb[:, :, ::-1])[1]
        encoded.append("data:image/png;base64," + base64.b64encode(png).decode())
    return encoded


async def calibrate(page):
    samples = []
    for _ in range(12):
        start = now()
        tick = await page.evaluate("performance.now()")
        end = now()
        samples.append((end - start, (start + end) / 2 - tick))
    return min(samples)


@torch.inference_mode()
def classify(net, frame):
    logits = net(torch.from_numpy(clean(frame))[None])
    scores, _ = read_grid(logits)
    return scores[0, len(BUTTONS) : len(BUTTONS) + len(APPS)].tolist()


class StaticGate:
    """Skip repeats for at most 100 ms. Optional area tolerance can hide small edits."""

    def __init__(self, area=False, contrast=False):
        self.area = area
        self.contrast = contrast
        self.previous = None
        self.at = None
        self.skipped = []

    def unchanged(self, pixels):
        if not self.area:
            return cv2.norm(pixels, self.previous, cv2.NORM_INF) == 0
        r, g, b = cv2.split(cv2.absdiff(pixels, self.previous))
        delta = cv2.max(cv2.max(r, g), b)
        if self.contrast:
            delta = cv2.threshold(delta, 32, 255, cv2.THRESH_BINARY)[1]
        return cv2.countNonZero(delta) < 128

    def accept(self, frame, at, seq):
        pixels = clean(frame)
        if self.previous is not None and at - self.at < 100 and self.unchanged(pixels):
            self.skipped.append(seq)
            return False
        self.previous = pixels
        self.at = at
        return True


class Latest:
    """Bound encoder backlog to the most recent observation. IDs do not enter inference."""

    def __init__(self, net, gate=None):
        self.gate = gate
        self.net = net
        self.pending = None
        self.ready = asyncio.Event()
        self.rows = []
        self.overwritten = 0
        self.unknown = 0
        self.repeated = 0
        self.last = 0
        self.closed = False

    def offer(self, frame, at, meta):
        seq = identify(frame)
        if not seq:
            self.unknown += 1
            return
        if seq <= self.last:
            self.repeated += 1
            return
        self.last = seq
        if self.gate is not None and not self.gate.accept(frame, at, seq):
            return
        if self.pending is not None:
            self.overwritten += 1
        self.pending = (seq, frame, at, meta)
        self.ready.set()

    async def encode(self):
        while not self.closed or self.pending is not None:
            await self.ready.wait()
            self.ready.clear()
            if self.pending is None:
                return
            seq, frame, at, meta = self.pending
            self.pending = None
            start = now()
            scores = await asyncio.to_thread(classify, self.net, frame)
            self.rows.append(
                {
                    "id": seq,
                    "in": at,
                    "start": start,
                    "end": now(),
                    "scores": scores,
                    "meta": meta,
                }
            )


@asynccontextmanager
async def captures(mode, cdp, box):
    if mode in ("pull", "cast"):

        async def ingest(feed):
            seq = 0
            while True:
                frame = await feed.get(seq=seq, timeout=10)
                seq = frame.seq
                small = shrink(frame.rgb)
                box.offer(small, now(), {"source_seq": seq})

        cm = browser_feed(cdp) if mode == "pull" else screencast_feed(cdp)
        async with cm as feed:
            task = asyncio.create_task(ingest(feed))
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
    else:
        yield


async def trial(browser, net, seed, mode, pictures, motion):
    context = await browser.new_context(viewport={"width": WIDTH, "height": HEIGHT})
    try:
        page = await context.new_page()
        cdp = await context.new_cdp_session(page)
        gate = (
            StaticGate(area=mode != "video_static", contrast=mode == "video_contrast")
            if mode in ("video_static", "video_area", "video_contrast")
            else None
        )
        box = Latest(net, gate)
        sequence = script(seed)
        async with page_source(box.offer) as url:
            await page.goto(url)
            await page.evaluate(
                "c=>window.prepare(c)",
                {
                    "mode": "video" if gate else mode,
                    "images": pictures,
                    "motion": motion,
                },
            )
            before = await calibrate(page)
            worker = asyncio.create_task(box.encode())
            try:
                async with captures(mode, cdp, box):
                    async with asyncio.timeout(20):
                        log = await page.evaluate("s=>window.play(s)", sequence)
            finally:
                box.closed = True
                box.ready.set()
                await worker
            after = await calibrate(page)
        offset = (before[1] + after[1]) / 2
        drift = abs(after[1] - before[1])
        for row in box.rows:
            for key in ("in", "start", "end"):
                row[key] = round(row[key] - offset, 6)
        return {
            "mode": mode,
            "seed": seed,
            "sequence": sequence,
            "log": log,
            "rows": box.rows,
            "repeated": box.repeated,
            "unknown": box.unknown,
            "overwritten": box.overwritten,
            "skipped": gate.skipped if gate else [],
            "rtt": [before[0], after[0]],
            "drift": drift,
        }
    finally:
        await context.close()


async def run(path, count, output, threads, pair_static, motion, contrast):
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    net = load_reader(path)
    trials = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="msedge", headless=True)
        try:
            version = browser.version
            for i in range(count):
                seed = (28501 if contrast else 27501) + i
                pictures = images(seed)
                for mode in trial_modes(i, pair_static, motion, contrast):
                    result = await trial(
                        browser, net, seed, mode, pictures, motion or contrast
                    )
                    print(
                        seed,
                        mode,
                        len(result["rows"]),
                        result["log"]["errors"][:1],
                        flush=True,
                    )
                    trials.append(result)
        finally:
            await browser.close()
    output.mkdir(parents=True, exist_ok=True)
    record = {
        "edge": version,
        "threads": threads,
        "pair_static": pair_static,
        "motion": motion,
        "contrast": contrast,
        "reader_sha256": digest(path),
        "torch": str(torch.__version__),
        "trials": trials,
    }
    data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
    (output / "video.json.gz").write_bytes(gzip.compress(data, mtime=0))
    report = json.dumps(summarize(record), indent=2, allow_nan=False)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=RELAY / "observer.pt")
    parser.add_argument("--count", type=int, default=8)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair-static", action="store_true")
    group.add_argument("--motion", action="store_true")
    group.add_argument("--contrast", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("positive layout and thread counts required")
    asyncio.run(
        run(
            args.reader,
            args.count,
            args.output,
            args.threads,
            args.pair_static,
            args.motion,
            args.contrast,
        )
    )


if __name__ == "__main__":
    main()
