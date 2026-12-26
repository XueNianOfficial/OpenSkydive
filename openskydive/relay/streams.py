"""Language and RGB producers. Only the newest eligible observation is consumed."""

import asyncio
import re
from dataclasses import dataclass
from time import perf_counter as now

from ..atlas.semantic import SYSTEM, parse
from ..studio.capture import Frame
from . import APPS


def instruction(text):
    """The optional final literal is data. Never pass its contents to the planner."""
    match = re.fullmatch(
        r"(.+?)[，,。 ]*(?:并)?(?:记录|写下|保存便签)「([^「」\r\n]{1,16})」[。 ]*",
        text,
    )
    if match:
        return match[1].strip(), match[2]
    if "「" in text or "」" in text:
        raise ValueError("请在指令末尾使用 记录「便签内容」，限 1 到 16 字")
    return text, None


def plan(qwen, text, streaming, send, cancelled):
    """Publish only a completed, validated prefix. Saves wait for final validation."""
    prompt = qwen.tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    emitted = ""

    def publish(code):
        nonlocal emitted
        if not code.startswith(emitted) or any(c not in APPS for c in code):
            raise ValueError("unsupported plan")
        for c in code[len(emitted) :]:
            if not cancelled():
                send(c)
        emitted = code

    def prefix(raw):
        if "|" in raw:
            publish(parse(raw.rsplit("|", 1)[0]))
        return False

    raw, n = qwen.generate_stream_json(
        prompt, 32, prefix if streaming else None, cancelled
    )
    if not cancelled():
        if n == 32:
            raise ValueError("truncated plan")
        publish(parse(raw))
    return raw, n


@dataclass
class Observation:
    frame: Frame
    view: object
    start: float
    end: float


class Eyes:
    def __init__(self, feed, vision, continuous):
        self.feed = feed
        # Existing get-only feeds remain usable. The production Latest source
        # also supplies this terminal-notification contract.
        self._source_health = feed if all(
            callable(getattr(feed, name, None))
            for name in ("check_live", "watch_terminal", "unwatch_terminal")
        ) else None
        self.vision = vision
        self.continuous = continuous
        self.latest = None
        self.signal = asyncio.Event()
        self.spans = []
        self.worker = None
        self.seq = 0
        self.closing = False
        self._pending_capture = None

    async def __aenter__(self):
        if self.continuous:
            if self._source_health is not None:
                self._source_health.watch_terminal(self.signal)
            self.worker = asyncio.create_task(self.produce())
        return self

    async def __aexit__(self, *args):
        if self.worker is not None:
            self.closing = True
            self.signal.set()
            # A quiet source need not publish another frame just to stop Eyes.
            # Cancel only the pending capture coroutine, never the Reader.
            if self._pending_capture is not None:
                self._pending_capture.cancel()
            cancelled = None
            try:
                # asyncio.to_thread cancellation does not stop native inference.
                # Even cancellation of the owner during teardown must drain it
                # before a later episode can reuse the model.
                while not self.worker.done():
                    try:
                        await asyncio.shield(self.worker)
                    except asyncio.CancelledError as exc:
                        if self.worker.cancelled():
                            break
                        cancelled = exc
                    except Exception:
                        break  # Retrieve the worker's original error below.
                try:
                    self.worker.result()
                except BaseException as exc:
                    if cancelled is not None:
                        raise cancelled from exc
                    raise
                if cancelled is not None:
                    raise cancelled
            finally:
                if self._source_health is not None:
                    self._source_health.unwatch_terminal(self.signal)

    async def encode(self, frame):
        t = now()
        view = await asyncio.to_thread(self.vision.see, frame.rgb)
        end = now()
        self.spans.append((t, end))
        return Observation(frame, view, t, end)

    async def produce(self):
        try:
            while not self.closing:
                self._pending_capture = asyncio.ensure_future(
                    self.feed.get(seq=self.seq)
                )
                try:
                    frame = await self._pending_capture
                except asyncio.CancelledError:
                    if self.closing and not asyncio.current_task().cancelling():
                        return
                    raise
                finally:
                    self._pending_capture = None
                if self.closing:
                    return
                self.seq = frame.seq
                obs = await self.encode(frame)
                # A live Reader is not evidence that its capture source is live.
                # Discard the in-flight output if capture failed during encode.
                if self._source_health is not None:
                    self._source_health.check_live()
                if not self.closing:
                    self.latest = obs
                    self.signal.set()
        finally:
            self.signal.set()

    async def get(self, after, seq=0):
        if not self.continuous:
            start = now()
            rgb = await self.feed.acquire()
            self.seq += 1
            return await self.encode(Frame(self.seq, start, now(), rgb))
        async with asyncio.timeout(5):
            while True:
                if self.worker.done():
                    self.worker.result()
                    raise EOFError("vision stopped")
                if self._source_health is not None:
                    self._source_health.check_live()
                if self.closing:
                    raise EOFError("vision stopped")
                x = self.latest
                if x and x.frame.start >= after and x.frame.seq > seq:
                    return x
                self.signal.clear()
                await self.signal.wait()
