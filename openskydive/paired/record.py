"""Capture model evidence before parsing; keep simulator labels out of inference."""

from hashlib import sha256
from time import perf_counter as now

import cv2
import numpy as np

from ..relay import BUTTONS, STRIDE, WIDTH
from ..relay.model import View
from ..studio.capture import Latest


def save_rgb(directory, rgb):
    gallery = directory / "images"
    gallery.mkdir(exist_ok=True)
    key = sha256(rgb).hexdigest()
    file = gallery / f"{key}.png"
    if not file.exists() and not cv2.imwrite(
        str(file), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ):
        raise OSError(file)
    return key


class Prediction(View):
    """Expose the existing Relay grid to the scheduler without changing locate()."""

    @staticmethod
    def index(key):
        if key == "page_flip":
            return BUTTONS.index(">")
        if not isinstance(key, str) or len(key) != 1:
            raise ValueError("expected one Relay button")
        return BUTTONS.index(key)

    def score_of(self, key):
        return float(self.scores[self.index(key)])

    def xy_of(self, key):
        row, col = divmod(int(self.cells[self.index(key)]), WIDTH // STRIDE)
        return STRIDE * col + STRIDE // 2, STRIDE * row + STRIDE // 2


class Journal:
    def __init__(self):
        self.origin = now()
        self.frames = []
        self.readings = []
        self.reads = []
        self.boundaries = []
        self.decoding = []
        self.bindings = []
        self.effects = []
        self.receipts = []
        self.demands = []
        self.rejects = []

    def at(self, value=None):
        return round(((now() if value is None else value) - self.origin) * 1000, 6)

    def dump(self, directory):
        """Hash and compress after the measured interval, once per distinct RGB image."""
        captures = []
        for f in self.frames:
            key = save_rgb(directory, f.rgb)
            captures.append(
                {
                    "seq": f.seq,
                    "start": self.at(f.start),
                    "end": self.at(f.end),
                    "rgb": key,
                }
            )
        return {
            "captures": captures,
            **{k: v for k, v in vars(self).items() if k not in ("origin", "frames")},
        }


class BrowserLatest(Latest):
    """Latest's unmodified capture loop, with an offline copy of each publication."""

    def __init__(self, acquire, journal):
        self.journal = journal
        super().__init__(acquire)

    @property
    def latest(self):
        return self._latest

    @latest.setter
    def latest(self, frame):
        self._latest = frame
        if frame is not None:
            self.journal.frames.append(frame)


class Passive:
    """Advertise passive waits only for a running Studio Latest producer."""

    continuous = True

    def __init__(self, source):
        if not isinstance(source, Latest) or source.worker is None:
            raise TypeError("a running Latest is required")
        self.source = source
        self.check()

    @property
    def _error(self):
        worker = self.source.worker
        if worker.cancelled():
            return EOFError("capture cancelled")
        if worker.done():
            return worker.exception() or EOFError("capture stopped")
        if self.source.stopped:
            return EOFError("capture closing")
        return None

    def check(self):
        error = self._error
        if error:
            raise RuntimeError("passive browser feed unavailable") from error

    def watch_terminal(self, signal):
        self.source.watch_terminal(signal)

    def unwatch_terminal(self, signal):
        self.source.unwatch_terminal(signal)

    @property
    def latest(self):
        self.check()
        return self.source.latest

    async def get(self, *, seq=0):
        self.check()
        result = await self.source.get(seq=seq)
        self.check()
        return result


class RecordedVision:
    """Only predictions cross this interface. Ground truth stays with the scorer."""

    def __init__(self, vision, journal):
        self.vision = vision
        self.receipt = self
        self.journal = journal

    def see(self, rgb):
        view = self.vision.see(rgb)
        return Prediction(view.scores, view.cells)

    def judge(self, before, after, goal, kind):
        t = self.journal.at()
        verdict, raw = self.vision.judge(before, after, goal, kind)
        self.journal.effects.append(
            {"start": t, "end": self.journal.at(), "raw": raw, "verdict": verdict}
        )
        return verdict, raw

    def changed(self, before, after):
        t = self.journal.at()
        mismatch = self.vision.receipt.changed(before, after)
        self.journal.receipts.append(
            {"start": t, "end": self.journal.at(), "mismatch": mismatch}
        )
        return mismatch


class RecordedQwen:
    """A decoder may return a malformed suffix or be cancelled during prefill."""

    def __init__(self, model, journal, version):
        self.model = model
        self.tok = model.tok
        self.journal = journal
        self.row = {"version": version, "prefixes": [], "published": []}

    def generate_stream_json(self, prompt, limit, stop_fn, cancelled):
        row = self.row
        self.journal.decoding.append(row)
        row.update(start=self.journal.at(), prompt=prompt, max_new_tokens=limit)

        def observe(raw):
            row["prefixes"].append([self.journal.at(), raw])
            return stop_fn(raw)

        try:
            raw, tokens = self.model.generate_stream_json(
                prompt, limit, observe if stop_fn else None, cancelled
            )
            row.update(raw=raw, tokens=tokens)
            return raw, tokens
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            row.update(end=self.journal.at(), cancelled=cancelled())

    def final_gate(self, cancelled):
        """Record the actual cancellation checks in plan() after generation returns."""
        checks = self.row["final_checks"] = []

        def check():
            if "end" not in self.row:
                return cancelled()
            start = self.journal.at()
            result = cancelled()
            checks.append([start, self.journal.at(), result])
            return result

        return check


def verify_rgb(file, key):
    rgb = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if rgb is None or sha256(np.ascontiguousarray(rgb[:, :, ::-1])).hexdigest() != key:
        raise ValueError(f"missing or mismatched RGB: {file}")
