"""Local zh-CN synthesis and fixture construction. PCM never leaves local memory."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import wave

import numpy as np

RATE = 16_000
HOP = RATE // 100                  # 10 ms
PERIOD_MS = 20
FRAME = 2 * HOP
TAIL_MS = 1000
RMS = 0.005
VOICES = ("Huihui", "Kangkang", "Yaoyao")
CONTROLS = ("silence", "pulse", "soft", "loud")
GAPS = ("gap500", "gap700")
REVISION = ("放到第一张。", "不对，改成第二张。")
WARMUP = "准备好以后我们再开始。"


def _synth(voice, parts):
    if (voice not in VOICES or not parts or
            any(not isinstance(x, str) or not x.strip() or len(x) > 256 for x in parts)):
        raise ValueError("Invalid synthetic utterance")
    if os.name != "nt":
        raise OSError("The synthesis backend needs local Windows zh-CN voices")
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    args = [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", Path(__file__).with_suffix(".ps1")]
    payload = [{"voice": voice, "text": part} for part in parts]
    result = subprocess.run(
        args, input=json.dumps(payload, ensure_ascii=False).encode(), timeout=70,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise RuntimeError("Offline synthesis failed. Check the installed Windows voice.")
    output = []
    with io.BytesIO(result.stdout) as stream:
        for _ in parts:
            length, = struct.unpack("<I", stream.read(4))
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Incomplete synthesized speech")
            with wave.open(io.BytesIO(data)) as source:
                if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, RATE):
                    raise ValueError("Expected mono 16 kHz 16-bit local synthesis")
                values = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
                output.append(values.astype(np.float32) / 32768.0)
        if stream.read():
            raise ValueError("Unexpected synthesis trailer")
    return output


def silence(duration_ms):
    return np.zeros(RATE * duration_ms // 1000, dtype=np.float32)


def active(hop):
    if hop.shape != (HOP,):
        raise ValueError("Expected one 10 ms analysis window")
    return float(hop @ hop) > HOP * RMS**2


def activity(signal):
    """Fixture alignment and retrospective scoring only. Never called by the VAD."""
    padded = np.pad(signal, (0, -len(signal) % HOP)).reshape(-1, HOP)
    return [i for i, block in enumerate(padded) if active(block)]


def _trim(waveform, *, trim_end):
    hits = activity(waveform)
    if not hits:
        raise ValueError("Silent local synthesis")
    start = hits[0] * HOP
    end = (hits[-1] + 1) * HOP if trim_end else len(waveform)
    return waveform[start:end], start


def _noise(control):
    samples = silence(1200)
    if control == "pulse":
        samples[:HOP] = .1
    elif control in ("soft", "loud"):
        # Deterministic, zero-centred, bounded noise. Both controls have the same signs.
        signs = np.random.default_rng(1012027).integers(0, 2, size=RATE//2, dtype=np.int8) * 2 - 1
        samples[:len(signs)] = signs * (.002 if control == "soft" else .012)
    return samples


def digest(signal):
    canonical = np.ascontiguousarray(signal, dtype="<f4")
    return {"samples": len(canonical), "sha256": hashlib.sha256(canonical).hexdigest()}


@dataclass
class Source:
    samples: np.ndarray
    removed: int
    originals: tuple = ()

    def fingerprints(self):
        return {"before": list(self.originals), "after": digest(self.samples)}

    def clear(self):
        self.samples.fill(0)

    def blocks(self, onset_ms):
        if type(onset_ms) is not int or not 0 <= onset_ms <= 10_000 or onset_ms % 10:
            raise ValueError("Onset must be a whole 10 ms hop")
        lead = RATE * onset_ms // 1000
        end = lead + len(self.samples)
        eof_chunk = (end + FRAME - 1) // FRAME
        frames = np.zeros((eof_chunk + TAIL_MS // PERIOD_MS, FRAME), dtype=np.float32)
        frames.ravel()[lead:end] = self.samples
        return frames, eof_chunk


def make(item):
    """Build a source on the fixture side only. Text is never sent to the recognizer."""
    control, voice = item.get("control"), item.get("voice")
    if control in CONTROLS:
        if item.get("text"):
            raise ValueError("Acoustic controls cannot carry an utterance")
        signal = _noise(control)
        return Source(signal, 0, (digest(signal),))
    if control in GAPS:
        if item.get("text"):
            raise ValueError("Fixed pauses use the registered development phrase")
        parts = REVISION
    elif control is None:
        parts = (item["text"],)
    else:
        raise ValueError("Unknown acoustic control")
    waves = _synth(voice, parts)
    try:
        originals = tuple(digest(w) for w in waves)
        first, removed = _trim(waves[0], trim_end=bool(control))
        if not control:
            return Source(first.copy(), removed, originals)
        second, _ = _trim(waves[1], trim_end=False)
        return Source(np.concatenate([first, silence(int(control[3:])), second]), removed, originals)
    finally:
        for waveform in waves:
            waveform.fill(0)
