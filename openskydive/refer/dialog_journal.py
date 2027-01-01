"""Durable per-request receipts for the two-turn study. No model or clocks here."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path


FILENAME = "requests.log"
TURNS = ("first", "reply")


def _json(record):
    return json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _line(record):
    # Detect torn and corrupted writes. The caller separately records the file digest.
    payload = _json(record)
    return hashlib.sha256(payload).hexdigest().encode() + b" " + payload + b"\n"


def _events(data):
    for raw in data.splitlines(keepends=True):
        checksum, delimiter, payload = raw.partition(b" ")
        if (not delimiter or not payload.endswith(b"\n")
                or hashlib.sha256(payload[:-1]).hexdigest().encode() != checksum):
            raise ValueError("Corrupt or partial dialog journal entry")
        yield json.loads(payload)


@dataclass
class Receipt:
    config: dict
    sessions: list[dict]
    answers: list[dict]
    data: bytes


def read(path: Path, items: list[dict]) -> Receipt:
    """Replay only a continuous prefix. An unmatched dispatch cannot safely be retried."""
    data = path.read_bytes()
    events = iter(_events(data))
    first = next(events, None)
    if not first or first.get("event") != "config":
        raise ValueError("Missing dialog journal header")
    config = first["config"]
    sessions, answers = [], []
    pending = None
    for row in events:
        if row["event"] == "session":
            if (pending is not None or row["offset"] != len(answers)
                    or len(answers) >= len(items) * 2
                    or (sessions and sessions[-1]["exitcode"] is not None)):
                raise ValueError("Invalid dialog session boundary")
            sessions.append(dict(offset=row["offset"], backend=row["backend"],
                                 warmup_ns=row["warmup_ns"], exitcode=None))
        elif row["event"] == "closed":
            if (not sessions or sessions[-1]["exitcode"] is not None or row["exitcode"] != 0
                    or pending is not None or len(answers) != len(items) * 2):
                raise ValueError("Unexpected dialog worker close")
            sessions[-1].update(exitcode=row["exitcode"], backend=row["backend"])
        else:
            n = len(answers)
            if (not sessions or n >= len(items) * 2 or row["index"] != n
                    or row["turn"] != TURNS[n % 2] or row["id"] != items[n // 2]["id"]):
                raise ValueError("Dialog order differs from recorded input")
            if row["event"] == "dispatch" and pending is None:
                pending = n
            elif row["event"] == "answer" and pending == n:
                answers.append(row["answer"])
                pending = None
            else:
                raise ValueError("Repeated or out-of-order dialog request")
    if pending is not None:
        raise ValueError("Dispatch without a durable answer; refusing to repeat the request")
    return Receipt(config, sessions, answers, data)


class Journal:
    """Create a fresh log. Continue a checked prefix without editing the old log."""

    def __init__(self, path: Path, config: dict, receipt: Receipt | None):
        self.path, self.config, self.receipt = path, config, receipt

    def __enter__(self):
        self.file = self.path.open("xb")
        try:
            if self.receipt is None:
                self.append("config", config=self.config)
            else:
                self._write(self.receipt.data)
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *args):
        self.file.close()

    def _write(self, data):
        self.file.write(data)
        self.file.flush()
        os.fsync(self.file.fileno())

    def append(self, event, **fields):
        self._write(_line(dict(event=event, **fields)))
