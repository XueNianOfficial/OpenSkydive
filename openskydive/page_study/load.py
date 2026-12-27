"""Read-only Windows system load samples. Do not alter competing processes."""

import ctypes
import json
from datetime import UTC, datetime
from time import perf_counter_ns, sleep

from ..paired.evidence import require, run_path

SECOND = 1_000_000_000
LIMIT = 420
INTERVALS = 15


def totals():
    clock = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemTimes
    clock.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 3
    clock.restype = ctypes.c_int
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if not clock(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        raise ctypes.WinError(ctypes.get_last_error())
    return perf_counter_ns(), idle.value, kernel.value + user.value


def valid(sample):
    require(
        type(sample) is list
        and len(sample) == 3
        and all(type(x) is int for x in sample)
        and sample[0] > 0
        and 0 <= sample[1] <= sample[2]
        and sample[2] > 0,
        "invalid system clock sample",
    )


def eligible(sample):
    valid(sample)
    dt, idle, total = sample
    return 900_000_000 <= dt <= 1_250_000_000 and 100 * (total - idle) <= 35 * total


def admitted(samples):
    return len(samples) >= INTERVALS and all(map(eligible, samples[-INTERVALS:]))


def verify(samples):
    require(
        type(samples) is list and INTERVALS <= len(samples) <= LIMIT,
        "incomplete system screen",
    )
    for v in samples:
        valid(v)
    require(
        admitted(samples)
        and sum(v[0] for v in samples) <= LIMIT * SECOND
        and not any(admitted(samples[:n]) for n in range(INTERVALS, len(samples))),
        "unexpected system admission",
    )


def verify_guard(guard, wave):
    verify(guard["samples"])
    start, end, limit = (
        datetime.fromisoformat(guard[key]) for key in ("start", "admitted", "latest")
    )
    label = "trace-raw-rpage-screen-" + start.strftime("%Y%m%d-%H%M%S-%f")
    duration = sum(v[0] for v in guard["samples"]) / SECOND
    require(
        guard["wave"] == wave
        and guard["screen"] == label
        and all(v.tzinfo and not v.utcoffset() for v in (start, end, limit))
        and start < end < limit
        and (limit - start).total_seconds() <= 900
        and abs((end - start).total_seconds() - duration) < 1,
        "wrong wave or inconsistent admission clocks",
    )
    return label


def ledger(path):
    records = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    require(records, "empty CPU sample ledger")
    for record in records:
        valid(record)
    return records


def original_guard(guard, wave):
    label = verify_guard(guard, wave)
    require(
        ledger(run_path(label) / "samples.jsonl") == guard["samples"],
        "different CPU admission ledger",
    )


class Monitor:
    def __init__(self, stream):
        self.stream = stream
        self.samples = []
        self.previous = totals()
        self.start = self.previous[0]

    def sample(self):
        current = totals()
        values = [b - a for a, b in zip(self.previous, current, strict=True)]
        valid(values)
        self.stream.write(json.dumps(values) + "\n")
        self.stream.flush()
        self.samples.append(values)
        self.previous = current


def screen(wave, latest):
    start = datetime.now(UTC)
    require(
        latest.tzinfo is not None
        and not latest.utcoffset()
        and 0 < (latest - start).total_seconds() <= 900,
        "provide the current reservation's UTC launch cutoff",
    )
    label = "trace-raw-rpage-screen-" + start.strftime("%Y%m%d-%H%M%S-%f")
    folder = run_path(label)
    folder.mkdir(exist_ok=False, parents=True)
    with (folder / "samples.jsonl").open("x", encoding="utf8", newline="\n") as f:
        meter = Monitor(f)
        for _ in range(LIMIT):
            if (
                perf_counter_ns() + SECOND > meter.start + LIMIT * SECOND
                or datetime.now(UTC) >= latest
            ):
                break
            sleep(1)
            meter.sample()
            now = datetime.now(UTC)
            if (
                admitted(meter.samples)
                and now < latest
                and meter.previous[0] - meter.start <= LIMIT * SECOND
            ):
                verify(meter.samples)
                return {
                    "wave": wave,
                    "screen": label,
                    "start": start.isoformat(),
                    "admitted": now.isoformat(),
                    "latest": latest.isoformat(),
                    "samples": meter.samples,
                }
    print(label, "no launch", len(meter.samples), flush=True)
    return None
