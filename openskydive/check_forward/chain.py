"""Read-only checks of the sealed, private process tree and its clock anchors."""

from bisect import bisect_right
from dataclasses import asdict
from datetime import datetime, timedelta
from itertools import pairwise

from . import ADDENDUM, DESIGN, FORMAT, MS, require
from .plan import PINS, population, sessions
from .store import digest, fingerprint, read, stable
from .supervise import EDGE, SECONDS, STAGE, contained
from .timeline import ordered

PHASES = (
    "loading",
    "loaded",
    "launch",
    "page",
    "continuous",
    "reader_drained",
    "capture_drained",
    "sealed_page",
    "browser_closed",
)


def utc(text):
    time = datetime.fromisoformat(text)
    require(time.utcoffset() == timedelta(0), "missing UTC clock")
    return time


def directory(folder, names):
    contained(folder)
    require(
        {f.name for f in folder.iterdir()} == set(names), "changed evidence membership"
    )


def files(folder, recorded, names):
    require(set(recorded) == set(names), "changed metadata membership")
    for name in names:
        require(digest(folder / name) == recorded[name], "different sealed metadata")


def monitor_evidence(folder, exit_record):
    """Reconstruct the first joint admission and all launch/exit pairs."""
    from ..page_study.load import valid
    from ..visit_study.admission import COLD, FRESH, LIMIT, eligible, project, tail
    from ..visit_study.journal import rows

    raw = rows(folder / "board.jsonl")
    checks = rows(folder / "checks.jsonl")
    samples = [project(r) for r in raw]
    stamps = [r[0] for r in samples]
    require(stamps and all(a < b for a, b in pairwise(stamps)), "board clock order")
    cold = []
    phases = []
    admitted = False
    last = 0
    for record in checks:
        kind, i, at, n, cpu = (
            record[key] for key in ("phase", "index", "at", "cursor", "cpu")
        )
        require(
            type(i) is int
            and type(n) is int
            and type(at) is int
            and at > last
            and 1 <= n == bisect_right(stamps, at)
            and at - stamps[n - 1] <= FRESH
            and samples[n - 1][3],
            "unbound board check",
        )
        if kind == "cold":
            valid(cpu)
            cold.append(record)
            require(
                not admitted
                and i == len(cold)
                and at <= LIMIT
                and abs(sum(c["cpu"][0] for c in cold) - at) <= FRESH,
                "late or repeated cold admission",
            )
            admitted = eligible(samples, cold)
        else:
            require(admitted, "launch before joint admission")
            if kind == "finish":
                valid(cpu)
                require(abs(cpu[0] - (at - cold[-1]["at"])) <= FRESH, "active duration")
            else:
                require(cpu is None, "unexpected CPU record")
            if kind == "launch":
                start = tail(samples, n)
                require(
                    start is not None and stamps[n - 1] - stamps[start] >= COLD,
                    "invalid launch window",
                )
            phases.append((kind, i))
        last = at
    expected = [(k, i) for i in range(24) for k in ("launch", "exit")]
    require(
        admitted and phases == [*expected, ("finish", 0)], "incomplete resource ledger"
    )
    start = cold[-1]["cursor"] - 1
    require(
        all(
            samples[i][3] and stamps[i] - stamps[i - 1] <= FRESH
            for i in range(start + 1, checks[-1]["cursor"])
        ),
        "board gap during series",
    )
    anchor = exit_record["monitor_origin"]
    release = [anchor + r["at"] for r in checks[len(cold) : -1]]
    cpu = checks[-1]["cpu"]
    return {
        "bounds": list(zip(release[::2], release[1::2], strict=True)),
        "cold_checks": len(cold),
        "board_samples": len(samples),
        "active_cpu_pct": 100 * (cpu[2] - cpu[1]) / cpu[2],
        "min_free_mib": min(r[3] for r in raw),
        "max_temperature": max(r[4] for r in raw),
        "max_age": max(c["at"] - stamps[c["cursor"] - 1] for c in checks),
    }


class Series:
    """Caller supplies a separately checked booking pin, never one read from the run."""

    def __init__(self, folder, spec, booking_pin, sources):
        contained(folder)
        self.folder, self.spec = folder, spec
        manifest = self.manifest = read(folder / "manifest.json")
        self.exit = read(folder / "exit.json")
        self.order = tuple(sessions(spec))
        self.names = [p + a for p, _, _, a, _ in self.order]
        self.booking = booking = manifest["booking"]
        self.pin = booking_pin
        self.chain = self.exit["chain"]
        require(
            fingerprint(booking) == booking_pin
            and booking["stage"] == STAGE
            and stable(manifest["sources"]) == stable(sources)
            and sources["pins"] == PINS
            and booking["revision"] == sources["revision"]
            and booking["sources"] == fingerprint(sources)
            and booking["spec"] == fingerprint(spec)
            and booking["single_use"] is True
            and booking["idle_monitor"] is True
            and booking["scope"] == "owned_relay_headless_cpu_only"
            and sources["format"] == FORMAT
            and sources["edge"] == EDGE
            and sources["design"] == DESIGN
            and sources["addendum"] == ADDENDUM
            and manifest["names"] == self.names
            and self.chain[0] == fingerprint(manifest)
            and stable(manifest["planned"])
            == stable([asdict(r) for r in population(spec)])
            and utc(booking["open"])
            <= utc(manifest["start"])
            <= utc(self.exit["end"])
            < utc(booking["stop"]),
            "unbound booking, source lock, time or population",
        )
        self.previous = utc(manifest["start"])
        self.parent = None
        self.host = None
        self.monitor = None

    def integrity(self):
        require(
            self.exit["complete"] is True
            and "failure" not in self.exit
            and len(self.chain) == len(set(self.chain)) == 25,
            "unfinished collection",
        )
        names = ("manifest.json", "board.jsonl", "checks.jsonl")
        directory(self.folder, [*names, "exit.json", *self.names])
        files(self.folder, self.exit["files"], names)
        self.monitor = monitor_evidence(self.folder, self.exit)

    def session(self, index):
        name = self.names[index]
        folder = self.folder / name
        expected = (
            "ticket.json",
            "clock.json",
            "console.log",
            "started.json",
            "events.json",
            "evidence.json",
            "sealed.json",
        )
        directory(folder, [*expected, "receipt.json", "raw"])
        receipt = read(folder / "receipt.json")
        files(folder, receipt["files"], expected)
        ticket, start, anchor, seal = (
            read(folder / (k + ".json"))
            for k in ("ticket", "started", "clock", "sealed")
        )
        files(folder, seal["files"], ("clock.json", "events.json", "evidence.json"))
        require(
            fingerprint(receipt) == self.chain[index + 1]
            and ticket["prior"] == self.chain[index]
            and ticket["manifest"] == self.chain[0]
            and ticket["booking"] == self.pin
            and ticket["revision"] == self.booking["revision"]
            and ticket["scope"] == self.booking["scope"]
            and ticket["edge"] == EDGE
            and ticket["stage"] == STAGE
            and ticket["runtime"]
            == self.manifest["sources"]["runtime"]
            == anchor["runtime"]
            and ticket["index"] == receipt["index"] == index
            and ticket["name"] == receipt["name"] == anchor["name"] == name
            and ticket["parent"] == anchor["parent"] != anchor["pid"] == receipt["pid"]
            and type(ticket["parent"]) is type(receipt["pid"]) is int
            and min(ticket["parent"], receipt["pid"]) > 0
            and (self.parent is None or self.parent == ticket["parent"])
            and seal["ticket"]
            == receipt["ticket"]
            == anchor["ticket"]
            == start["ticket"]
            == fingerprint(ticket)
            and seal["complete"] is True
            and seal["cuda_initialized"] is False
            and receipt["sealed"] == digest(folder / "sealed.json")
            and (folder / "console.log").stat().st_size == 0
            and "failure" not in receipt,
            "unbound child or failure",
        )
        a, b, stop = (utc(receipt[k]) for k in ("start", "end", "stop"))
        require(
            self.previous <= a <= b < stop == utc(ticket["stop"])
            and stop - a <= timedelta(seconds=SECONDS)
            and b <= utc(self.exit["end"])
            and stop < utc(self.booking["stop"]),
            "overlapping or unbounded child",
        )
        data, evidence = (read(folder / (k + ".json")) for k in ("events", "evidence"))
        j, host = data["journal"], data["settings"]
        initial = receipt["initial"]
        stages = dict(data["stages"])
        require(
            data["session"] == list(self.order[index])
            and data["name"] == name == j["run"]
            and data["format"] == FORMAT
            and data["protocol"] == DESIGN
            and data["addendum"] == ADDENDUM
            and data["ticket"] == receipt["ticket"]
            and data["ready"] is data["complete"] is True
            and "failure" not in data
            and data["edge"] == EDGE
            and host["cuda_initialized"] is False
            and host["torch_threads"] == 1
            and host["opencv_threads"] == 32
            and (self.host is None or host == self.host)
            and fingerprint(data["models"]) == self.spec["models"]
            and data["t0"] == anchor["t0"] == receipt["t0"]
            and not j["decoding"]
            and not j["bindings"]
            and set(evidence) == {"captures", "models", "draws", "inventory"}
            and set(evidence["models"])
            == {"reader", "effect", "receipt", "delta", "gate"}
            and [pair[0] for pair in data["stages"]] == list(PHASES),
            "wrong session conditions",
        )
        require(
            initial["total"] == initial["active"] == 1
            and not initial["terminated"]
            and initial["kernel"] == initial["user"] == 0
            and ordered(
                receipt["created"],
                receipt["suspended"],
                receipt["assigned"],
                initial["before"],
                initial["after"],
                receipt["resumed"],
                start["at"],
                j["origin_bounds"][0],
                j["origin_ns"],
                j["origin_bounds"][1],
                *(stages[k] for k in PHASES[:5]),
                data["events"][0]["at"],
                data["t0"],
                data["t0"] + 10_000 * MS,
                data["events"][-1]["at"],
                *(stages[k] for k in PHASES[5:]),
                seal["at"],
                receipt["exited"],
                receipt["final"]["before"],
                receipt["final"]["after"],
                receipt["checked"],
            ),
            "unbounded or reordered session",
        )
        if self.monitor:
            low, high = self.monitor["bounds"][index]
            require(
                low <= receipt["created"] <= receipt["checked"] <= high,
                "session outside admission ledger",
            )
        self.previous, self.host, self.parent = b, host, ticket["parent"]
        return folder, data, evidence, receipt
