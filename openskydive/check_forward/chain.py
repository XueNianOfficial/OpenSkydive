"""Read-only checks of the sealed, private process tree and its clock anchors."""

from bisect import bisect_right
from dataclasses import asdict
from datetime import datetime, timedelta
from itertools import pairwise

from . import ADDENDUM, DESIGN, FORMAT, MS, require
from .disclosure import sha
from .job import anchor_matches
from .plan import PINS, population, sessions
from .store import digest, fingerprint, read, stable
from .supervise import EDGE, SECONDS, STAGE, attempt_files, booking_window, contained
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
        folder.is_dir() and {f.name for f in folder.iterdir()} == set(names),
        "changed evidence membership",
    )


def files(folder, recorded, names):
    require(set(recorded) == set(names), "changed metadata membership")
    for name in names:
        require(digest(folder / name) == recorded[name], "different sealed metadata")


def launch_prefix(record, names):
    """The intent precedes mkdir. The inventory records only directories still present."""
    chain, intents, attempts = (record[k] for k in ("chain", "intents", "attempts"))
    require(
        type(record["complete"]) is bool
        and type(chain) is list
        and chain
        and len({sha(item) for item in chain}) == len(chain)
        and type(intents) is list
        and intents == names[: len(intents)]
        and 0 <= len(chain) - 1 <= len(intents) <= len(chain)
        and type(attempts) is dict
        and set(attempts) <= set(intents)
        and all(type(items) is dict for items in attempts.values())
        and (not record["complete"] or len(chain) == len(names) + 1),
        "inconsistent launch prefix",
    )
    return len(intents)


def monitor_evidence(folder, exit_record):
    """A broken suffix never proves absence, even when earlier receipts are valid."""
    from ..overlap.disclosure import strict_json

    def stream(name):
        records = []
        with (folder / name).open("rb") as source:
            for line in source:
                try:
                    require(line.endswith(b"\n"), "truncated resource record")
                    records.append(strict_json(line))
                except (ValueError, TypeError, OverflowError):
                    return records, False
        return records, True

    raw, board_intact = stream("board.jsonl")
    checks, checks_intact = stream("checks.jsonl")
    if board_intact and checks_intact:
        try:
            return resource_checks(raw, checks, exit_record)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            pass
    # These bytes are already pinned by the collection exit. Never skip a
    # broken row, substitute a different launch, or alter the original chain.
    # A later sample beyond the exit proves the last cursor on a truncated board.
    from ..visit_study.admission import project

    good = []
    for sample in raw:
        try:
            at = project(sample)[0]
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            board_intact = False
            break
        require(not good or at > good[-1][0], "ambiguous board clock")
        good.append(sample)
    for n in range(len(checks), 0, -1):
        end = checks[n - 1]
        if (
            type(end) is not dict
            or end.get("phase") != "exit"
            or type(end.get("at")) is not int
            or not good
            or (not board_intact and good[-1][0] <= end["at"])
        ):
            continue
        try:
            return resource_checks(good, checks[:n], exit_record, prefix_only=True)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            continue
    raise ValueError("no independently monitored session prefix")


def resource_checks(raw, checks, exit_record, *, prefix_only=False):
    from ..page_study.load import valid
    from ..visit_study.admission import COLD, FRESH, LIMIT, eligible, project, tail

    require(type(raw) is list and type(checks) is list, "invalid resource streams")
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
            set(record) == {"phase", "index", "at", "cursor", "cpu"}
            and type(i) is int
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
                good = start is not None and stamps[n - 1] - stamps[start] >= COLD
                require(
                    good
                    or (
                        record is checks[-1]
                        and not exit_record["complete"]
                        and i == len(exit_record["chain"]) - 1
                        and len(exit_record["intents"]) == i
                    ),
                    "invalid launch window",
                )
            phases.append((kind, i))
        last = at
    expected = [(k, i) for i in range(24) for k in ("launch", "exit")] + [("finish", 0)]
    if (
        not prefix_only
        and not admitted
        and not exit_record["complete"]
        and len(exit_record["chain"]) == 1
    ):
        require(not phases and not exit_record["intents"], "launch without admission")
        return {"bounds": [], "cold_checks": len(cold), "board_samples": len(samples)}
    require(
        admitted and phases == expected[: len(phases)], "out-of-order resource ledger"
    )
    if exit_record["complete"] and not prefix_only:
        require(len(phases) == len(expected), "incomplete resource ledger")
    completed = min(len(phases) // 2, len(exit_record["chain"]) - 1)
    launched = sum(k == "launch" for k, _ in phases)
    if prefix_only:
        require(
            1 <= completed == launched <= len(exit_record["intents"]) <= 24
            and len(phases) == 2 * completed
            and phases[-1] == ("exit", completed - 1),
            "incomplete salvage interval",
        )
    else:
        require(
            0 <= completed <= 24
            and len(phases) // 2 <= len(exit_record["chain"]) - 1 <= launched
            and len(exit_record["intents"]) <= launched
            and (not exit_record["complete"] or completed == 24),
            "unbound monitor prefix",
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
    require(type(anchor) is int and anchor >= 0, "wrong monitor origin")
    release = [anchor + r["at"] for r in checks[len(cold) : len(cold) + 2 * completed]]
    cpu = checks[-1]["cpu"] if checks[-1]["phase"] == "finish" else None
    return {
        "prefix_only": prefix_only,
        "bounds": list(zip(release[::2], release[1::2], strict=True)),
        "cold_checks": len(cold),
        "board_samples": len(samples),
        "active_cpu_pct": 100 * (cpu[2] - cpu[1]) / cpu[2] if cpu else None,
        "min_free_mib": min(r[3] for r in raw),
        "max_temperature": max(r[4] for r in raw),
        "max_age": max(c["at"] - stamps[c["cursor"] - 1] for c in checks),
    }


def drained(receipt):
    """Natural zero is a measured endpoint. Closing a handle is never its substitute."""
    history = receipt["drain"]
    require(
        type(history) is list
        and history
        and stable(history[-1]) == stable(receipt["final"])
        and receipt["member"] is True
        and receipt["closed"] is True
        and receipt["forced_exit"] is False
        and type(receipt["status"]) is int
        and receipt["status"] == 0
        and type(receipt["limits"]) is int
        and receipt["limits"] == 0x2000
        and receipt["final"]["active"] == 0
        and all(s["active"] > 0 for s in history[:-1]),
        "missing natural Job exit",
    )
    first, last = receipt["samples"]
    require(
        ordered(last["after"], receipt["exited"], history[0]["before"])
        and history[-1]["after"] <= receipt["checked"]
        and 2 <= first["total"]
        and first["active"] > 0
        and last["active"] > 0,
        "unbound drain",
    )
    prev = None
    for sample in (receipt["initial"], first, last, *history):
        require(
            set(sample)
            == {
                "before",
                "after",
                "total",
                "active",
                "terminated",
                "user",
                "kernel",
                "faults",
            }
            and all(type(v) is int and v >= 0 for v in sample.values())
            and sample["before"] <= sample["after"]
            and sample["active"] <= sample["total"]
            and sample["terminated"] == 0,
            "invalid Job sample",
        )
        if prev is not None:
            require(
                prev["after"] <= sample["before"]
                and prev["total"] - prev["active"] <= sample["total"] - sample["active"]
                and all(prev[k] <= sample[k] for k in ("total", "user", "kernel")),
                "Job accounting regressed",
            )
        prev = sample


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
        booking_window(booking, booking_pin, STAGE, sources)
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
            and type(self.exit["supervisor"]) is int
            and self.exit["supervisor"] > 0
            and self.chain[0] == fingerprint(manifest)
            and type(self.exit["complete"]) is bool
            and stable(manifest["planned"])
            == stable([asdict(r) for r in population(spec)])
            and utc(booking["open"])
            <= utc(manifest["start"])
            <= utc(self.exit["end"])
            < utc(booking["stop"]),
            "unbound booking, source lock, time or population",
        )
        self.previous = utc(manifest["start"])
        self.parent = self.exit["supervisor"]
        self.host = None
        self.monitor = None
        self.count = 0
        self.present = 0
        self.complete = False
        self.absence_proven = False

    def integrity(self):
        complete = self.exit["complete"]
        require(
            type(complete) is bool
            and complete == ("failure" not in self.exit)
            and "seal_failure" not in self.exit
            and len(self.chain) == len(set(self.chain)) <= 25
            and (not complete or len(self.chain) == 25),
            "inconsistent collection exit",
        )
        names = ("manifest.json", "board.jsonl", "checks.jsonl")
        # The separately pinned exit binds the identities in order. Check the
        # contents of each completed directory only when auditing that session;
        # damage to a later child cannot erase a still-verifiable earlier one.
        self.present = launch_prefix(self.exit, self.names)
        attempted = self.names[: self.present]
        present = [name for name in attempted if (self.folder / name).is_dir()]
        directory(self.folder, [*names, "exit.json", *present])
        files(self.folder, self.exit["files"], names)
        self.monitor = monitor_evidence(self.folder, self.exit)
        self.count = len(self.monitor["bounds"])
        self.complete = (
            complete
            and not self.monitor.get("prefix_only", False)
            and self.count
            == len(self.exit["attempts"])
            == len(present)
            == self.present
            == 24
        )
        self.absence_proven = not complete and not self.monitor.get(
            "prefix_only", False
        )
        self.partial = {}
        for name in attempted[self.count :]:
            try:
                self.partial[name] = attempt_files(self.folder, [name]) == {
                    name: self.exit["attempts"].get(name)
                }
            except (OSError, ValueError):
                self.partial[name] = False

    def session(self, index):
        require(0 <= index < self.count, "no sealed launch/exit pair")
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
        require(
            attempt_files(self.folder, [name])
            == {name: self.exit["attempts"].get(name)},
            "changed attempted session or partial receipt",
        )
        receipt = read(folder / "receipt.json")
        files(folder, receipt["files"], expected)
        drained(receipt)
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
            and type(ticket["index"]) is type(receipt["index"]) is int
            and ticket["index"] == receipt["index"] == index
            and ticket["name"] == receipt["name"] == anchor["name"] == name
            and type(receipt["pid"]) is int
            and receipt["pid"] > 0
            and anchor_matches(anchor, ticket, receipt, self.parent)
            and all(
                start[k] == anchor[k]
                for k in ("parent", "pid", "created_ticks", "runtime")
            )
            and seal["ticket"]
            == receipt["ticket"]
            == anchor["ticket"]
            == start["ticket"]
            == fingerprint(ticket)
            and seal["complete"] is True
            and "failure" not in seal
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
            and receipt["checked"] - receipt["created"] <= SECONDS * 1000 * MS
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
        self.previous, self.host = b, host
        return folder, data, evidence, receipt
