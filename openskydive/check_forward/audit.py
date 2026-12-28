"""One offline audit over the frozen positions, including an unstarted or truncated tail."""

import traceback

from . import ADDENDUM, DESIGN, FORMAT, require
from .chain import Series
from .cost import analyze
from .detail import combined, describe
from .outcome import adjudicate
from .paired import compare
from .plan import PINS, plan, schedule, sessions
from .policy import PolicyAudit
from .provenance import VisionAudit
from .recount import revisions, verify
from .salvage import host_origin, lost
from .store import digest, fingerprint, read, stable, write
from .supervise import FOLDER, contained, source_lock
from .timeline import Timeline
from .truth import reconcile
from .witness import check

AUDIT = FOLDER.with_name("trace-raw-force01-audit")


def raw_inventory(folder):
    """Without trusting a seal, retain references to private failure material only."""
    if not folder.exists():
        return {}
    contained(folder)
    return {
        p.name: digest(p)
        for p in folder.iterdir()
        if p.is_file() and not p.is_symlink()
    }


def assess(series, index, spec, models, host):
    """Never call this from the live writer. Reader and policy verification use CPU weights."""
    from ..online.affinity import INVENTORY, declaration
    from .numerics import Local

    folder, data, evidence, receipt = series.session(index)
    require(
        data["settings"] == host
        and data["models"] == models.meta
        and data["schedule"] == {"affinity": declaration("H"), "placement": INVENTORY},
        "host, model or thread-class lock changed",
    )
    tl = Timeline(data, spec)
    yield "frame", tl
    vision = VisionAudit(tl, evidence)
    yield "page", tl
    reconcile(tl, spec, evidence)
    yield "policy", tl
    policy = PolicyAudit(tl, vision, evidence, spec)
    yield "numerical", tl
    numeric = Local(folder, tl, vision, policy, evidence, models).verify()
    yield "outcome", tl
    rows = adjudicate(tl, vision)
    measurements = analyze(tl, evidence, vision, numeric, receipt)
    detail = describe(tl, vision, measurements)
    yield "recount", tl
    witness = check(data, evidence, receipt, rows, measurements, numeric)
    yield (
        "verified",
        {
            "verified": True,
            "supervision": series.complete,
            "name": data["name"],
            "rows": rows,
            "initialization": policy.initialization,
            "detail": detail,
            "observations": measurements,
            "numeric": numeric,
            "steps": policy.steps,
            "checks": policy.checks,
            "gates": policy.gates,
            "cost": measurements["cost"],
            "recount": witness,
            "receipt": fingerprint(receipt),
            "journal_origin": tl.origin,
            "t0": tl.t0,
        },
    )


def unverified(folder, name, assigned, stage, tl, failure, *, absent_proven):
    record = {
        "verified": False,
        "supervision": False,
        "name": name,
        "stage": stage,
        "failure": failure,
    }
    try:
        record["private"] = raw_inventory(folder)
    except (OSError, ValueError):
        # A separate file may be unreadable while already observed events survive.
        record["inventory_failure"] = traceback.format_exc()
    try:
        data = tl.data if tl is not None else None
        if data is None and folder.is_dir():
            contained(folder)
            if (folder / "events.json").exists():
                data = read(folder / "events.json")
        if data is not None:
            first = assigned[0]
            require(
                type(data) is dict
                and data.get("name") == name == first.pair + first.arm
                and stable(data.get("session"))
                == stable(
                    [first.pair, first.wave, first.layout, first.arm, first.position]
                )
                and data.get("format") == FORMAT
                and data.get("protocol") == DESIGN
                and data.get("addendum") == ADDENDUM,
                "refusing to attribute an unbound partial record",
            )
        unclaimed, sender = [], {}
        record["rows"] = lost(
            assigned,
            stage,
            folder,
            data,
            tl,
            absent_proven=absent_proven,
            unclaimed=unclaimed,
            sender=sender,
        )
        record["unclaimed"] = unclaimed
        record["sender"] = sender
        if data and (t0 := host_origin(data)) is not None:
            record["t0"] = t0
    except Exception:  # noqa: BLE001 - preserve a damaged trace and all planned positions
        record["evidence_failure"] = traceback.format_exc()
        record["rows"] = lost(assigned, stage, folder, absent_proven=absent_proven)
    return record


def summarize(spec, results):
    rows = [r for s in results.values() for r in s["rows"]]
    report = compare(spec, rows, results)
    report["independent"] = verify(spec, rows, results, report)
    report["detail"] = combined(results)
    revisions(rows, report["detail"], results)
    report["session_status"] = {
        k: v.get("stage", "verified") for k, v in results.items()
    }
    return report


def audit(booking_pin, expected_exit, *, model_permission=False):
    """Requires a separately admitted, one-shot offline Job and an independently pinned seal."""
    spec = plan()
    sources = source_lock()
    contained(AUDIT)
    contained(FOLDER)
    require(FOLDER.is_dir() and not AUDIT.exists(), "absent or already audited run")
    AUDIT.mkdir()
    start = write(
        AUDIT / "started.json",
        {
            "booking": booking_pin,
            "exit": expected_exit,
            "format": FORMAT,
            "spec": fingerprint(spec),
            "documents": PINS,
            "revision": sources["revision"],
            "sources": fingerprint(sources),
        },
    )
    results = {}
    state = {"complete": False, "sessions": {}, "started": start}
    series = None
    host = models = None
    main_failure = None
    integrity = False
    try:
        try:
            require(
                expected_exit is not None
                and digest(FOLDER / "exit.json") == expected_exit,
                "missing or changed collection exit",
            )
            series = Series(FOLDER, spec, booking_pin, sources)
            series.integrity()
            state["monitor"] = series.monitor
            state["partial_receipts"] = series.partial
            if series.count:
                require(model_permission is True, "offline weights not approved")
                from .collect import load_models, settings

                host, models = settings(), load_models(spec)
            integrity = True
            if not series.complete:
                state["series_failure"] = series.exit.get(
                    "failure", "incomplete monitoring or session inventory"
                )
        except Exception:  # noqa: BLE001 - fail the entire comparison with a private traceback
            main_failure = state["series_failure"] = traceback.format_exc()
        for index, session in enumerate(sessions(spec)):
            name = session[0] + session[3]
            _, tasks = schedule(spec, session)
            tl = None
            stage = "series"
            failure = main_failure
            if integrity and index >= series.count:
                failure = state["series_failure"]
            elif integrity:
                stage = "session"
                try:
                    for stage, value in assess(series, index, spec, models, host):
                        if stage == "verified":
                            results[name] = value
                        else:
                            tl = value
                    require(name in results, "missing final verification")
                except Exception:  # noqa: BLE001 - retain one unscorable session; no resampling
                    failure = traceback.format_exc()
            if failure is not None:
                results[name] = unverified(
                    FOLDER / name,
                    name,
                    tasks,
                    stage,
                    tl,
                    failure,
                    absent_proven=series is not None
                    and series.absence_proven
                    and index >= series.present,
                )
            state["sessions"][name] = write(AUDIT / (name + ".json"), results[name])
        report = summarize(spec, results)
        if integrity:
            require(
                source_lock() == sources
                and digest(FOLDER / "exit.json") == expected_exit
                and (host is None or settings() == host),
                "changed during offline analysis",
            )
        state["report"] = write(AUDIT / "report.json", report)
        state["complete"] = all(
            v["verified"] and v["supervision"] for v in results.values()
        )
        state["positions"] = sum(len(v["rows"]) for v in results.values())
        return report
    except BaseException:
        state["failure"] = traceback.format_exc()
        raise
    finally:
        write(AUDIT / "exit.json", state)
