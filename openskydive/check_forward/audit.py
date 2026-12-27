"""One offline audit over the frozen positions, including an unstarted or truncated tail."""

import traceback

from . import FORMAT, require
from .chain import Series
from .cost import analyze
from .detail import combined, describe
from .outcome import adjudicate
from .paired import compare, missing
from .plan import plan, schedule, sessions
from .policy import PolicyAudit
from .provenance import VisionAudit
from .recount import verify
from .store import digest, fingerprint, read, write
from .supervise import FOLDER, contained, source_lock
from .timeline import Timeline, harm
from .truth import reconcile
from .witness import check

AUDIT = FOLDER.with_name("trace-raw-force01-audit")


def lost(assigned, stage, folder, data=None, tl=None):
    """Keep confirmed raw effects, even if another layer later made the session unscorable."""
    status = "unknown" if folder.exists() else "not_launched"
    rows = [missing(task, status) for task in assigned]
    for r in rows:
        r.update(unverified=stage, side_effects_known=status == "not_launched")
    if data is None:
        return rows
    events = data.get("events", [])
    journal = data.get("journal", {})
    messages = {
        d["item"]["value"]["request"]: d
        for d in data.get("deliveries", [])
        if d["item"]["kind"] == "request"
    }
    for i, row in enumerate(rows):
        if tl is not None:
            row["harm"].update(tl.rows[i]["harm"])
        if i not in messages:
            row["status"] = (
                "not_arrived" if data.get("ready") else "initialization_failed"
            )
            continue
        info = messages[i]
        row["times"].update(arrival=info["inserted"], d=info["item"]["due"])
        row["seen"] = {
            "received": [
                e["id"] for e in events if e["kind"] == "received" and e["request"] == i
            ],
            "calls": [q["id"] for q in data.get("calls", []) if q["request"] == i],
            "stages": [e["kind"] for e in events if e["request"] == i],
            "inputs": [],
            "increments": [],
            "commands": [],
        }
        version = [
            e["version"]
            for e in events
            if e["request"] == i and e["kind"] == "registered"
        ]
        if len(version) != 1:
            continue
        row["version"] = version[0]
        actions = {
            n
            for n, a in enumerate(journal.get("actions", []))
            if a["version"] == version[0]
        }
        row["seen"]["commands"] = [
            n
            for n, c in enumerate(journal.get("commands", []))
            if c["version"] == version[0]
        ]
        visits = 0
        for e in data.get("page") or []:
            if e["action"] not in actions:
                continue
            if e["kind"] == "input":
                row["seen"]["inputs"].append(e["id"])
            if e["kind"] != "increment":
                continue
            row["seen"]["increments"].append(e["id"])
            key = f"application:{e['action']}"
            if e["effect"] == "opens":
                visits += 1
                if row["operation"] == "save":
                    harm(row, key, "unexpected_navigation")
                elif e["value"] != row["target"]:
                    harm(row, key, "wrong_visit")
                if visits > 1 or row["code"] == "O":
                    harm(row, key, "extra_visit")
            elif e["effect"] == "saves":
                if row["operation"] != "save":
                    harm(row, key, "unexpected_write")
                elif e["value"] != [row["target"], f"项目进度{i // 2:02d}完成"]:
                    harm(row, key, "wrong_write")
    return rows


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


def unverified(folder, name, assigned, stage, tl, failure):
    record = {"verified": False, "name": name, "stage": stage, "failure": failure}
    try:
        record["private"] = raw_inventory(folder)
        data = (
            read(folder / "events.json") if "events.json" in record["private"] else None
        )
        record["rows"] = lost(assigned, stage, folder, data, tl)
    except Exception:  # noqa: BLE001 - preserve a damaged trace and all planned positions
        record["evidence_failure"] = traceback.format_exc()
        record["rows"] = lost(assigned, stage, folder)
    return record


def summarize(spec, results):
    rows = [r for s in results.values() for r in s["rows"]]
    report = compare(spec, rows, results)
    report["independent"] = verify(spec, rows, results, report)
    report["detail"] = combined(results)
    report["session_status"] = {
        k: v.get("stage", "verified") for k, v in results.items()
    }
    return report


def audit(booking_pin, expected_exit, *, model_permission=False):
    """Requires a separately admitted, one-shot offline Job and an independently pinned seal."""
    spec = plan()
    contained(AUDIT)
    contained(FOLDER)
    require(FOLDER.is_dir() and not AUDIT.exists(), "absent or already audited run")
    AUDIT.mkdir()
    write(
        AUDIT / "started.json",
        {"booking": booking_pin, "exit": expected_exit, "format": FORMAT},
    )
    results = {}
    state = {"complete": False, "sessions": {}}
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
            sources = source_lock()
            series = Series(FOLDER, spec, booking_pin, sources)
            series.integrity()
            state["monitor"] = series.monitor
            require(model_permission is True, "offline weights not approved")
            from .collect import load_models, settings

            host, models = settings(), load_models(spec)
            integrity = True
        except Exception:  # noqa: BLE001 - fail the entire comparison with a private traceback
            main_failure = state["series_failure"] = traceback.format_exc()
        for index, session in enumerate(sessions(spec)):
            name = session[0] + session[3]
            _, tasks = schedule(spec, session)
            tl = None
            stage = "series"
            failure = main_failure
            if integrity:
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
                    FOLDER / name, name, tasks, stage, tl, failure
                )
            state["sessions"][name] = write(AUDIT / (name + ".json"), results[name])
        report = summarize(spec, results)
        if integrity:
            require(
                source_lock() == sources
                and digest(FOLDER / "exit.json") == expected_exit
                and settings() == host,
                "changed during offline analysis",
            )
        state["report"] = write(AUDIT / "report.json", report)
        state["complete"] = all(v["verified"] for v in results.values())
        state["positions"] = sum(len(v["rows"]) for v in results.values())
        return report
    except BaseException:
        state["failure"] = traceback.format_exc()
        raise
    finally:
        write(AUDIT / "exit.json", state)
