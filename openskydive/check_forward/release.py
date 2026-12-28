"""Rebuild aggregate tables only from whitelisted records. No model or browser imports."""

import gzip
import json
import os
import re

from . import ADDENDUM, DESIGN, FORMAT, require
from .audit import AUDIT, summarize
from .chain import directory, files, launch_prefix, monitor_evidence
from .disclosure import sha
from .plan import PINS, plan, sessions
from .projection import projected
from .rebuild import recover
from .store import digest, fingerprint, read, stable, write
from .supervise import FOLDER, attempt_files, contained, source_lock

PUBLIC = FOLDER.with_name("force01")
SCHEMA = "openskydive.check_forward.public.v1"
FILE = "evidence.json.gz"
MAX_BYTES = 256 * 1024**2
FORBIDDEN = {
    "pid",
    "ppid",
    "tid",
    "uuid",
    "process_id",
    "thread",
    "thread_id",
    "mask",
    "affinity",
    "parent",
    "private",
    "runtime",
    "booking",
    "ticket",
    "local",
    "token",
    "env",
    "folder",
    "path",
    "weights",
    "prefix_path",
    "console",
    "command_line",
    "arguments",
    "trace",
    "traceback",
    "hostname",
    "origin_ns",
    "t0_ns",
    "monitor_origin",
    "executable",
    "username",
    "directory",
}


def privacy(value):
    """Additional egress veto; positive selection happens in disclosure and projection."""
    if type(value) is dict:
        for key, item in value.items():
            require(type(key) is str and key.lower() not in FORBIDDEN, "private field")
            privacy(key)
            privacy(item)
    elif type(value) in (tuple, list):
        for item in value:
            privacy(item)
    elif type(value) is str:
        require(
            len(value) <= 90
            and not re.search(
                r"[/\\<>&\x00-\x1f]|[a-z]:[\\/]|(?:github_pat_|gh[pousr]_|bearer |data:|https?:|file:|--user-|-----BEGIN)"
                r"|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}",
                value if value != ">" else "",
                re.IGNORECASE,
            ),
            "unsafe disclosure text",
        )
    else:
        require(
            value is None or type(value) in (int, bool, float) and abs(value) < 2**53,
            "unsafe scalar",
        )


def recount(spec, selected):
    """Rebuild assignments, exposures, harms and scores before calculating paired totals."""
    expected = [p + a for p, _, _, a, _ in sessions(spec)]
    require(list(selected) == expected, "not the sealed order")
    require(
        len({s["supervision"] for s in selected.values() if s["verified"]}) <= 1,
        "conflicting supervision for one series",
    )
    tail = False
    for name in expected:
        s = selected[name]
        absent = all(r["status"] == "not_launched" for r in s["rows"])
        require(not tail or absent, "unlaunched sessions are not a suffix")
        tail = tail or absent
    if tail:
        require(
            not any(s["supervision"] for s in selected.values()),
            "an interrupted series claimed complete supervision",
        )
    return summarize(
        spec,
        {
            name: recover(spec, session, selected[name])
            for name, session in zip(expected, sessions(spec), strict=True)
        },
    )


def audit_inputs(spec, expected_audit):
    contained(AUDIT)
    contained(FOLDER)
    require(digest(AUDIT / "exit.json") == sha(expected_audit), "unbound audit exit")
    exit_record = read(AUDIT / "exit.json")
    start = read(AUDIT / "started.json")
    names = [p + a for p, _, _, a, _ in sessions(spec)]
    require(
        stable_hash(exit_record) == expected_audit
        and set(start)
        == {"booking", "exit", "format", "spec", "documents", "revision", "sources"}
        and start["format"] == FORMAT
        and stable_hash(start) == exit_record["started"]
        and start["documents"] == PINS
        and start["spec"] == fingerprint(spec)
        and sha(start["sources"])
        and sha(start["booking"])
        and re.fullmatch("[0-9a-f]{40}", start["revision"])
        and type(exit_record["positions"]) is int
        and exit_record["positions"] == 480
        and type(exit_record["complete"]) is bool
        and set(exit_record["sessions"]) == set(names)
        and digest(AUDIT / "report.json") == exit_record["report"]
        and "failure" not in exit_record,
        "no completed audit report",
    )
    directory(
        AUDIT,
        ["started.json", "exit.json", "report.json", *(n + ".json" for n in names)],
    )
    files(
        AUDIT,
        {name + ".json": pin for name, pin in exit_record["sessions"].items()},
        [name + ".json" for name in names],
    )
    if start["exit"] is not None:
        require(
            digest(FOLDER / "exit.json") == sha(start["exit"]), "changed result seal"
        )
    return exit_record, start


def session_files(root, summary, identity):
    contained(root)
    receipt = read(root / "receipt.json")
    require(
        fingerprint(receipt) == summary["receipt"] == sha(identity)
        and receipt["name"] == summary["name"] == root.name,
        "changed session root",
    )
    pair = ("events.json", "evidence.json")
    files(root, {k: receipt["files"][k] for k in pair}, pair)
    result = tuple(read(root / name) for name in pair)
    require(
        all(
            stable_hash(obj) == receipt["files"][name]
            for name, obj in zip(pair, result, strict=True)
        ),
        "changed record while projecting",
    )
    return result


def assemble(expected_audit, revision):
    spec = plan()
    sealed, start = audit_inputs(spec, expected_audit)
    sources = source_lock()
    require(
        revision == start["revision"] == sources["revision"]
        and fingerprint(sources) == start["sources"],
        "different audit revision",
    )
    selected = {}
    names = [p + a for p, _, _, a, _ in sessions(spec)]
    chain = attempted = None
    for i, s in enumerate(sessions(spec)):
        name = s[0] + s[3]
        item = read(AUDIT / (name + ".json"))
        require(
            stable_hash(item) == sealed["sessions"][name],
            "changed session during projection",
        )
        raw = (None, None)
        absent = any(r["status"] == "not_launched" for r in item["rows"])
        if (item["verified"] or absent) and chain is None:
            require(start["exit"] is not None, "unbound collection claims")
            collection = read(FOLDER / "exit.json")
            manifest = read(FOLDER / "manifest.json")
            chain = collection["chain"]
            attempted = launch_prefix(collection, names)
            require(
                stable_hash(collection) == start["exit"]
                and fingerprint(manifest) == chain[0]
                and fingerprint(manifest["booking"]) == start["booking"]
                and stable(manifest["sources"]) == stable(sources)
                and manifest["names"] == names
                and "seal_failure" not in collection,
                "different collection root or launch prefix",
            )
            files(
                FOLDER,
                collection["files"],
                ("manifest.json", "board.jsonl", "checks.jsonl"),
            )
            monitor = monitor_evidence(FOLDER, collection)
            require(
                stable(monitor) == stable(sealed["monitor"]),
                "changed admission evidence",
            )
        if absent:
            contained(FOLDER / name)
            require(
                i >= attempted
                and collection["complete"] is False
                and not monitor.get("prefix_only", False)
                and not (FOLDER / name).exists(),
                "unproven absence of a launch",
            )
        if item["verified"]:
            require(
                i + 1 < len(chain)
                and i < len(monitor["bounds"])
                and (
                    not item["supervision"]
                    or (
                        collection["complete"] and not monitor.get("prefix_only", False)
                    )
                )
                and attempt_files(FOLDER, [name])
                == {name: collection["attempts"].get(name)},
                "missing or changed verified receipt",
            )
            raw = session_files(FOLDER / name, item, chain[i + 1])
        selected[name] = projected(spec, s, item, *raw)
    report = recount(spec, selected)
    require(
        stable_hash(report) == sealed["report"]
        and sealed["complete"] is report["gates"]["supervision"],
        "public arithmetic disagrees with the private report",
    )
    bundle = {
        "format": SCHEMA,
        "study": "force01",
        "protocol": DESIGN,
        "addendum": ADDENDUM,
        "revision": revision,
        "documents": PINS,
        "origin": "T0",
        "unit": "ns",
        "source": "owned_headless_relay_cpu",
        "model_bundle": sha(spec["models"]),
        "sessions": list(selected.values()),
        "report": report,
    }
    privacy(bundle)
    require(
        audit_inputs(spec, expected_audit) == (sealed, start)
        and source_lock() == sources,
        "changed audit during projection",
    )
    return bundle


def stable_hash(record):
    from .store import sha as content_hash

    return content_hash(stable(record) + b"\n")


def compressed(bundle):
    privacy(bundle)
    raw = stable(bundle) + b"\n"
    require(len(raw) <= MAX_BYTES, "oversized public archive")
    return gzip.compress(raw, compresslevel=9, mtime=0)


def inspect(folder, expected):
    """A caller must supply the receipt digest, never trust the archive's own claim."""
    directory(folder, ("receipt.json", FILE))
    require(digest(folder / "receipt.json") == sha(expected), "unbound public receipt")
    seal = read(folder / "receipt.json")
    require(
        set(seal) == {"format", "revision", "gzip", "content", "length"}
        and stable_hash(seal) == expected
        and seal["format"] == SCHEMA
        and re.fullmatch("[0-9a-f]{40}", seal["revision"])
        and type(seal["length"]) is int
        and 0 < seal["length"] <= MAX_BYTES
        and digest(folder / FILE) == sha(seal["gzip"]),
        "changed public archive",
    )
    with gzip.open(folder / FILE, "rb") as stream:
        payload = stream.read(seal["length"] + 1)
    require(len(payload) == seal["length"], "wrong expansion size")
    bundle = json.loads(payload)
    privacy(bundle)
    require(
        set(bundle)
        == {
            "format",
            "study",
            "protocol",
            "addendum",
            "revision",
            "documents",
            "origin",
            "unit",
            "source",
            "model_bundle",
            "sessions",
            "report",
        }
        and stable(bundle) + b"\n" == payload
        and stable_hash(bundle) == sha(seal["content"])
        and bundle["format"] == SCHEMA
        and bundle["protocol"] == DESIGN
        and bundle["addendum"] == ADDENDUM
        and bundle["documents"] == PINS
        and bundle["study"] == "force01"
        and bundle["origin"] == "T0"
        and bundle["unit"] == "ns"
        and bundle["source"] == "owned_headless_relay_cpu"
        and bundle["model_bundle"] == plan()["models"]
        and seal["revision"] == bundle["revision"]
        and type(bundle["sessions"]) is list
        and len(bundle["sessions"]) == 24,
        "unrecognized release or invalid canonical bytes",
    )
    selected = {s["name"]: s for s in bundle["sessions"]}
    require(
        stable(recount(plan(), selected)) == stable(bundle["report"]),
        "archive recount disagreement",
    )
    require(
        digest(folder / FILE) == seal["gzip"]
        and digest(folder / "receipt.json") == expected,
        "public inputs changed during verification",
    )
    return bundle


def release(expected_audit, revision):
    """Write once, after separate permission for publication preparation."""
    contained(PUBLIC)
    require(not PUBLIC.exists(), "publication name consumed")
    bundle = assemble(expected_audit, revision)
    payload = compressed(bundle)
    PUBLIC.mkdir()
    with (PUBLIC / FILE).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    pin = write(
        PUBLIC / "receipt.json",
        {
            "format": SCHEMA,
            "revision": revision,
            "content": stable_hash(bundle),
            "length": len(stable(bundle)) + 1,
            "gzip": digest(PUBLIC / FILE),
        },
    )
    require(stable(inspect(PUBLIC, pin)) == stable(bundle), "release roundtrip")
    return pin
