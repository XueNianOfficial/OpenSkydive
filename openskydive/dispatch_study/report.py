"""Describe one already authenticated projection in memory. No pooling across studies."""

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from json import dumps, loads

from ..check_forward.plan import PINS, schedule, sessions
from .actions import commands, dispatches, revision
from .clocks import (
    ORIGINS,
    PATH,
    STAGES,
    crossing,
    distribution,
    number,
    offset,
    paths,
    progress,
    require,
    stages,
)
from .sources import Sources
from .writer import at_cutoff, authority, grants, writer

FIXTURE = "artificial_fixture"
CONTENT = "b81ca5f9b5f6e6898eb682cd2ade7a156d6c763e09612a16f4e84544b35c24da"
SCORES = ("Y", "T_a", "T_d", "first30_a", "first30_d")


def header(bundle):
    """A fixture and the locked historical study cannot be relabelled as wait01."""
    require(
        bundle["origin"] == "T0" and bundle["unit"] == "ns",
        "expected signed relative nanoseconds",
    )
    if bundle["study"] == FIXTURE:
        require(
            bundle["format"] == "openskydive.dispatch_study.fixture.v1"
            and bundle["source"] == FIXTURE
            and bundle["artificial_fixture"] is True
            and all(s.get("artificial_fixture") is True for s in bundle["sessions"]),
            "unmarked artificial session",
        )
        return FIXTURE
    require(
        bundle["study"] == "force01"
        and bundle["format"] == "openskydive.check_forward.public.v1"
        and bundle["source"] == "owned_headless_relay_cpu"
        and bundle["revision"] == "ae2f83344f8e2e12d85d82f9698838f5a73766eb"
        and not bundle.get("artificial_fixture")
        and not any(s.get("artificial_fixture") for s in bundle["sessions"]),
        "unsupported evidence scope",
    )
    body = dumps(
        bundle,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf8")
    require(sha256(body + b"\n").hexdigest() == CONTENT, "different source bytes")
    return "force01"


def inspect_request(s, row, events, sources):
    t = row["times"]
    guards = [e for e in events if e["kind"] == "guard"]
    wait = writer(row, events, s["rows"][: row["request"]])
    uses = grants(t, events)
    calls = [sources.inspect(row, s["calls"][k], guards) for k in row["calls"]]
    initial = calls[0] if calls else None
    require(
        not calls
        or (
            initial["purpose"] == "initial"
            and sum(c["purpose"] == "initial" for c in calls) == 1
        ),
        "initial call order",
    )
    if not calls:
        require(
            not {"read_entry", "first_capture", "first_signal", "read"} & t.keys(),
            "read endpoint without call",
        )
    steps = commands(s, row, initial, guards)
    actions, tail = dispatches(s, row, calls, guards, steps)
    sub = {
        "sender": {"wake": t["wake"], "insertion": t["arrival"]},
        "registration": {
            "callback": t["register_start"],
            "submit": t["submit"],
            "registered": t["registered"],
            "finish": t["register_end"],
        },
    }
    if initial and initial["valid"]:
        sub["vision"] = initial["ends"]
        if steps and steps[0]["retained_end"] is not None:
            sub["proposal"] = {
                "classify": initial["classified"],
                "before_delta": steps[0]["start"],
                "delta": steps[0]["end"],
                "finish": t["proposal"],
            }
    if tail:
        sub["dispatch"] = tail
    path = paths(t, sub)
    for cut in path["cuts"].values():
        cut["writer_overlap"] = at_cutoff(wait, cut["cutoff"])
        cut["before_overlap"] = at_cutoff(wait["before"], cut["cutoff"])
        if cut["phase"] == "writer":
            require(cut["writer_overlap"] is not None, "unexplained writer delay")
            cut["detail"] = cut["writer_overlap"][1]
        if cut["phase"] == "vision":
            cut["component"] = locate_capture(initial, cut)
    return {
        "times": dict(t),
        "wait": wait,
        "grants": uses,
        "calls": calls,
        "commands": steps,
        "actions": actions,
        "reason": [
            {
                "kind": e["kind"],
                "at": e["at"],
                "reason": e.get("point", e.get("reason")),
            }
            for e in events
            if e["kind"]
            in ("unstarted", "setup_failed", "withdrawn", "unresolved", "timeout")
        ],
        "stages": {origin: stages(row, origin) for origin in ORIGINS},
        **path,
    }


def locate_capture(initial, cut):
    """Only locate a host subinterval if its original clock encloses the threshold."""
    cutoff, kind = cut["cutoff"], cut["detail"]
    ends = initial["ends"]
    if kind == "await_candidate":
        start, pieces = initial["after"], initial["await_parts"]
    elif kind == "capture":
        left, right = initial["host_minus_journal"]
        start, pieces = ends["to_source"] + left, initial["host_spans"]
        if not start < cutoff <= ends["capture"] + right:
            return "outside_host_interval"
    else:
        return None
    at, stops = start, {}
    for key, duration in pieces.items():
        at += duration
        stops[key] = at
    require(start < cutoff <= at, "incomplete capture partition")
    return crossing(start, stops, cutoff)


def inspect_session(study, session, assigned, messages):
    verified = session["verified"]
    rows = session["rows"]
    require(
        type(verified) is bool and len(rows) == len(assigned) == len(messages) == 20,
        "session coverage",
    )
    if verified:
        events = authority(session)
        sources = Sources(session)
        for key in ("calls", "actions"):
            items = session[key]
            bound = [number(k) for row in rows for k in row[key]]
            require(
                all(number(item["id"]) == k for k, item in enumerate(items))
                and bound
                == [k for k, item in enumerate(items) if item["request"] is not None],
                "lost or reassigned " + key,
            )
    result = []
    for i, (row, task, message) in enumerate(
        zip(rows, assigned, messages, strict=True)
    ):
        fields = asdict(task)
        require(
            all(type(row[k]) is type(v) and row[k] == v for k, v in fields.items())
            and row.get("study", study) == study
            and row["expected_commands"] == list(message.commands)
            and all(type(code) is int for code in row["expected_commands"])
            and all(number(row[k]) in (0, 1) for k in SCORES),
            "different assignment or score",
        )
        result_row = {
            "study": study,
            **fields,
            "verified": verified,
            "status": row["status"],
            "scores": {k: row[k] for k in SCORES},
            "progress": {
                origin: progress(row, origin, verified=verified) for origin in ORIGINS
            },
        }
        if verified:
            require(
                row["status"] not in ("not_launched", "missing_session"),
                "unobserved position in verified session",
            )
            result_row.update(inspect_request(session, row, events[i], sources))
            if i % 2:
                result_row["revision"] = revision(rows[i - 1], row, result[-1])
        else:
            require(not any(row[k] for k in SCORES), "credit without verification")
            result_row["cuts"] = {
                origin: {
                    "phase": "unverified",
                    "detail": None,
                    "cutoff": None,
                    "elapsed": None,
                }
                for origin in ORIGINS
            }
        result.append(result_row)
    return result


def subset(rows):
    result = {
        "assigned": len(rows),
        "verified": sum(r["verified"] for r in rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "scores": {k: sum(r["scores"][k] for r in rows) for k in SCORES},
    }
    for origin in ORIGINS:
        cuts = [r["cuts"][origin] for r in rows]
        first = Counter(c["phase"] for c in cuts)
        nested = defaultdict(Counter)
        components = defaultdict(Counter)
        for cut in cuts:
            if cut["detail"] is not None:
                nested[cut["phase"]][cut["detail"]] += 1
            if cut.get("component") is not None:
                components[cut["detail"]][cut["component"]] += 1
        require(
            sum(first.values()) == len(rows)
            and all(sum(v.values()) == first[k] for k, v in nested.items())
            and all(
                sum(v.values()) == nested["vision"][k] for k, v in components.items()
            ),
            "crossing totals",
        )
        result[origin] = {
            "crossing": dict(first),
            "within": {k: dict(v) for k, v in nested.items()},
            "capture": {k: dict(v) for k, v in components.items()},
            "dispatch": distribution([c["elapsed"] for c in cuts]),
            "phase_at_limit": dict(
                Counter(r["progress"][origin]["phase"] or "unknown" for r in rows)
            ),
        }
    return result


def summarize(rows):
    """Report conditional distributions with denominators, including all-missing arms."""
    result = subset(rows)
    for origin in ORIGINS:
        stages_by_name = {}
        for name in STAGES:
            points = [
                r["stages"][origin].get(name, {}) if r["verified"] else {} for r in rows
            ]
            stages_by_name[name] = {
                **distribution([p.get("elapsed") for p in points]),
                "allowed": sum(p.get("allowed", False) for p in points),
                "timely": sum(p.get("timely", False) for p in points),
                "authorized_under30": sum(
                    p.get("authorized_under30", False) for p in points
                ),
                "progress": dict(
                    Counter(r["progress"][origin]["stages"][name] for r in rows)
                ),
            }
        result[origin]["stages"] = stages_by_name
    result["intervals"] = {
        k: distribution([r.get("spans", {}).get(k) for r in rows]) for k in PATH
    }
    result["writer"] = {
        k: distribution(
            [r["wait"]["parts"][k] if r["verified"] else None for r in rows]
        )
        for k in ("processing", "drain", "handoff", "other")
    }
    result["vision"] = {
        k: distribution([r.get("fine", {}).get("vision", {}).get(k) for r in rows])
        for k in (
            "read_request",
            "await_candidate",
            "to_source",
            "capture",
            "to_reader",
            "reader",
            "publish",
            "to_delivery",
            "return",
        )
    }
    initial = [r["calls"][0] for r in rows if r.get("calls")]
    result["initial"] = {
        "calls": len(initial),
        "valid": sum(r["valid"] for r in initial),
        "strict": sum(r["strict"] for r in initial),
        "disposition": dict(Counter(r["use"] for r in initial)),
        "first_real": sum(r["first_real"] is not None for r in initial),
        "first_real_unused": sum(r["first_real_unused"] is True for r in initial),
        "first_unencoded": sum(r["first_unencoded"] is True for r in initial),
        "replaced": sum(r.get("replaced", False) for r in initial),
        "reused": sum(r.get("reused", False) for r in initial),
        "straddler": sum(r.get("straddler") is not None for r in initial),
    }
    groups = defaultdict(list)
    for r in rows:
        route = {None: "save", True: "cross", False: "same"}[r["page_change"]]
        for key in (
            "code:" + r["code"],
            "position:" + str(r["request"] % 2),
            "route:" + route,
        ):
            groups[key].append(r)
    result["by"] = {k: subset(v) for k, v in groups.items()}
    return result


def compare(rows):
    index = defaultdict(dict)
    for r in rows:
        key = (r["study"], r["pair"], r["request"])
        require(r["arm"] not in index[key], "duplicate position")
        index[key][r["arm"]] = r
    require(len(index) == 240, "pair coverage")
    differences = []
    for key, arms in sorted(index.items()):
        require(set(arms) == {"C", "F"}, "incomplete position")
        c, f = arms["C"], arms["F"]
        differences.append(
            {
                "study": key[0],
                "pair": key[1],
                "request": key[2],
                "both_verified": c["verified"] and f["verified"],
                "dispatch": {
                    k: offset(f["cuts"][k]["elapsed"], c["cuts"][k]["elapsed"])
                    for k in ORIGINS
                },
                "spans": {
                    k: offset(f.get("spans", {}).get(k), c.get("spans", {}).get(k))
                    for k in PATH
                },
            }
        )
    return differences


def diagnose(plan_bytes, bundle):
    """The caller authenticates custody and scope before supplying any data."""
    study = header(bundle)
    require(
        type(plan_bytes) is bytes
        and sha256(plan_bytes).hexdigest() == PINS["PLAN.json"],
        "changed public plan",
    )
    spec = loads(plan_bytes)
    series = bundle["sessions"]
    expected = list(sessions(spec))
    require(len(series) == len(expected) == 24, "wrong session count")
    rows = []
    for s, assignment in zip(series, expected, strict=True):
        require(s["name"] == assignment[0] + assignment[3], "session order")
        releases, assigned = schedule(spec, assignment)
        messages = [r.value for r in releases if r.kind == "request"]
        rows.extend(inspect_session(study, s, assigned, messages))
    matches = compare(rows)
    complete = len({m["pair"] for m in matches if m["both_verified"]})
    require(
        sum(m["both_verified"] for m in matches) == complete * 20 and len(rows) == 480,
        "inconsistent paired coverage",
    )
    if study != FIXTURE:
        require(
            [s["name"] for s in series if s["verified"]] == ["P01F"]
            and sum(r["status"] == "not_launched" for r in rows) == 460
            and complete == 0
            and bundle["report"]["eligible_for_review"] is False,
            "changed interrupted-series outcome",
        )
    return {
        "format": "openskydive.dispatch_study.diagnostics.v1",
        "study": study,
        "source": bundle["source"],
        "artificial_fixture": study == FIXTURE,
        "unit": "ns",
        "complete_pairs": complete,
        "rows": rows,
        "pairs": matches,
        "arms": {
            arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ("C", "F")
        },
    }
