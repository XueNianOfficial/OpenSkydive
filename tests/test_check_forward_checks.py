"""Invented, integer-clock checks. No wall time, image, worker, page or inference."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from openskydive.check_forward import MS
from openskydive.check_forward.detail import action_clocks
from openskydive.check_forward.disclosure import Clock
from openskydive.check_forward.policy import PolicyAudit
from openskydive.check_forward.projection import actions
from openskydive.check_forward.rebuild import T0, Rebuild, evaluations
from openskydive.check_forward.witness import physical_checks, tick

ORIGIN = T0 - 100 * MS


def host(ms):
    return ORIGIN + tick(ms)


def fixture(suffix="drain", *, waiting=True, mismatch=0.125, cleanup=False):
    """A single save with either a terminal check or one abandoned suffix."""
    action = {
        "seq": 1,
        "draft_seq": 2,
        "draft_at": 15,
        "issue": 10,
        "sent": 20,
        "version": 4,
        "goal": "A",
        "input": "项目进度00完成",
        "guards": [[12, True], [17, True]],
        "kind": "save",
        "checks": [],
    }
    j = {"actions": [action], "effects": [], "receipts": []}
    models = {"effect": [], "receipt": []}
    calls, windows, observations = [], [], {}
    events = {"timeout": []}
    if suffix in ("drain", "abort"):
        action["timed_out"] = True
        events["timeout"].append({"at": host(2050)})
    if suffix == "interrupt":
        action["interrupted"] = True
        action["input_blocked"] = True
    phases = [] if suffix == "interrupt" else (["wait"] if waiting else []) + [suffix]
    for n, kind in enumerate(phases):
        end = 30 + 10 * n if kind != "abort" else 2021
        seq = 3 + n
        q = {
            "action": 0,
            "purpose": "verify",
            "id": n,
            "check": n,
            "after": 20 * MS,
            "minimum": seq - 1,
            "start": (21 if not n else 33) * MS,
            "exit": end * MS,
            "reject_begin": 0,
            "reject_end": 0,
        }
        calls.append(q)
        w = {
            "action": 0,
            "purpose": "verify",
            "effective": None,
            "first_real": None,
            "strict": False,
            "used": None,
            "first": None,
            "first_after": None,
        }
        windows.append(w)
        if kind == "abort":
            q.update(disposition="aborted", error="CancelledError")
            w["use"] = "aborted"
            continue
        use = "cleanup" if cleanup and kind != "wait" else "available"
        q.update(
            frame=seq, source=seq, classified=host(end) + 50, read=n, disposition=use
        )
        w.update(
            use=use,
            first_real=seq,
            first=seq,
            first_after=seq,
            used=seq,
            strict=use == "available",
            effective=end * MS if use == "available" else None,
        )
        observations[seq] = {"published_at": end - 1}
        verdict = "wait" if kind == "wait" else "accept"
        raw = [0.0, 1.0, 0.0] if kind == "wait" else [1.0, 0.0, 0.0]
        j["effects"].append(
            {"start": end + 0.1, "end": end + 0.5, "raw": raw, "verdict": verdict}
        )
        models["effect"].append(
            {
                "start": host(end + 0.2),
                "end": host(end + 0.4),
                "goal": 0,
                "kind": 2,
                "logits": raw,
                "features": [0.0] * 12 + [0.0, 0.0, 1.0],
            }
        )
        check = {"seq": seq, "at": end + 2, "raw": raw, "verdict": verdict}
        if kind != "wait":
            stop = 2040 if kind == "drain" else end + 1
            j["receipts"].append(
                {"start": end + 0.6, "end": stop, "mismatch": mismatch}
            )
            models["receipt"].append(
                {
                    "start": host(end + 0.7),
                    "end": host(stop) - 1,
                    "logits": [-2.0],
                    "gray": "b" * 64,
                }
            )
            if kind == "drain":
                action["comparison_timeout"] = {
                    "call": n,
                    "check": n,
                    "effect": n,
                    "receipt": 0,
                    "drained": 2045,
                }
                continue
            check.update(
                mismatch=mismatch, verdict="retry" if mismatch >= 0.5 else "accept"
            )
        action["checks"].append(check)
    scene = {
        "seed": 416332,
        "flipped": False,
        "tick": 3,
        "page": 0,
        "window": "A",
        "status": "ready",
        "note": "",
    }
    fact = {
        "action": 0,
        "delivery": None,
        "key": None,
        "open": None,
        "write": None,
        "before": scene,
        "after": scene,
        "inputs": [],
    }
    row = {
        "request": 0,
        "calls": list(range(len(calls))),
        "code": "D",
        "effects": [fact],
        "times": {"handled": host(2051)},
    }
    tl = SimpleNamespace(
        j=j,
        origin=ORIGIN,
        clock=host,
        by_version={4: row},
        event=lambda i, phase: events[phase][0],
    )
    audit = PolicyAudit.__new__(PolicyAudit)
    audit.tl, audit.j, audit.models, audit.checks = tl, j, models, []
    audit.effects = audit.receipts = 0
    return SimpleNamespace(
        audit=audit,
        tl=tl,
        events=events,
        row=row,
        action=action,
        j=j,
        models=models,
        vision=SimpleNamespace(calls=calls, observations=observations),
        windows=windows,
    )


def second(f):
    times = {"handled": f.row["times"]["handled"]}
    effects, receipts = enumerate(f.j["effects"]), enumerate(f.j["receipts"])
    physical_checks(
        0, f.action, f.vision.calls, effects, receipts, f.events, host, times
    )
    assert next(effects, None) is next(receipts, None) is None
    return times


def assess(f):
    f.audit.verification(f.row, 0, f.action, f.vision.calls)
    assert len(f.j["effects"]) == f.audit.effects == len(f.audit.checks)
    assert len(f.j["receipts"]) == f.audit.receipts
    assert second(f) == f.row["times"]
    return action_clocks(f.tl, f.vision, {"windows": f.windows})


def project(f):
    timing, waits = assess(f)
    info = {"checks": f.audit.checks, "detail": {"actions": timing}, "rows": [f.row]}
    (public,) = actions({"journal": f.j}, f.models, info, Clock(T0, ORIGIN))
    return public, waits


@pytest.mark.parametrize("suffix", ["terminal", "abort", "drain", "interrupt"])
@pytest.mark.parametrize("waiting", [True, False])
@pytest.mark.parametrize("cleanup", [True, False])
@pytest.mark.parametrize("mismatch", [0.0, 0.499, 0.5, 1.0])
def test_timeout_is_never_an_acceptance_or_a_terminal_wait(
    suffix, waiting, cleanup, mismatch
):
    f = fixture(suffix, waiting=waiting, cleanup=cleanup, mismatch=mismatch)
    public, waits = project(f)
    terminal = suffix == "terminal"
    comparison = suffix == "drain"
    wait = waiting and suffix != "interrupt"
    assert len(waits) == public["waits"] == int(wait)
    assert len(public["checks"]) == int(wait) + int(terminal)
    assert public["effects"] == int(wait) + int(terminal or comparison)
    assert public["calls"] == public["effects"] + int(suffix == "abort")
    assert public["read_timeout"] is (suffix == "abort")
    assert (public["comparison_timeout"] is not None) is comparison
    assert (public["comparison_drained"] is not None) is comparison
    assert (public["terminal_at"] is not None) is terminal
    assert (public["last_check"] is not None) is (terminal or wait)
    assert public["terminal"] == (
        ("accept" if mismatch < 0.5 else "retry") if terminal else None
    )
    assert public["issue"] == -90 * MS and public["sent"] == -80 * MS
    if wait:
        assert waits[0]["next_call"] == 1
        available = suffix != "abort" and not cleanup
        assert waits[0]["wait_read"] == (8 * MS if available else None)
        assert waits[0]["enter_read"] == (7 * MS if available else None)
        if not terminal:
            assert public["last_check"] == -68 * MS
    if comparison:
        raw = public["comparison_timeout"]
        assert raw["at"] is raw["verdict"] is None
        assert raw["original"] == "accept" and raw["receipt"]["mismatch"] == mismatch
        assert raw["drained"] == public["comparison_drained"] == 1945 * MS
        assert raw["receipt"]["return"] == public["comparison_end"] == 1940 * MS
    rebuild = Rebuild.__new__(Rebuild)
    rebuild.offset = ORIGIN - T0
    rebuild.j = {"actions": [], "effects": [], "receipts": []}
    rebuild.models = {"effect": [], "receipt": []}
    rebuild.action(public)
    assert rebuild.j == f.j and rebuild.models == f.models


@pytest.mark.parametrize(
    "field", ["call", "check", "effect", "receipt", "early", "late", "extra"]
)
def test_comparison_must_belong_to_the_only_unrecorded_evaluation(field):
    f = fixture()
    pending = f.action["comparison_timeout"]
    if field == "early":
        pending["drained"] = 2039
    elif field == "late":
        pending["drained"] = 2051
    elif field == "extra":
        pending["verdict"] = "accept"
    else:
        pending[field] += 1
    with pytest.raises(ValueError):
        f.audit.verification(f.row, 0, f.action, f.vision.calls)
    with pytest.raises(ValueError):
        second(f)


@pytest.mark.parametrize(
    "change",
    ["boundary", "minimum", "start", "index", "premature", "pretend", "missing"],
)
@pytest.mark.parametrize("suffix", ["abort", "drain"])
def test_no_early_exit_after_wait(change, suffix):
    f = fixture(suffix)
    q = f.vision.calls[-1]
    if change == "boundary":
        q["after"] += 1
    elif change == "minimum":
        q["minimum"] -= 1
    elif change == "start":
        q["start"] = 32 * MS - 1
    elif change == "index":
        q["check"] += 1
    elif change == "premature":
        f.action["checks"][0]["verdict"] = "accept"
    elif change == "pretend":
        f.action["checks"].append(deepcopy(f.action["checks"][0]))
    else:
        del f.action["timed_out"]
    with pytest.raises(ValueError):
        f.audit.verification(f.row, 0, f.action, f.vision.calls)
    with pytest.raises(ValueError):
        second(f)


@pytest.mark.parametrize(
    "change",
    ["at", "verdict", "timed", "drain", "receipt", "original", "kind", "index"],
)
def test_public_drain_cannot_be_given_a_verdict(change):
    a, _ = project(fixture())
    last = a["comparison_timeout"]
    if change == "at":
        last["at"] = last["drained"]
    elif change == "verdict":
        last["verdict"] = "accept"
    elif change == "timed":
        a["timed_out"] = False
    elif change == "drain":
        last["drained"] = last["receipt"]["return"] - 1
    elif change == "receipt":
        last["receipt"] = None
    elif change == "original":
        last["original"] = "retry"
    elif change == "kind":
        a["kind"] = "open"
    else:
        last["check"] -= 1
    with pytest.raises(ValueError):
        list(evaluations(a))


def test_drain_does_not_authorize_delivery():
    f = fixture()
    assess(f)
    f.row["consumer"] = "committed"
    with pytest.raises(ValueError, match="consumption"):
        action_clocks(f.tl, f.vision, {"windows": f.windows})
