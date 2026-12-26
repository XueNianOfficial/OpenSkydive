"""CPU-only proof of preparation isolation and stale-observation rejection."""

from dataclasses import replace

import pytest

from openskydive.duplex.plan_ir_v3 import build_slot_ledger
from openskydive.duplex.plan_prep_v3 import (
    AdvisoryHint,
    PrefixPreparation,
    PrepStatus,
    VisualSnapshot,
    VisualTarget,
)

PROMPT = "打开便签保存「预备专用字X7」"
PREFIX = "PLAN\nOPEN:NOTES|"
FULL = "PLAN\nOPEN:NOTES|WRITE:L1\nEND"
TARGET = VisualTarget("app_notes", (320.0, 200.0), 0.91)


def session(text=PROMPT):
    return PrefixPreparation(build_slot_ledger(text), 7)


def snap(
    *,
    generation=2,
    frame_seq=5,
    source_seq=5,
    source_start=0.60,
    frame_start=0.60,
    end=0.64,
    state="ready",
    targets=(TARGET,),
):
    return VisualSnapshot(
        generation,
        frame_seq,
        frame_start,
        source_seq,
        source_start,
        end,
        state,
        targets,
    )


def hint_ready(s=None, view=None):
    s = s or session()
    view = view or snap()
    request = s.observe(PREFIX, current_epoch=7, at=0.40)
    assert request is not None and request.target == "app_notes"
    assert s.record(
        request, view, current_epoch=7, current_generation=2, boundary=0.1, now=0.66
    )
    return s, view


def finish(s, raw=FULL, *, at=0.738, **kw):
    return s.finish(raw, current_epoch=7, transport_complete=True, at=at, **kw)


def claim(s, view, **kw):
    args = {"current_epoch": 7, "current_generation": 2, "boundary": 0.1, "now": 0.745}
    args.update(kw)
    return s.claim(view, **args)


def test_delimiter_not_token_text_confirms_only_label():
    s = session()
    for raw in ("P", "PLAN", "PLAN\n", "PLAN\nOPEN:NOTE", "PLAN\nOPEN:NOTES"):
        assert s.observe(raw, current_epoch=7, at=0.30) is None
    req = s.observe(PREFIX, current_epoch=7, at=0.40)
    assert req is not None and req.target == "app_notes"
    assert (
        not hasattr(req, "xy")
        and not hasattr(req, "steps")
        and not hasattr(req, "slot_id")
    )
    assert "预备专用字" not in repr(req)


def test_readonly_hint_not_exposed_until_transport_complete_then_one_shot():
    s, view = hint_ready()
    assert claim(s, view) is None
    # END from a prefix is not EOS and never releases.
    assert s.observe(FULL, current_epoch=7, at=0.70) is not None
    assert claim(s, view) is None
    assert s.status is PrepStatus.PENDING
    assert finish(s)
    h = claim(s, view)
    assert isinstance(h, AdvisoryHint) and h.advisory_only
    assert h.target == TARGET and h.epoch == 7 and h.generation == 2
    assert claim(s, view) is None


def test_accepts_route_whitespace_and_completed_lines_without_model_text():
    s = session("打开便签保存「测试预取字Y1」")
    partial = "PLAN\r\n  OPEN:NOTES  \r\n"
    req = s.observe(partial, current_epoch=7, at=0.34)
    assert req.target == "app_notes"
    v = snap()
    assert s.record(
        req, v, current_epoch=7, current_generation=2, boundary=0.1, now=0.66
    )
    assert finish(s, partial + " WRITE:L1 \r\nEND\r\n")
    assert claim(s, v).target == TARGET


@pytest.mark.parametrize(
    "raw",
    [
        PREFIX + "WRITE:L1|CLICK:modal_dismiss",
        PREFIX + "WRITE:L1|HOTKEY:CTRL+S",
        PREFIX + "WRITE:L1|WRITE:L1|",
        PREFIX + "WRITE:L2|",
        PREFIX + "WRITE:L1\nEND\nOPEN:NOTES",
        PREFIX + "raw text",
        "PLAN\nOPEN:NOTES||",
    ],
)
def test_invalid_suffix_clears_pending_cache_sticky(raw):
    s, v = hint_ready()
    assert s.observe(raw, current_epoch=7, at=0.70) is None
    assert s.status is PrepStatus.INVALID
    assert not finish(s)
    assert claim(s, v) is None


@pytest.mark.parametrize(
    "raw",
    [
        "PLAN\nOPEN:NOTES\nEND",  # missing mandatory literal slot
        "PLAN\nOPEN:NOTES|WRITE:L1",  # missing END
        "PLAN\nOPEN:NOTES|WRITE:L1\nEND\nextra",
        "PLAN\nOPEN:NOTES|WRITE:L1\nEND\nEND",
    ],
)
def test_final_binding_or_envelope_failure_has_no_hint(raw):
    s, v = hint_ready()
    assert not finish(s, raw)
    assert claim(s, v) is None


def test_reject_incomplete_transport_even_with_valid_end():
    s, v = hint_ready()
    assert not s.finish(FULL, current_epoch=7, transport_complete=False, at=0.738)
    assert claim(s, v) is None


def test_reject_token_limit_even_with_valid_end():
    s, v = hint_ready()
    assert not finish(s, token_limit_hit=True)
    assert claim(s, v) is None


def test_nonmonotonic_cumulative_and_old_epoch_permanently_invalidate():
    s, v = hint_ready()
    assert s.observe("PLAN\nOPEN:NOTEPAD|", current_epoch=7, at=0.70) is None
    assert s.status is PrepStatus.INVALID
    assert not finish(s)
    s, v = hint_ready()
    assert s.observe(FULL, current_epoch=8, at=0.70) is None
    assert s.status is PrepStatus.CANCELLED
    assert claim(s, v) is None


def test_cancel_during_decode_or_after_finish_never_returns_hint():
    s, v = hint_ready()
    assert not finish(s, cancelled=True)
    assert claim(s, v) is None
    s, v = hint_ready()
    assert finish(s)
    assert claim(s, v, cancelled=True) is None
    assert s.status is PrepStatus.CANCELLED


def test_new_text_after_finish_invalidates_even_if_repeated_finish_call():
    s, v = hint_ready()
    assert finish(s)
    assert not finish(s, FULL + "\nunknown", at=0.740)
    assert s.status is PrepStatus.INVALID
    assert claim(s, v) is None


@pytest.mark.parametrize(
    "changes,claim_args",
    [
        ({"generation": 3}, {"current_generation": 3}),
        (
            {
                "source_seq": 6,
                "frame_seq": 6,
                "source_start": 0.70,
                "frame_start": 0.70,
                "end": 0.73,
            },
            {},
        ),
        (
            {
                "frame_seq": 6,
                "frame_start": 0.71,
                "end": 0.73,
                "targets": (VisualTarget("app_notes", (321.0, 200.0), 0.91),),
            },
            {},
        ),
        ({"state": "modal"}, {}),
        ({"state": "busy"}, {}),
        ({"targets": ()}, {}),
        ({}, {"boundary": 0.61}),  # previous action boundary moved
        ({}, {"now": 0.86}),  # actual source older than cap
        ({}, {"current_epoch": 8}),
    ],
)
def test_any_changed_source_or_scene_boundary_or_epoch_is_miss(changes, claim_args):
    s, v = hint_ready()
    assert finish(s)
    latest = snap(**changes)
    assert claim(s, latest, **claim_args) is None
    assert claim(s, v) is None  # miss consumed, not retried


def test_cached_frame_does_not_falsely_refresh_encoded_provenance():
    s = session()
    req = s.observe(PREFIX, current_epoch=7, at=0.40)
    # The screenshot is new (.69), the actual encoder source is before boundary.
    stale = snap(
        frame_seq=8, source_seq=3, source_start=0.10, frame_start=0.69, end=0.70
    )
    assert not s.record(
        req, stale, current_epoch=7, current_generation=2, boundary=0.2, now=0.71
    )
    assert finish(s)
    assert claim(s, stale) is None


def test_newer_cached_frame_same_encoded_source_is_acceptable_with_age_bound():
    s, v = hint_ready()
    assert finish(s)
    latest = replace(v, frame_seq=6, frame_start=0.72, observation_end=0.73)
    assert claim(s, latest) is not None


def test_new_generation_may_prepare_new_source_before_commit_but_old_result_rejected():
    s = session()
    req = s.observe(PREFIX, current_epoch=7, at=0.40)
    v2 = snap()
    assert s.record(
        req, v2, current_epoch=7, current_generation=2, boundary=0.1, now=0.66
    )
    v3 = snap(
        generation=3,
        frame_seq=6,
        source_seq=6,
        source_start=0.68,
        frame_start=0.68,
        end=0.70,
    )
    assert s.record(
        req, v3, current_epoch=7, current_generation=3, boundary=0.67, now=0.71
    )
    assert not s.record(
        req, v2, current_epoch=7, current_generation=2, boundary=0.1, now=0.72
    )
    assert finish(s)
    h = claim(s, v3, current_generation=3, boundary=0.67)
    assert h is not None and h.generation == 3


def test_late_lookup_after_transport_is_not_preparation():
    s = session()
    req = s.observe(PREFIX, current_epoch=7, at=0.40)
    v = snap()
    assert finish(s)
    assert not s.record(
        req, v, current_epoch=7, current_generation=2, boundary=0.1, now=0.74
    )
    assert claim(s, v) is None


@pytest.mark.parametrize(
    "targets",
    [
        (),
        (VisualTarget("app_notes", (320.0, 200.0), 0.2),),
        (VisualTarget("app_notes", (-1.0, 200.0), 0.91),),
        (VisualTarget("app_notes", (float("nan"), 200.0), 0.91),),
        (VisualTarget("app_notes", (320.0, 200.0), float("nan")),),
        (TARGET, TARGET),
        (VisualTarget("page_flip", (50.0, 50.0), 0.99),),
    ],
)
def test_no_guess_or_modal_page_flip_for_invisible_unreliable_target(targets):
    s = session()
    req = s.observe(PREFIX, current_epoch=7, at=0.40)
    v = snap(targets=targets)
    assert not s.record(
        req, v, current_epoch=7, current_generation=2, boundary=0.1, now=0.66
    )
    assert finish(s)
    assert claim(s, v) is None


def test_first_recall_unknown_and_set_toggle_unqualified_do_not_offer_runtime_hint():
    s = session("打开常用项")
    assert s.observe("PLAN\nRECALL\n", current_epoch=7, at=0.40) is None
    assert not finish(s, "PLAN\nRECALL\nEND")
    s = session("打开设置，开启同步开关")
    req = s.observe("PLAN\nOPEN:SETTINGS|", current_epoch=7, at=0.40)
    v = snap(targets=(VisualTarget("app_settings", (220.0, 120.0), 0.91),))
    assert req.target == "app_settings"
    assert s.record(
        req, v, current_epoch=7, current_generation=2, boundary=0.1, now=0.66
    )
    assert not finish(s, "PLAN\nOPEN:SETTINGS|SET_TOGGLE:G1\nEND")
    assert claim(s, v) is None


def test_revision_requires_exact_active_slot_and_wrong_kind_prefix_rejected():
    source = "打开记事本保存「旧页」，前面的指令全部作废，打开便签保存「新页」"
    s = session(source)
    req = s.observe("PLAN\nOPEN:NOTES|", current_epoch=7, at=0.40)
    assert req.target == "app_notes"
    assert s.observe("PLAN\nOPEN:NOTES|WRITE:L1|", current_epoch=7, at=0.41) is None
    assert s.status is PrepStatus.INVALID


def test_explicit_abstain_or_stop_have_no_target():
    s = session()
    assert s.observe("ABSTAIN\nEND", current_epoch=7, at=0.40) is None
    assert not finish(s, "ABSTAIN\nEND")
    s = session("停止")
    assert s.observe("STOP\nEND", current_epoch=7, at=0.40) is None
    assert not finish(s, "STOP\nEND")


def test_wrong_source_slot_order_rejected_even_if_each_slot_exists():
    s = session("打开便签保存「甲」随后保存「乙」")
    assert s.observe("PLAN\nOPEN:NOTES|WRITE:L2|", current_epoch=7, at=0.40) is None
    assert s.status is PrepStatus.INVALID
