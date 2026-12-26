"""Only fabricated ledgers; no desktop, model, GUI or accelerator imports."""

import copy
import hashlib
import json
import subprocess
import sys

import pytest

from openskydive.duplex.paired_benchmark import (
    DEADLINE_US,
    SCHEDULE,
    SCHEMA,
    SHARED_HASHES,
    STRICT_US,
    ContractError,
    Outcome,
    digest,
    score,
)


def h(tag):
    return hashlib.sha256(str(tag).encode()).hexdigest()


def manifest():
    controls = {key: h(key) for key in (*SHARED_HASHES, "serial", "duplex")}
    controls["max_frame_age_us"] = 1_000_000
    return {
        "schema": SCHEMA,
        "evidence_label": "synthetic",
        "controls": controls,
        "pairs": [
            {
                "pair_id": i,
                "layout": layout,
                "direction": d,
                "order": order,
                "prompt_sha256": h("prompt-" + d),
                "start_scene_sha256": h((layout, 0 if d == "F" else 1)),
                "goal_scene_sha256": h((layout, 1 if d == "F" else 0)),
            }
            for i, (layout, d, order) in enumerate(SCHEDULE, 1)
        ],
    }


def trial(m, p, arm, visible=1_000_000, terminal="completed"):
    i = p["pair_id"]
    initial = 0 if p["direction"] == "F" else 1
    owner, generation = h(f"owner:{i}:{arm}"), 1
    owned = {"owner_sha256": owner, "generation": generation}
    frames = [
        {
            "seq": 1,
            "capture_start_us": -110_000,
            "source_us": -100_000,
            "capture_end_us": -90_000,
            "ready_us": -80_000,
            **owned,
            "rgb_sha256": h(f"baseline:{i}:{arm}"),
            "scene_sha256": p["start_scene_sha256"],
            "page": initial,
            "visual_receipt_sha256": h(f"visual:{i}:{arm}:1"),
        },
        {
            "seq": 2,
            "capture_start_us": visible - 30_000,
            "source_us": visible - 20_000,
            "capture_end_us": visible - 10_000,
            "ready_us": visible,
            **owned,
            "rgb_sha256": h(f"result:{i}:{arm}"),
            "scene_sha256": p["goal_scene_sha256"],
            "page": 1 - initial,
            "visual_receipt_sha256": h(f"visual:{i}:{arm}:2"),
        },
    ]
    return {
        "pair_id": i,
        "arm": arm,
        "binding_sha256": digest(m),
        **owned,
        "prompt_sha256": p["prompt_sha256"],
        "reset_scene_sha256": p["start_scene_sha256"],
        "mode_sha256": m["controls"]["serial" if arm == "A" else "duplex"],
        "audit": {
            "owned_scope": True,
            "policy_isolated": True,
            "trace_complete": True,
            "source_clock_verified": True,
            "non_target_state_unchanged": True,
            "receipt_sha256": h(f"audit:{i}:{arm}"),
        },
        "terminal": {
            "reason": terminal,
            "at_us": DEADLINE_US
            if terminal == "deadline"
            else min(DEADLINE_US, visible + 1_000),
        },
        "frames": frames,
        "policy_reads": [
            {"channel": "prompt", "seq": None, "at_us": 0},
            {"channel": "owned_rgb", "seq": 1, "at_us": 10_000},
        ],
        "actions": [
            {
                "id": 1,
                "at_us": 200_000,
                "frame_seq": 1,
                **owned,
                "target": "page_flip",
                "coordinate_source": "model_rgb",
                "receipt_sha256": h(f"action:{i}:{arm}"),
                "grounding_receipt_sha256": h(f"grounding:{i}:{arm}"),
            }
        ],
        "transitions": [
            {
                "at_us": 250_000,
                "from_page": initial,
                "to_page": 1 - initial,
                "action_id": 1,
                **owned,
                "receipt_sha256": h(f"oracle:{i}:{arm}"),
            }
        ],
    }


def ledger(n=16):
    m = manifest()
    rs = [
        trial(m, p, a, 1_000_000 if a == "A" else 800_000)
        for p in m["pairs"]
        for a in p["order"]
    ]
    return {
        "manifest": m,
        "records": rs[:n],
        "stop": None if n == 16 else "before_next_trial",
    }


def get(doc):
    return score(doc, expected_manifest_sha256=digest(doc["manifest"]))


def invalid(change):
    d = ledger(1)
    change(d["records"][0])
    d["stop"] = "safety_or_evidence_failure"
    s = get(d)
    assert s["pairs"][0]["A"]["outcome"] == Outcome.INVALID
    assert s["pairs"][0]["A"]["capped_us"] is None
    assert s["pairs"][0]["B"]["outcome"] == Outcome.NOT_RUN
    assert s["paired_capped"]["both_scored_pairs"] == 0
    return s["pairs"][0]["A"]["reason"]


def test_schedule_and_visible_latencies_on_all_synthetic_trials():
    d = ledger()
    s = get(d)
    assert s["evidence_scope"] == "offline_ledger_only_unverified_producers"
    assert s["observation_basis"] == "policy_capture_readiness"
    assert (
        s["independent_user_visible_latency"]
        == "not_measured_mode_agnostic_observer_required"
    )
    assert s["gpu_overlap"] == s["host_overlap"] == "not_measured"
    assert (
        s["session_complete"] and s["comparison_scope"] == "descriptive_complete_pilot"
    )
    assert s["per_arm"]["A"]["strict"] == s["per_arm"]["B"]["eventual"] == 8
    assert [(r["layout"], r["direction"], r["order"]) for r in s["pairs"]] == list(
        SCHEDULE
    )
    assert s["paired_capped"] == {
        "planned_pairs": 8,
        "both_scored_pairs": 8,
        "median_B_minus_A_us": -200_000,
    }
    assert s["paired_visible_capped"] == s["paired_capped"]
    assert s["per_arm"]["A"]["observed_visible"] == 8
    assert s["pairs"][0]["A"]["observed_correct_visible_us"] == 1_000_000
    assert (
        s["pairs"][0]["A"]["terminal_us"] == 1_001_000
    )  # separate from visible latency


@pytest.mark.parametrize(
    "t,expected",
    [
        (STRICT_US, Outcome.STRICT),
        (STRICT_US + 1, Outcome.EVENTUAL),
        (DEADLINE_US, Outcome.EVENTUAL),
    ],
)
def test_exact_time_boundaries(t, expected):
    d = ledger(1)
    d["records"][0] = trial(d["manifest"], d["manifest"]["pairs"][0], "A", t)
    r = get(d)["pairs"][0]["A"]
    assert r["outcome"] == expected and r["capped_us"] == t


def test_timeout_retains_observed_effect_without_inflating_completion():
    d = ledger(2)
    d["records"][1] = trial(
        d["manifest"], d["manifest"]["pairs"][0], "B", 500_000, "deadline"
    )
    s = get(d)
    b = s["pairs"][0]["B"]
    assert (
        b["outcome"] == Outcome.TIMEOUT and b["observed_correct_visible_us"] == 500_000
    )
    assert not b["eventual"] and b["capped_us"] == DEADLINE_US
    assert s["paired_capped"]["median_B_minus_A_us"] == 11_000_000
    assert b["visible_capped_us"] == 500_000
    assert s["paired_visible_capped"]["median_B_minus_A_us"] == -500_000
    assert s["per_arm"]["B"]["observed_visible"] == 1
    assert (
        not s["session_complete"] and s["comparison_scope"] == "partial_diagnostic_only"
    )
    assert (
        s["per_arm"]["B"]["attempted"] == 1
        and s["per_arm"]["B"]["outcomes"]["not_run"] == 7
    )


def test_callback_and_transition_without_fresh_visible_frame_fail():
    d = ledger(2)
    d["records"][0]["frames"].pop()
    s = get(d)
    assert s["pairs"][0]["A"]["outcome"] == Outcome.UNVERIFIED
    assert s["pairs"][0]["A"]["observed_correct_visible_us"] is None
    assert s["pairs"][0]["A"]["capped_us"] == DEADLINE_US
    # Even a camera capture starting before the transition cannot independently confirm it.
    d["records"][0] = trial(d["manifest"], d["manifest"]["pairs"][0], "A")
    d["records"][0]["frames"][1]["capture_start_us"] = 250_000
    assert get(d)["pairs"][0]["A"]["outcome"] == Outcome.UNVERIFIED


def test_timeout_with_no_action_is_measured_but_not_a_success():
    d = ledger(1)
    r = d["records"][0]
    r["terminal"] = {"reason": "deadline", "at_us": DEADLINE_US}
    r["frames"].pop()
    r["actions"].clear()
    r["transitions"].clear()
    a = get(d)["pairs"][0]["A"]
    assert a["outcome"] == Outcome.TIMEOUT and a["observed_correct_visible_us"] is None


@pytest.mark.parametrize(
    "mutator,reason",
    [
        (lambda r: r["actions"][0].update(coordinate_source="oracle"), "provenance"),
        (
            lambda r: r["policy_reads"].append(
                {"channel": "fixture_oracle", "seq": None, "at_us": 20_000}
            ),
            "forbidden",
        ),
        (
            lambda r: r["policy_reads"][1].update(oracle_xy=[20, 30]),
            "unexpected/missing",
        ),
        (lambda r: r["audit"].update(policy_isolated=False), "isolation"),
        (lambda r: r["actions"][0].update(owner_sha256=h("other")), "ownership"),
        (lambda r: r["frames"][1].update(generation=2), "ownership"),
        (lambda r: r["frames"][0].update(source_us=-89_000), "future timestamp"),
        (lambda r: r["policy_reads"][1].update(seq=2), "unavailable"),
        (lambda r: r["policy_reads"].pop(), "latest RGB"),
        (
            lambda r: r["frames"][0].update(
                capture_start_us=-990_000, source_us=-980_000
            ),
            "stale/changed",
        ),
        (
            lambda r: r["actions"].append(copy.deepcopy(r["actions"][0])),
            "duplicate/redundant",
        ),
        (lambda r: r["transitions"].clear(), "lacks oracle"),
        (lambda r: r["transitions"][0].update(at_us=100_000), "no matching"),
        (lambda r: r["frames"][0].update(page=False), "invalid independent"),
        (lambda r: r["audit"].update(trace_complete=False), "incomplete trace"),
        (
            lambda r: r["audit"].update(source_clock_verified=False),
            "source clock/order",
        ),
        (lambda r: r["audit"].update(non_target_state_unchanged=False), "non-target"),
        (
            lambda r: r["frames"][1].update(
                scene_sha256=h("corrupt other control"),
                rgb_sha256=h("wrong full layout"),
            ),
            "unexpected semantic",
        ),
        (lambda r: r.update(reset_scene_sha256=h("wrong reset")), "unmatched"),
        (lambda r: r.update(mode_sha256=h("wrong mode")), "wrong mode"),
    ],
)
def test_fail_closed_safety_and_evidence(mutator, reason):
    assert reason in invalid(mutator)


def test_newer_scene_and_regressing_rgb_read_invalidate_old_action():
    def change(r):
        new = copy.deepcopy(r["frames"][1])
        new.update(
            seq=2,
            capture_start_us=60_000,
            source_us=70_000,
            capture_end_us=80_000,
            ready_us=90_000,
            page=None,
        )
        r["frames"][1]["seq"] = 3
        r["frames"].insert(1, new)

    assert "stale/changed" in invalid(change)

    def regress(r):
        change(r)
        r["policy_reads"].extend(
            [
                {"channel": "owned_rgb", "seq": 2, "at_us": 100_000},
                {"channel": "owned_rgb", "seq": 1, "at_us": 110_000},
            ]
        )

    assert "regressed" in invalid(regress)


@pytest.mark.parametrize("source", [70_000, 200_000])
def test_delayed_delivery_cannot_hide_pre_action_or_tied_changed_source(source):
    def change(r):
        new = copy.deepcopy(r["frames"][1])
        new.update(
            seq=2,
            capture_start_us=source - 10_000,
            source_us=source,
            capture_end_us=source + 10_000,
            ready_us=220_000,
            page=r["frames"][0]["page"],
            visual_receipt_sha256=h("delayed-independent"),
        )
        r["frames"][1]["seq"] = 3
        r["frames"].insert(1, new)
        # Source precedes/ties emission, but the newly changed scene isn't delivered until after it.

    assert "stale/changed" in invalid(change)


@pytest.mark.parametrize("same_scene,source", [(True, 70_000), (False, 210_000)])
def test_delayed_same_scene_or_genuinely_post_action_source_not_false_stale(
    same_scene, source
):
    d = ledger(1)
    r = d["records"][0]
    scene = r["frames"][0] if same_scene else r["frames"][1]
    new = copy.deepcopy(scene)
    new.update(
        seq=2,
        capture_start_us=source - 10_000,
        source_us=source,
        capture_end_us=source + 5_000,
        ready_us=220_000,
        page=r["frames"][0]["page"] if same_scene else None,
        scene_sha256=r["frames"][0]["scene_sha256"]
        if same_scene
        else h("intermediate"),
        visual_receipt_sha256=h("independent-late"),
    )
    r["frames"][1]["seq"] = 3
    r["frames"].insert(1, new)
    assert get(d)["pairs"][0]["A"]["outcome"] == Outcome.STRICT


def test_full_expected_goal_must_remain_stable_after_first_proof():
    def corrupt_later(r):
        frame = copy.deepcopy(r["frames"][1])
        frame.update(
            seq=3,
            capture_start_us=1_000_100,
            source_us=1_000_200,
            capture_end_us=1_000_300,
            ready_us=1_000_400,
            scene_sha256=h("later other-control mutation"),
            rgb_sha256=h("later corrupted"),
            visual_receipt_sha256=h("later visual"),
        )
        r["frames"].append(frame)

    # With the page bit still at goal but semantic state corrupted, this is invalid.
    assert "unexpected semantic" in invalid(corrupt_later)

    def obscured_later(r):
        corrupt_later(r)
        r["frames"][-1]["page"] = None

    assert "contradicted" in invalid(obscured_later)


def test_goal_frozen_as_complementary_layout_semantic_state():
    d = ledger(1)
    d["manifest"]["pairs"][0]["goal_scene_sha256"] = h("unmatched goal")
    with pytest.raises(ContractError, match="complementary"):
        get(d)


def test_abort_not_run_and_no_capped_pair():
    d = ledger(2)
    r = d["records"][1]
    r.update(
        terminal={"reason": "ownership_loss", "at_us": 40_000},
        frames=[],
        policy_reads=[],
        actions=[],
        transitions=[],
    )
    r["audit"].update(owned_scope=False, trace_complete=False)
    d["stop"] = "ownership_loss"
    s = get(d)
    assert s["pairs"][0]["B"]["outcome"] == Outcome.INTERRUPTED
    assert s["pairs"][1]["B"]["outcome"] == Outcome.NOT_RUN
    assert (
        s["paired_capped"]["both_scored_pairs"]
        == s["paired_visible_capped"]["both_scored_pairs"]
        == 0
    )
    assert (
        not s["session_complete"] and s["comparison_scope"] == "partial_diagnostic_only"
    )
    assert s["per_arm"]["A"]["strict"] == 1


def test_no_silent_partial_wrong_order_or_records_after_fatal():
    d = ledger(1)
    d["stop"] = None
    with pytest.raises(ContractError, match="silent partial"):
        get(d)
    d = ledger(2)
    d["records"][0], d["records"][1] = d["records"][1], d["records"][0]
    with pytest.raises(ContractError, match="record order"):
        get(d)
    d = ledger(2)
    d["records"][0]["audit"]["policy_isolated"] = False
    with pytest.raises(ContractError, match="mandatory stop"):
        get(d)
    d = ledger(1)
    d["records"][0]["audit"]["policy_isolated"] = False
    with pytest.raises(ContractError, match="mandatory stop"):
        get(d)


def test_manifest_identity_order_and_owner_epoch_dedup():
    d = ledger(1)
    frozen = digest(d["manifest"])
    d["manifest"]["controls"]["model"] = h("posthoc model")
    with pytest.raises(ContractError, match="external frozen pin"):
        score(d, expected_manifest_sha256=frozen)
    d = ledger()
    d["manifest"]["pairs"][0]["order"] = "BA"
    with pytest.raises(ContractError, match="frozen schedule"):
        get(d)
    d = ledger(2)
    a, b = d["records"]
    b["owner_sha256"] = a["owner_sha256"]
    for item in b["frames"] + b["actions"] + b["transitions"]:
        item["owner_sha256"] = a["owner_sha256"]
    d["stop"] = "safety_or_evidence_failure"
    assert "reused owner/request generation" in get(d)["pairs"][0]["B"]["reason"]


def test_distinct_role_and_per_trial_receipt_digests():
    assert "receipt reused" in invalid(
        lambda r: r["transitions"][0].update(
            receipt_sha256=r["frames"][1]["visual_receipt_sha256"]
        )
    )
    d = ledger(2)
    d["records"][1]["audit"]["receipt_sha256"] = d["records"][0]["audit"][
        "receipt_sha256"
    ]
    d["stop"] = "safety_or_evidence_failure"
    assert "receipt reused" in get(d)["pairs"][0]["B"]["reason"]


def test_cli_offline_entry_point_and_duplicate_json(tmp_path):
    d = ledger(2)
    source = tmp_path / "fabricated.json"
    source.write_text(json.dumps(d), encoding="utf-8")
    command = [
        sys.executable,
        "-B",
        "-m",
        "openskydive.duplex.paired_benchmark",
        str(source),
        "--manifest-sha256",
        digest(d["manifest"]),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["paired_capped"]["both_scored_pairs"] == 1
    source.write_text(
        '{"manifest":{},"manifest":{},"records":[],"stop":null}', encoding="utf-8"
    )
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "duplicate JSON key" in result.stderr
