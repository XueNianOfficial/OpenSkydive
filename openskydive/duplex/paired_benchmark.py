"""Offline, fail-closed scoring contract for the prospective owned-page duplex pilot.

This module only scores supplied evidence ledgers. It never captures a window,
sends input, builds a model, imports the live evaluator, or authenticates the
producer of a receipt. See research/DUPLEX.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

SCHEMA = "openskydive.owned-page-paired-pilot.v1"
STRICT_US = 8_000_000
DEADLINE_US = 12_000_000
# The page-flip is non-idempotent. This pilot allows one accepted action only.
SCHEDULE = (
    ("L1", "F", "AB"),
    ("L2", "R", "BA"),
    ("L3", "F", "BA"),
    ("L4", "R", "AB"),
    ("L1", "R", "BA"),
    ("L2", "F", "AB"),
    ("L3", "R", "AB"),
    ("L4", "F", "BA"),
)
SHARED_HASHES = (
    "model",
    "vision",
    "prompt_policy",
    "executor",
    "fixture",
    "reset",
    "warmup",
    "freshness",
    "recovery",
    "visual_scorer",
    "oracle",
    "boundary_auditor",
    "candidate_selection",
    "observation_contract",
)
STOP_REASONS = {
    "user_activity",
    "ownership_loss",
    "health_anomaly",
    "telemetry_abort",
    "safety_or_evidence_failure",
    "before_next_trial",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")


class ContractError(ValueError):
    pass


class Outcome(str, Enum):
    STRICT = "strict"
    EVENTUAL = "eventual_only"
    TIMEOUT = "timeout"
    UNVERIFIED = "unverified"
    INTERRUPTED = "interrupted"
    INVALID = "invalid"
    NOT_RUN = "not_run"


@dataclass(frozen=True)
class TrialScore:
    pair_id: int
    arm: str
    outcome: Outcome
    strict: bool
    eventual: bool
    observed_correct_visible_us: int | None
    capped_us: int | None
    visible_capped_us: int | None
    terminal_reason: str | None
    terminal_us: int | None
    reason: str


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ContractError(reason)


def _keys(obj: Any, expected: set[str], label: str) -> None:
    _require(
        type(obj) is dict and set(obj) == expected,
        f"{label}: unexpected/missing fields",
    )


def _list(obj: Any, label: str) -> list:
    _require(type(obj) is list, f"{label}: expected array")
    return obj


def _int(obj: Any, lo: int, hi: int, label: str) -> int:
    _require(type(obj) is int and lo <= obj <= hi, f"{label}: invalid integer")
    return obj


def _hash(obj: Any, label: str) -> str:
    _require(
        type(obj) is str and HEX.fullmatch(obj) is not None, f"{label}: invalid SHA-256"
    )
    return obj


def digest(obj: Any) -> str:
    """Canonical binding, not a signature or external evidence verification."""
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


def _manifest(m: Any) -> tuple[str, list]:
    _keys(m, {"schema", "evidence_label", "controls", "pairs"}, "manifest")
    _require(m["schema"] == SCHEMA, "manifest: wrong schema")
    _require(
        m["evidence_label"] in ("synthetic", "claimed_owned_fixture"),
        "manifest: unknown evidence label",
    )
    c = m["controls"]
    _keys(c, set(SHARED_HASHES) | {"serial", "duplex", "max_frame_age_us"}, "controls")
    for key in (*SHARED_HASHES, "serial", "duplex"):
        _hash(c[key], key)
    _require(c["serial"] != c["duplex"], "controls: arms not distinct")
    _int(c["max_frame_age_us"], 1, 2_000_000, "frame age bound")
    cases = _list(m["pairs"], "pairs")
    _require(len(cases) == len(SCHEDULE), "manifest: exactly eight pairs required")
    scenes = set()
    for i, ((layout, direction, order), p) in enumerate(zip(SCHEDULE, cases), 1):
        _keys(
            p,
            {
                "pair_id",
                "layout",
                "direction",
                "order",
                "prompt_sha256",
                "start_scene_sha256",
                "goal_scene_sha256",
            },
            "pair",
        )
        _int(p["pair_id"], i, i, "pair id")
        _require(
            (p["layout"], p["direction"], p["order"]) == (layout, direction, order),
            "manifest: pair order/layout/direction differs from frozen schedule",
        )
        _hash(p["prompt_sha256"], "prompt")
        scene = _hash(p["start_scene_sha256"], "starting scene")
        _require(scene not in scenes, "manifest: repeated starting scene")
        goal = _hash(p["goal_scene_sha256"], "goal scene")
        _require(goal != scene, "manifest: goal scene equals start")
        scenes.add(scene)
    by_case = {(p["layout"], p["direction"]): p for p in cases}
    for p in cases:
        opposite = by_case[p["layout"], "R" if p["direction"] == "F" else "F"]
        _require(
            p["goal_scene_sha256"] == opposite["start_scene_sha256"],
            "manifest: complementary layout start/goal semantics differ",
        )
    return digest(m), cases


def _out(
    pair_id: int,
    arm: str,
    status: Outcome,
    reason: str,
    terminal: str | None = None,
    visible: int | None = None,
    terminal_us: int | None = None,
) -> TrialScore:
    success = status in (Outcome.STRICT, Outcome.EVENTUAL)
    capped = (
        visible
        if success
        else (DEADLINE_US if status in (Outcome.TIMEOUT, Outcome.UNVERIFIED) else None)
    )
    visible_cap = (
        (visible if visible is not None else DEADLINE_US)
        if capped is not None
        else None
    )
    return TrialScore(
        pair_id,
        arm,
        status,
        status is Outcome.STRICT,
        success,
        visible,
        capped,
        visible_cap,
        terminal,
        terminal_us,
        reason,
    )


def _score_trial(
    r: Any, pair: dict, arm: str, binding: str, controls: dict
) -> TrialScore:
    i = pair["pair_id"]
    _keys(
        r,
        {
            "pair_id",
            "arm",
            "binding_sha256",
            "owner_sha256",
            "generation",
            "prompt_sha256",
            "reset_scene_sha256",
            "mode_sha256",
            "audit",
            "terminal",
            "frames",
            "policy_reads",
            "actions",
            "transitions",
        },
        "trial",
    )
    _int(r["pair_id"], i, i, "trial pair")
    _require(
        r["arm"] == arm and r["binding_sha256"] == binding,
        "trial: binding/order mismatch",
    )
    _require(
        r["mode_sha256"] == controls["serial" if arm == "A" else "duplex"],
        "trial: wrong mode binding",
    )
    _require(
        r["prompt_sha256"] == pair["prompt_sha256"]
        and r["reset_scene_sha256"] == pair["start_scene_sha256"],
        "trial: unmatched prompt/reset",
    )
    owner = _hash(r["owner_sha256"], "owner")
    gen = _int(r["generation"], 1, 2**63 - 1, "generation")
    terminal = r["terminal"]
    _keys(terminal, {"reason", "at_us"}, "terminal")
    why = terminal["reason"]
    _require(
        type(why) is str
        and why in ({"completed", "deadline"} | (STOP_REASONS - {"before_next_trial"})),
        "terminal: unknown reason",
    )
    end = _int(terminal["at_us"], 0, DEADLINE_US, "terminal time")
    _require(
        why != "deadline" or end == DEADLINE_US, "deadline must preserve full timeout"
    )
    audit = r["audit"]
    _keys(
        audit,
        {
            "owned_scope",
            "policy_isolated",
            "trace_complete",
            "source_clock_verified",
            "non_target_state_unchanged",
            "receipt_sha256",
        },
        "audit",
    )
    for key in (
        "owned_scope",
        "policy_isolated",
        "trace_complete",
        "source_clock_verified",
        "non_target_state_unchanged",
    ):
        _require(type(audit[key]) is bool, "audit: expected explicit booleans")
    _hash(audit["receipt_sha256"], "independent audit receipt")
    # An interrupted attempt is preserved, never scored or assigned a cap.
    # The ledger still has to be structurally present. No later trial may run.
    frames = _list(r["frames"], "frames")
    reads = _list(r["policy_reads"], "policy reads")
    actions = _list(r["actions"], "actions")
    transitions = _list(r["transitions"], "transitions")
    if why == "safety_or_evidence_failure":
        return _out(i, arm, Outcome.INVALID, why, why, terminal_us=end)
    if why not in ("completed", "deadline"):
        return _out(i, arm, Outcome.INTERRUPTED, why, why, terminal_us=end)
    _require(
        audit["owned_scope"] and audit["policy_isolated"],
        "audit: ownership or oracle isolation failed",
    )
    _require(audit["trace_complete"], "audit: incomplete trace for nominal result")
    _require(
        audit["source_clock_verified"],
        "audit: source clock/order not independently verified",
    )
    _require(
        audit["non_target_state_unchanged"],
        "audit: non-target fixture state changed or unverified",
    )

    initial = 0 if pair["direction"] == "F" else 1
    goal = 1 - initial
    goal_scene = pair["goal_scene_sha256"]
    fs: dict[int, dict] = {}
    last_seq, last_source, last_ready = 0, -DEADLINE_US - 1, -DEADLINE_US - 1
    for f in frames:
        _keys(
            f,
            {
                "seq",
                "capture_start_us",
                "source_us",
                "capture_end_us",
                "ready_us",
                "owner_sha256",
                "generation",
                "rgb_sha256",
                "scene_sha256",
                "page",
                "visual_receipt_sha256",
            },
            "frame",
        )
        seq = _int(f["seq"], 1, 2**63 - 1, "frame seq")
        start, source, finish, ready = (
            _int(f[k], -DEADLINE_US, end, k)
            for k in ("capture_start_us", "source_us", "capture_end_us", "ready_us")
        )
        _require(
            seq > last_seq
            and last_source < source
            and last_ready <= ready
            and start <= source <= finish <= ready,
            "frame: stale/order/future timestamp",
        )
        _require(
            f["owner_sha256"] == owner
            and type(f["generation"]) is int
            and f["generation"] == gen,
            "frame: ownership/generation mismatch",
        )
        for key in ("rgb_sha256", "scene_sha256", "visual_receipt_sha256"):
            _hash(f[key], key)
        _require(
            f["page"] is None or (type(f["page"]) is int and f["page"] in (0, 1)),
            "frame: invalid independent visual label",
        )
        fs[seq] = f
        last_seq, last_source, last_ready = seq, source, ready
    baseline = [f for f in frames if f["ready_us"] <= 0]
    _require(bool(baseline), "no starting frame available at release")
    base = baseline[-1]
    _require(
        base["page"] == initial
        and base["scene_sha256"] == pair["start_scene_sha256"]
        and -base["source_us"] <= controls["max_frame_age_us"],
        "unverified/stale matched start",
    )

    last_read = -1
    prompt_count = 0
    rgb_reads = []
    for e in reads:
        _keys(e, {"channel", "seq", "at_us"}, "policy read (no oracle payload allowed)")
        t = _int(e["at_us"], 0, end, "policy read time")
        _require(t >= last_read, "policy read: unordered")
        last_read = t
        channel = e["channel"]
        _require(
            channel in ("prompt", "owned_rgb", "model_history", "motor_receipt"),
            "policy read: forbidden/unknown channel",
        )
        if channel == "owned_rgb":
            seq = _int(e["seq"], 1, 2**63 - 1, "policy RGB seq")
            _require(
                seq in fs and fs[seq]["ready_us"] <= t,
                "policy read: unavailable RGB frame",
            )
            _require(
                not rgb_reads or seq >= rgb_reads[-1][1],
                "policy read: regressed RGB seq",
            )
            rgb_reads.append((t, seq))
        else:
            _require(
                e["seq"] is None, "policy read: non-RGB must not expose frame metadata"
            )
            prompt_count += channel == "prompt"
    _require(
        prompt_count == 1
        and bool(reads)
        and reads[0]["channel"] == "prompt"
        and reads[0]["at_us"] == 0,
        "policy must receive one prompt at release",
    )

    _require(len(actions) <= 1, "duplicate/redundant non-idempotent accepted action")
    action = actions[0] if actions else None
    if action is not None:
        _keys(
            action,
            {
                "id",
                "at_us",
                "frame_seq",
                "owner_sha256",
                "generation",
                "target",
                "coordinate_source",
                "receipt_sha256",
                "grounding_receipt_sha256",
            },
            "action",
        )
        _int(action["id"], 1, 1, "action id")
        at = _int(action["at_us"], 1, end, "accepted action time")
        seq = _int(action["frame_seq"], 1, 2**63 - 1, "action source frame")
        _require(
            action["owner_sha256"] == owner
            and type(action["generation"]) is int
            and action["generation"] == gen,
            "action: ownership/generation mismatch",
        )
        _require(
            action["target"] == "page_flip"
            and action["coordinate_source"] == "model_rgb",
            "action: wrong target or oracle/unknown coordinate provenance",
        )
        for key in ("receipt_sha256", "grounding_receipt_sha256"):
            _hash(action[key], key)
        seen = [s for t, s in rgb_reads if t <= at]
        _require(
            bool(seen) and seq == max(seen) and seq in fs,
            "action: source not latest RGB delivered to policy",
        )
        f = fs[seq]
        # Retrospective source-time evidence matters even when delivery was delayed.
        # This detects a stale action offline; it cannot make live dispatch safe.
        later = [v for v in frames if v["source_us"] <= at and v["seq"] > seq]
        _require(
            f["ready_us"] <= at
            and 0 < at - f["source_us"] <= controls["max_frame_age_us"]
            and f["scene_sha256"] == base["scene_sha256"]
            and all(v["scene_sha256"] == f["scene_sha256"] for v in later),
            "action: stale/changed source scene",
        )
    for e in reads:
        if e["channel"] == "motor_receipt":
            _require(
                action is not None and action["at_us"] <= e["at_us"],
                "policy read: motor receipt before accepted action",
            )

    _require(len(transitions) <= 1, "oracle: multiple page transitions")
    visible = None
    if transitions:
        ev = transitions[0]
        _keys(
            ev,
            {
                "at_us",
                "from_page",
                "to_page",
                "action_id",
                "owner_sha256",
                "generation",
                "receipt_sha256",
            },
            "oracle transition",
        )
        t = _int(ev["at_us"], 1, end, "oracle transition time")
        _require(
            action is not None
            and action["at_us"] <= t
            and _int(ev["action_id"], 1, 1, "oracle action id") == action["id"]
            and ev["owner_sha256"] == owner
            and type(ev["generation"]) is int
            and ev["generation"] == gen,
            "oracle: no matching accepted owned action",
        )
        _require(
            type(ev["from_page"]) is int
            and type(ev["to_page"]) is int
            and (ev["from_page"], ev["to_page"]) == (initial, goal),
            "oracle: wrong transition",
        )
        _hash(ev["receipt_sha256"], "independent transition receipt")
        _require(
            all(
                f["page"] != goal and f["scene_sha256"] != goal_scene
                for f in frames
                if f["source_us"] < t
            ),
            "visual goal precedes oracle transition",
        )
        _require(
            all(
                f["scene_sha256"] == goal_scene
                for f in frames
                if f["capture_start_us"] > t and f["page"] == goal
            ),
            "visual goal page has unexpected semantic scene",
        )
        verified = [
            f
            for f in frames
            if f["capture_start_us"] > t
            and f["source_us"] > t
            and f["page"] == goal
            and f["rgb_sha256"] != base["rgb_sha256"]
            and f["scene_sha256"] == goal_scene
        ]
        if verified:
            first = min(verified, key=lambda f: (f["ready_us"], f["seq"]))
            _require(
                all(
                    f["page"] in (None, goal) and f["scene_sha256"] == goal_scene
                    for f in frames
                    if f["seq"] >= first["seq"]
                ),
                "visual result contradicted before terminal",
            )
            visible = first["ready_us"]
    else:
        _require(
            all(f["page"] != goal and f["scene_sha256"] != goal_scene for f in frames),
            "visible goal lacks oracle transition",
        )

    if why == "deadline":
        return _out(
            i, arm, Outcome.TIMEOUT, "deadline reached", why, visible, terminal_us=end
        )
    if visible is None:
        return _out(
            i,
            arm,
            Outcome.UNVERIFIED,
            "completion lacked a fresh independent visible proof",
            why,
            terminal_us=end,
        )
    status = Outcome.STRICT if visible <= STRICT_US else Outcome.EVENTUAL
    return _out(
        i,
        arm,
        status,
        "matched owned transition and fresh visible goal",
        why,
        visible,
        terminal_us=end,
    )


def score(doc: Any, *, expected_manifest_sha256: str) -> dict:
    """Score an explicitly stopped or complete prefix of the frozen sixteen attempts."""
    _keys(doc, {"manifest", "records", "stop"}, "document")
    binding, pairs = _manifest(doc["manifest"])
    _require(
        binding == _hash(expected_manifest_sha256, "external manifest pin"),
        "manifest differs from external frozen pin",
    )
    controls = doc["manifest"]["controls"]
    slots = [(p, arm) for p in pairs for arm in p["order"]]
    records = _list(doc["records"], "records")
    _require(len(records) <= len(slots), "extra records")
    stop = doc["stop"]
    _require(
        stop is None or (type(stop) is str and stop in STOP_REASONS),
        "unknown session stop",
    )
    _require(len(records) == len(slots) or stop is not None, "silent partial session")

    scores: dict[tuple[int, str], TrialScore] = {}
    generations = set()
    used_receipts = set()
    fatal = None
    for n, r in enumerate(records):
        p, arm = slots[n]
        i = p["pair_id"]
        # Reject out-of-order rows, never attribute them to an expected slot.
        _require(
            type(r) is dict
            and type(r.get("pair_id")) is int
            and r.get("pair_id") == i
            and r.get("arm") == arm,
            "record order differs from schedule",
        )
        _require(fatal is None, "trial recorded after mandatory stop")
        try:
            item = _score_trial(r, p, arm, binding, controls)
            key = (r["owner_sha256"], r["generation"])
            _require(
                key not in generations, "reused owner/request generation across trials"
            )
            generations.add(key)
            if item.capped_us is not None:
                # Digests identify per-record receipts, never an undifferentiated whole session.
                receipts = [r["audit"]["receipt_sha256"]]
                receipts.extend(f["visual_receipt_sha256"] for f in r["frames"])
                for a in r["actions"]:
                    receipts.extend(
                        (a["receipt_sha256"], a["grounding_receipt_sha256"])
                    )
                receipts.extend(e["receipt_sha256"] for e in r["transitions"])
                _require(
                    len(receipts) == len(set(receipts))
                    and not used_receipts.intersection(receipts),
                    "receipt reused between evidence roles or trials",
                )
                used_receipts.update(receipts)
        except ContractError as exc:
            term = r.get("terminal")
            raw_reason = term.get("reason") if type(term) is dict else None
            raw_end = term.get("at_us") if type(term) is dict else None
            item = _out(
                i,
                arm,
                Outcome.INVALID,
                str(exc),
                raw_reason if type(raw_reason) is str else None,
                terminal_us=(
                    raw_end
                    if type(raw_end) is int and 0 <= raw_end <= DEADLINE_US
                    else None
                ),
            )
        scores[i, arm] = item
        if item.outcome in (Outcome.INTERRUPTED, Outcome.INVALID):
            fatal = item
    if fatal is not None:
        _require(
            stop
            == (
                "safety_or_evidence_failure"
                if fatal.outcome is Outcome.INVALID
                else fatal.terminal_reason
            ),
            "missing/mismatched mandatory stop",
        )
    elif len(records) == len(slots):
        _require(stop is None, "unexpected stop on complete nominal session")

    for p, arm in slots:
        key = (p["pair_id"], arm)
        if key not in scores:
            scores[key] = _out(*key, Outcome.NOT_RUN, stop or "not recorded")
    per_arm = {}
    for arm in "AB":
        xs = [scores[p["pair_id"], arm] for p in pairs]
        per_arm[arm] = {
            "planned": len(xs),
            "attempted": sum(x.outcome is not Outcome.NOT_RUN for x in xs),
            "scored": sum(x.capped_us is not None for x in xs),
            "strict": sum(x.strict for x in xs),
            "eventual": sum(x.eventual for x in xs),
            "observed_visible": sum(
                x.observed_correct_visible_us is not None for x in xs
            ),
            "outcomes": {o.value: sum(x.outcome is o for x in xs) for o in Outcome},
        }
    paired = []
    deltas = []
    visible_deltas = []
    for p in pairs:
        i = p["pair_id"]
        a, b = scores[i, "A"], scores[i, "B"]
        delta = None
        if a.capped_us is not None and b.capped_us is not None:
            delta = b.capped_us - a.capped_us
            deltas.append(delta)
        visible_delta = None
        if a.visible_capped_us is not None and b.visible_capped_us is not None:
            visible_delta = b.visible_capped_us - a.visible_capped_us
            visible_deltas.append(visible_delta)
        paired.append(
            {
                "pair_id": i,
                "layout": p["layout"],
                "direction": p["direction"],
                "order": p["order"],
                "A": asdict(a),
                "B": asdict(b),
                "B_minus_A_capped_us": delta,
                "B_minus_A_visible_capped_us": visible_delta,
            }
        )
    return {
        "schema": SCHEMA,
        "manifest_sha256": binding,
        "evidence_label": doc["manifest"]["evidence_label"],
        "evidence_scope": "offline_ledger_only_unverified_producers",
        "observation_basis": "policy_capture_readiness",
        "independent_user_visible_latency": "not_measured_mode_agnostic_observer_required",
        "paired_capped_basis": "completion_gated_policy_capture_readiness",
        "paired_visible_capped_basis": "policy_capture_readiness_even_without_completion",
        "stop": stop,
        "session_complete": stop is None and len(records) == len(slots),
        "comparison_scope": (
            "descriptive_complete_pilot" if stop is None else "partial_diagnostic_only"
        ),
        "strict_us": STRICT_US,
        "deadline_us": DEADLINE_US,
        "per_arm": per_arm,
        "pairs": paired,
        "paired_capped": {
            "planned_pairs": len(pairs),
            "both_scored_pairs": len(deltas),
            "median_B_minus_A_us": statistics.median(deltas) if deltas else None,
        },
        "paired_visible_capped": {
            "planned_pairs": len(pairs),
            "both_scored_pairs": len(visible_deltas),
            "median_B_minus_A_us": statistics.median(visible_deltas)
            if visible_deltas
            else None,
        },
        "host_overlap": "not_measured",
        "gpu_overlap": "not_measured",
    }


def _unique_pairs(items: list[tuple[str, Any]]) -> dict:
    obj = {}
    for k, v in items:
        _require(k not in obj, "duplicate JSON key")
        obj[k] = v
    return obj


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "ledger", type=Path, help="frozen manifest and offline evidence records JSON"
    )
    p.add_argument(
        "--manifest-sha256",
        required=True,
        help="externally frozen canonical manifest hash",
    )
    args = p.parse_args(argv)
    try:
        obj = json.loads(
            args.ledger.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ContractError("nonfinite JSON")
            ),
        )
        result = score(obj, expected_manifest_sha256=args.manifest_sha256)
    except (OSError, ValueError, TypeError) as exc:
        p.exit(2, f"unscorable ledger: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
