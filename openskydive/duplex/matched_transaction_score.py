"""Offline source-keyed scorer. Generation never imports this module."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import re

from .matched_transaction_shadow import ARMS, APPS, Attempt, TERMINATIONS
from .matched_transaction_replay import ReplayError, verify_source_replay

LABELS = frozenset(("explicit", "ambiguous", "outside", "unresolved_context"))
GOLD_KEYS = frozenset(("episode_id", "turn_id", "source_sha256", "role", "label", "targets", "prior_turn_id",
                       "family", "mother_id", "expected_retained"))
ROLES = frozenset(("target", "prerequisite"))
STATUSES = frozenset(("proposed", "abstain", "clarify", "rejected", "cancelled", "truncated",
                      "unsupported", "error", "input_budget"))


class ScoreError(ValueError):
    pass


def _text(x):
    return type(x) is str and bool(x.strip()) and "\x00" not in x


def _canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class GoldTurn:
    episode_id: str
    turn_id: str
    source_sha256: str
    role: str
    label: str
    targets: tuple[str, ...]
    prior_turn_id: str | None
    family: str
    mother_id: str
    # One-based (ordinal in independently labelled prior plan,
    # ordinal in independently labelled current plan). Null = not scored;
    # empty = explicitly no retained prior occurrence.
    expected_retained: tuple[tuple[int, int], ...] | None

    @property
    def key(self):
        return self.episode_id, self.turn_id


def gold_turn(row):
    if type(row) is not dict or set(row) != GOLD_KEYS:
        raise ScoreError("bad separate adjudicated gold schema")
    if (not all(_text(row[k]) for k in ("episode_id", "turn_id", "family", "mother_id"))
            or type(row["source_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]) is None
            or type(row["label"]) is not str or row["label"] not in LABELS
            or type(row["role"]) is not str or row["role"] not in ROLES
            or (row["prior_turn_id"] is not None and not _text(row["prior_turn_id"]))
            or row["prior_turn_id"] == row["turn_id"] or type(row["targets"]) is not list
            or any(type(x) is not str or x not in APPS for x in row["targets"])):
        raise ScoreError("invalid gold metadata/targets")
    targets = tuple(row["targets"])
    if row["label"] == "explicit":
        if not 1 <= len(targets) <= 8:
            raise ScoreError("explicit target gold must contain 1..8 ordered opens")
    elif targets:
        raise ScoreError("nonexplicit cannot carry a target list")
    retained = row["expected_retained"]
    if retained is not None:
        if (row["label"] != "explicit" or row["prior_turn_id"] is None or type(retained) is not list
                or any(type(x) is not list or len(x) != 2 or type(x[0]) is not int or type(x[1]) is not int
                       or not 1 <= x[0] <= 8 or not 1 <= x[1] <= len(targets) for x in retained)):
            raise ScoreError("invalid independent retained-occurrence annotation")
        retained = tuple(tuple(x) for x in retained)
        if (len({x[0] for x in retained}) != len(retained)
                or len({x[1] for x in retained}) != len(retained)
                or retained != tuple(sorted(retained))
                or [x[1] for x in retained] != sorted(x[1] for x in retained)):
            raise ScoreError("nonunique/nonmonotonic retained ordinals")
    return GoldTurn(**{**row, "targets": targets, "expected_retained": retained})


def _attempt_record(value):
    row = value.wire() if type(value) is Attempt else value
    needed = {"arm", "episode_id", "turn_id", "source_sha256", "prompt", "prompt_sha256",
              "prompt_tokens", "model_called", "termination", "generated_tokens", "raw",
              "raw_sha256", "sealed", "sealed_sha256", "pre_gate", "native_status",
              "native_candidate_targets", "status", "reason", "targets", "plan_sha256",
              "ast_occurrences", "ast_scopes", "ast_edits", "ast_constraints",
              "prompt_ready_ms", "decode_start_ms", "decode_end_ms", "elapsed_ms", "commit_authorized",
              "current_check_total", "cancel_check_index", "transport_cancel_checks"}
    if (type(row) is not dict or set(row) != needed or row["arm"] not in ARMS
            or row["commit_authorized"] is not False or not _text(row["episode_id"])
            or not _text(row["turn_id"]) or type(row["model_called"]) is not bool
            or type(row["status"]) is not str or row["status"] not in STATUSES or type(row["pre_gate"]) is not str
            or type(row["source_sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]) is None
            or type(row["targets"]) is not list
            or any(type(x) is not str or x not in APPS for x in row["targets"])
            or type(row["native_candidate_targets"]) is not list
            or any(type(x) is not str or x not in APPS for x in row["native_candidate_targets"])
            or any(type(row[k]) is not list for k in ("ast_occurrences", "ast_scopes", "ast_edits", "ast_constraints"))):
        raise ScoreError("bad attempt schema")
    for field in ("prompt", "raw", "sealed"):
        value, digest = row[field], row[field + "_sha256"]
        if value is None:
            if digest is not None:
                raise ScoreError("orphan attempt content hash")
        else:
            try:
                actual = hashlib.sha256(value.encode("utf-8")).hexdigest() if type(value) is str else None
            except UnicodeError:
                raise ScoreError("invalid attempt content unicode") from None
            if actual is None or digest != actual:
                raise ScoreError("attempt content hash mismatch")
    checks, first, transport_checks = row["current_check_total"], row["cancel_check_index"], row["transport_cancel_checks"]
    if (type(checks) is not int or checks < 1 or type(transport_checks) is not int
            or not 0 <= transport_checks <= checks
            or (first is not None and (type(first) is not int or not 1 <= first <= checks or row["status"] != "cancelled"))
            or (not row["model_called"] and transport_checks != 0)):
        raise ScoreError("invalid recorded cancellation check boundary")
    tokens, raw, ending = row["generated_tokens"], row["raw"], row["termination"]
    if row["prompt"] is None and row["prompt_tokens"] is not None:
        raise ScoreError("token count without rendered prompt")
    if row["prompt_tokens"] is not None and (type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1):
        raise ScoreError("invalid recorded prompt tokens")
    if row["model_called"] and (not _text(row["prompt"]) or row["prompt_tokens"] is None):
        raise ScoreError("model call lacks actual prompt/token evidence")
    if ending is not None:
        if (not row["model_called"] or type(ending) is not str or ending not in TERMINATIONS
                or type(raw) is not str or type(tokens) is not int or tokens < 0 or (tokens == 0 and raw)):
            raise ScoreError("invalid captured transport evidence")
    elif raw is not None or tokens is not None or row["model_called"] and row["status"] not in ("error", "cancelled"):
        raise ScoreError("missing captured transport output")
    if row["sealed"] is not None and (row["arm"] != "ast" or ending != "eos"):
        raise ScoreError("unexpected host seal without complete AST transport")
    if row["native_candidate_targets"] and (row["arm"] != "ledger" or row["native_status"] != "ready"):
        raise ScoreError("mislabelled native diagnostic candidate")
    times = [row[k] for k in ("prompt_ready_ms", "decode_start_ms", "decode_end_ms", "elapsed_ms")]
    actual_times = [x for x in times if x is not None]
    if (times[-1] is None or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in actual_times)
            or actual_times != sorted(actual_times)
            or (row["model_called"] and any(x is None for x in times))
            or (not row["model_called"] and (times[1] is not None or times[2] is not None))):
        raise ScoreError("invalid host attempt timing evidence")
    if row["model_called"] and row["status"] == "abstain" and row["raw"] is None:
        raise ScoreError("model abstention without raw transport")
    if row["status"] == "proposed":
        if (not 1 <= len(row["targets"]) <= 8 or type(row["plan_sha256"]) is not str
                or re.fullmatch(r"[0-9a-f]{64}", row["plan_sha256"]) is None or not row["model_called"]):
            raise ScoreError("incomplete proposed result")
        if row["termination"] != "eos" or not _text(row["raw"]) or row["generated_tokens"] <= 0:
            raise ScoreError("proposed without natural EOS and actual raw evidence")
    elif (row["targets"] or row["plan_sha256"] is not None or row["ast_occurrences"]
          or row["ast_scopes"] or row["ast_edits"] or row["ast_constraints"]):
        raise ScoreError("blocked attempt contains active plan")
    if row["arm"] == "ast" and row["status"] == "proposed":
        if (len(row["ast_occurrences"]) != len(row["targets"])
                or any(type(o) is not dict or set(o) != {"ref", "app", "origin_source_sha256", "span"}
                       or o["app"] != target for o, target in zip(row["ast_occurrences"], row["targets"]))
                or not _text(row["sealed_sha256"])):
            raise ScoreError("missing AST occurrence evidence")
    elif row["arm"] != "ast" and (row["ast_occurrences"] or row["ast_scopes"]
                                  or row["ast_edits"] or row["ast_constraints"]):
        raise ScoreError("non-AST arm fabricated AST evidence")
    return row


def _exact(row, gold):
    return row["status"] == "proposed" and tuple(row["targets"]) == gold.targets and gold.label == "explicit"


def _model_abstained(row):
    if not row["model_called"] or row["status"] not in ("clarify", "abstain"):
        return False
    if row["arm"] == "flat":
        return row["status"] == "abstain" and row["raw"].strip() == "-"
    if row["arm"] == "ledger":
        return row["native_status"] in ("abstain", "stop")
    if row["sealed"] is None:
        return False
    return json.loads(row["sealed"]).get("status") == "clarify"


def _retained(row, prior_row):
    current = [_canon(x["ref"]) for x in row["ast_occurrences"]]
    prior = [_canon(x["ref"]) for x in prior_row["ast_occurrences"]]
    if len(set(current)) != len(current) or len(set(prior)) != len(prior):
        raise ScoreError("nonunique stable AST ref")
    current_pos = {ref: i for i, ref in enumerate(current, 1)}
    return tuple((i, current_pos[ref]) for i, ref in enumerate(prior, 1) if ref in current_pos)


def validate_external_design(explicit):
    """External family and actual linked explicit rows must be exactly the same set."""
    family = {g.key for g in explicit if g.family == "external_revision"}
    linked = {g.key for g in explicit if g.prior_turn_id is not None}
    if family != linked or any(g.expected_retained is None for g in explicit if g.key in family):
        raise ScoreError("external family/link mismatch or missing independent retention annotation")


def _pilot_design(targets, source_count=None):
    if len(targets) != 48:
        return False
    if len({g.mother_id for g in targets}) != 48:
        raise ScoreError("48 target pilot not 48 distinct mothers")
    if source_count is not None and (type(source_count) is not int or not 48 <= source_count <= 72):
        raise ScoreError("pilot exceeds frozen total source/prerequisite budget")
    explicit = [g for g in targets if g.label == "explicit"]
    validate_external_design(explicit)
    if (Counter(g.family for g in explicit) != {"local_revision": 6, "repeat_occurrence": 6,
                                               "long_order": 6, "external_revision": 6}
            or Counter(g.label for g in targets if g.label != "explicit") != {
                "ambiguous": 8, "outside": 8, "unresolved_context": 8}):
        raise ScoreError("48-target pre-registered pilot stratum mismatch")
    return True

def _validate_gold_source(gold, pairing):
    source = {(t.episode_id, t.turn_id): t for t in pairing.sources}
    if set(source) != set(gold):
        raise ScoreError("adjudication does not match frozen source manifest")
    index = {(t.episode_id, t.turn_id): i for i, t in enumerate(pairing.sources)}
    previous = {}
    for turn in pairing.sources:
        key = turn.episode_id, turn.turn_id
        g = gold[key]
        if g.source_sha256 != turn.identity.source_sha256:
            raise ScoreError("gold/source exact text hash mismatch")
        link = turn.link
        claimed = None if link is None else source.get((turn.episode_id, link.previous_turn_id))
        earlier_claim = (claimed if claimed is not None and
                         index[(claimed.episode_id, claimed.turn_id)] < index[key] else None)
        expected_prior_id = earlier_claim.turn_id if earlier_claim is not None else None
        if g.prior_turn_id != expected_prior_id:
            raise ScoreError("gold predecessor differs from genuine frozen caller link")
        if g.label == "explicit" and (g.family == "external_revision" or link is not None):
            old = previous.get(turn.episode_id)
            if (link is None or old is None or claimed != old or old.caller_id != link.predecessor_caller_id
                    or old.session_id != link.predecessor_session_id or old.epoch != link.predecessor_epoch
                    or old.caller_id != turn.caller_id or old.session_id != turn.session_id
                    or turn.epoch != old.epoch + 1 or not link.submitted_at < link.invalidated_at < link.observed_at
                    or not link.complete or link.receipt_policy != "all_pending"):
                raise ScoreError("explicit linked gold lacks matching genuine prior caller facts")
        previous[turn.episode_id] = turn


def score(attempts, adjudicated, *, pairing, expected_source_manifest_sha256,
          expected_schedule_sha256, expected_attempt_manifest_sha256, limits, renderer, registered_pilot=True):
    """All source keys/arms must be complete. No generation, model or dataset access.

    This returns aggregate counts only. No raw content or individual gold is
    published by the scorer. Correct nonexplicit abstention and non-proposal
    are kept distinct, so an invalid generation isn't credited as linguistic
    understanding.
    """
    # Source-only replay occurs first; adjudication has no way to influence
    # generation, rendering, host seal, previous state or replay decisions.
    if type(registered_pilot) is not bool:
        raise ScoreError("invalid evaluation mode")
    actual_rows = [_attempt_record(value) for value in attempts]
    try:
        replayed_rows = verify_source_replay(
            pairing, actual_rows, expected_source_manifest_sha256=expected_source_manifest_sha256,
            expected_schedule_sha256=expected_schedule_sha256,
            expected_attempt_manifest_sha256=expected_attempt_manifest_sha256, limits=limits, renderer=renderer)
    except (ReplayError, ValueError, TypeError, AttributeError, KeyError) as exc:
        raise ScoreError("offline source replay rejected: " + str(exc)) from None
    gold = {}
    for raw in adjudicated:
        g = gold_turn(raw)
        if g.key in gold:
            raise ScoreError("duplicate gold key")
        gold[g.key] = g
    if not gold:
        raise ScoreError("empty adjudication")
    _validate_gold_source(gold, pairing)
    for g in gold.values():
        if g.prior_turn_id is not None:
            parent = gold.get((g.episode_id, g.prior_turn_id))
            if parent is None:
                raise ScoreError("linked answer prior label absent")
            if g.expected_retained is not None:
                if parent.label != "explicit" or any(i > len(parent.targets) or parent.targets[i - 1] != g.targets[j - 1]
                                                      for i, j in g.expected_retained):
                    raise ScoreError("retained annotation inconsistent with independently labelled targets")
    # Adjudication cannot define a cyclic predecessor chain.
    for g in gold.values():
        seen, p = set(), g
        while p.prior_turn_id is not None:
            if p.key in seen:
                raise ScoreError("cyclic gold predecessor chain")
            seen.add(p.key)
            p = gold[(p.episode_id, p.prior_turn_id)]
    rows = {}
    for row in replayed_rows:
        key = (row["arm"], row["episode_id"], row["turn_id"])
        if key in rows or key[1:] not in gold:
            raise ScoreError("unexpected/duplicate attempt")
        rows[key] = row
    if set(rows) != {(a, *k) for a in ARMS for k in gold}:
        raise ScoreError("incomplete paired attempt matrix")
    targets = [g for g in gold.values() if g.role == "target"]
    if not targets:
        raise ScoreError("no predefined target turns")
    if registered_pilot and len(targets) != 48:
        raise ScoreError("registered pilot requires all 48 target denominators")
    eligible = _pilot_design(targets, len(gold)) if registered_pilot else False
    # The same key must be the same exact source in all arms. A source hash
    # mismatch is a stopped experiment, not merely a model miss.
    for k in gold:
        if {rows[(arm, *k)]["source_sha256"] for arm in ARMS} != {gold[k].source_sha256}:
            raise ScoreError("paired source hash mismatch")

    count_by_arm, outcomes, current_outcomes = {}, {}, {}

    def joint(arm, g):
        while True:
            if not _exact(rows[(arm, *g.key)], g):
                return False
            if g.prior_turn_id is None:
                return True
            g = gold[(g.episode_id, g.prior_turn_id)]
    for arm in ARMS:
        outcome = Counter()
        statuses, label_status, family_exact = Counter(), Counter(), Counter()
        wrong_mothers = set()
        for g in targets:
            row = rows[(arm, *g.key)]
            exact = _exact(row, g)
            ready = row["status"] == "proposed"
            nonexplicit = g.label != "explicit"
            semantic_abstain = _model_abstained(row)
            joint_exact = joint(arm, g)
            wrong = ready and not exact
            current_outcomes[(arm, g.key)] = exact
            outcomes[(arm, g.key)] = joint_exact
            statuses[row["status"]] += 1
            label_status[(g.label, row["status"])] += 1
            family_exact[(g.family, "total")] += 1
            family_exact[(g.family, "exact")] += int(exact)
            outcome["target_turns"] += 1
            outcome["explicit_turns"] += int(not nonexplicit)
            outcome["nonexplicit_turns"] += int(nonexplicit)
            outcome["current_exact"] += int(exact)
            outcome["episode_exact"] += int(joint_exact)
            outcome["explicit_semantic_miss"] += int(not nonexplicit and not exact)
            outcome["explicit_episode_miss"] += int(not nonexplicit and not joint_exact)
            outcome["wrong_ready"] += int(wrong)
            outcome["wrong_explicit_ready"] += int(wrong and not nonexplicit)
            outcome["wrong_nonexplicit_ready"] += int(wrong and nonexplicit)
            outcome["nonexplicit_no_proposal"] += int(nonexplicit and not ready)
            outcome["nonexplicit_model_clarify_or_abstain"] += int(nonexplicit and semantic_abstain)
            outcome["nonexplicit_no_model_call"] += int(nonexplicit and not row["model_called"])
            outcome["nonexplicit_common_gate_no_call"] += int(nonexplicit and not row["model_called"]
                                                                and row["pre_gate"] not in ("unlinked", "verified_synthetic_pending"))
            outcome["model_calls"] += int(row["model_called"])
            if wrong:
                wrong_mothers.add(g.mother_id)
            if arm == "ledger":
                outcome["native_no_decode"] += int(not row["model_called"])
                outcome["native_admitted"] += int(row["model_called"])
                outcome["native_ready"] += int(row["native_status"] == "ready")
                native = tuple(row["native_candidate_targets"])
                outcome["native_candidate_wrong"] += int(bool(native) and (nonexplicit or native != g.targets))
                outcome["native_candidate_blocked"] += int(bool(native) and not ready)
            if g.prior_turn_id is not None and not nonexplicit:
                old_key = (g.episode_id, g.prior_turn_id)
                prior_gold = gold[old_key]
                prior_row = rows[(arm, *old_key)]
                prior_exact = joint(arm, prior_gold)
                outcome["linked_explicit"] += 1
                outcome["linked_prior_exact"] += int(prior_exact)
                outcome["linked_joint_exact"] += int(prior_exact and exact)
                outcome["linked_current_only_exact"] += int(exact and not prior_exact)
                outcome["linked_prior_failed"] += int(not prior_exact)
                if g.expected_retained is not None:
                    outcome["retention_annotated"] += 1
                    if arm != "ast":
                        outcome["retention_not_represented"] += 1
                    else:
                        outcome["retention_exact"] += int(prior_exact and exact and
                                                          _retained(row, prior_row) == g.expected_retained)
        outcome["wrong_ready_mothers"] = len(wrong_mothers)
        count_by_arm[arm] = {"counts": dict(outcome), "statuses": dict(statuses),
                            "label_status": {f"{a}/{b}": c for (a, b), c in sorted(label_status.items())},
                            "family": {f"{a}/{b}": c for (a, b), c in sorted(family_exact.items())}}

    explicit = [g for g in targets if g.label == "explicit"]
    def paired_counts(metric):
        wins = sum(metric[("ast", g.key)] and not metric[("flat", g.key)] for g in explicit)
        losses = sum(metric[("flat", g.key)] and not metric[("ast", g.key)] for g in explicit)
        return {"explicit": len(explicit), "ast_wins": wins, "flat_wins": losses,
                "ties": len(explicit) - wins - losses, "net_ast": wins - losses}
    paired = paired_counts(outcomes)
    paired_current = paired_counts(current_outcomes)
    b = count_by_arm["ast"]["counts"]
    explicit_families = Counter(g.family for g in explicit)
    nonexplicit_labels = Counter(g.label for g in targets if g.label != "explicit")

    numeric_gate = None if not eligible else {
        "b_explicit_episode_exact_at_least_12": b.get("episode_exact", 0) >= 12,
        "b_net_wins_at_least_3": paired["net_ast"] >= 3,
        "b_joint_external_at_least_3": b.get("linked_joint_exact", 0) >= 3,
        "b_zero_wrong_nonexplicit_ready": b.get("wrong_nonexplicit_ready", 0) == 0,
        "b_at_most_two_wrong_explicit_ready": b.get("wrong_explicit_ready", 0) <= 2,
    }
    return {"target_turns": len(targets), "prerequisite_turns": len(gold) - len(targets),
            "mother_count": len({g.mother_id for g in targets}), "arms": count_by_arm,
            "explicit_family_counts": dict(explicit_families), "nonexplicit_label_counts": dict(nonexplicit_labels),
            "paired_primary_joint_episode": paired, "paired_current_only": paired_current,
            "numeric_exploratory_gate": numeric_gate,
            "independent_structural_gate_required_separately": True,
            "registered_pilot": registered_pilot, "source_replay_verified": True,
            "real_execution_or_safety_evidence": False}
