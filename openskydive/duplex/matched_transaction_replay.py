"""Offline source-only evidence replay; never receives adjudication or a model.

A replay demonstrates consistency with the frozen source/record and runner,
not external signature, physical timestamps, or that a model truly emitted
the originally captured bytes. Independent acquisition freezes those bytes.
"""
from __future__ import annotations

import hashlib
import json
import re

from .matched_transaction_schedule import Pairing, pair_source_only
from .matched_transaction_shadow import ARMS, ArmRunner, Generation, Limits
from . import transaction_ast as ast


class ReplayError(ValueError):
    pass


def _sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def attempt_manifest_sha256(rows):
    """Canonical ordered attempt records, frozen outside the answer evaluator."""
    return _sha([x.wire() if hasattr(x, "wire") else x for x in rows])


def _sha_format(x):
    return type(x) is str and re.fullmatch(r"[0-9a-f]{64}", x) is not None


class _ReplayBackend:
    """Independent renderer/token counter, with captured raw transport only."""

    def __init__(self, row, renderer, limits):
        self.row, self.renderer, self.limits = row, renderer, limits
        self.bad = None
        self.generated = False

    def fail(self, reason):
        self.bad = reason
        raise ReplayError(reason)

    def render(self, messages):
        # A recorded environmental render failure has no prompt evidence and
        # cannot yield a proposed plan. Its cause is not proven by replay.
        if self.row["prompt"] is None and self.row["status"] in ("error", "cancelled") and not self.row["model_called"]:
            raise RuntimeError("recorded render failure; no prompt")
        try:
            actual = self.renderer.render(messages)
        except Exception:
            self.fail("independent renderer failed")
        if actual != self.row["prompt"]:
            self.fail("rendered prompt differs from frozen source and arm history")
        return actual

    def count(self, prompt):
        if self.row["prompt_tokens"] is None and self.row["status"] in ("error", "cancelled") and not self.row["model_called"]:
            # Environmental count failure is a recorded technical miss, not
            # an authenticated tokenizer result. Its rendered prompt is checked.
            raise RuntimeError("recorded count failure; no token count")
        try:
            n = self.renderer.count(prompt)
        except Exception:
            self.fail("independent tokenizer failed")
        if type(n) is not int or n != self.row["prompt_tokens"]:
            self.fail("prompt token count differs from frozen tokenizer")
        return n

    def generate(self, prompt, limit, cancelled):
        if (self.generated or not self.row["model_called"] or prompt != self.row["prompt"]
                or limit != self.limits.max_new_tokens):
            self.fail("unexpected replay transport invocation")
        self.generated = True
        for _ in range(self.row["transport_cancel_checks"]):
            cancelled()
        if self.row["termination"] is None:
            # No valid captured generation; technical backend miss only.
            raise RuntimeError("recorded transport failed without complete metadata")
        return Generation(self.row["raw"], self.row["generated_tokens"], self.row["termination"])


_REPLAY_FIELDS = (
    "arm", "episode_id", "turn_id", "source_sha256", "prompt", "prompt_sha256",
    "prompt_tokens", "model_called", "termination", "generated_tokens", "raw",
    "raw_sha256", "sealed", "sealed_sha256", "pre_gate", "native_status",
    "native_candidate_targets", "status", "targets", "plan_sha256", "ast_occurrences",
    "ast_scopes", "ast_edits", "ast_constraints", "current_check_total",
    "cancel_check_index", "transport_cancel_checks", "commit_authorized",
)


def verify_source_replay(pairing, rows, *, expected_source_manifest_sha256,
                         expected_schedule_sha256, expected_attempt_manifest_sha256,
                         limits, renderer):
    """Verify the entire acquired order against externally frozen digests.

    The caller supplies a renderer/count object using the pinned tokenizer
    (fake in CPU controls); no generation method is ever called on that object.
    Records must already have passed strict wire schema validation. Return
    replayed source-only records. Adjudication is not an argument.
    """
    if (type(pairing) is not Pairing or type(limits) is not Limits
            or not all(_sha_format(x) for x in (expected_source_manifest_sha256,
                                                expected_schedule_sha256,
                                                expected_attempt_manifest_sha256))
            or not callable(getattr(renderer, "render", None))
            or not callable(getattr(renderer, "count", None))):
        raise ReplayError("missing frozen source/attempt provenance or independent renderer")
    expected = pair_source_only((turn.wire() for turn in pairing.sources), seed=pairing.seed)
    if (expected != pairing or expected.source_manifest_sha256 != expected_source_manifest_sha256
            or expected.schedule_sha256 != expected_schedule_sha256
            or attempt_manifest_sha256(rows) != expected_attempt_manifest_sha256):
        raise ReplayError("frozen source, schedule or acquired attempt manifest mismatch")
    if len(rows) != len(pairing.entries):
        raise ReplayError("incomplete attempt replay matrix")
    runners = {arm: ArmRunner(arm, limits) for arm in ARMS}
    replayed = []
    for entry, row in zip(pairing.entries, rows):
        if any(row[k] != value for k, value in entry.key().items()):
            raise ReplayError("attempt identity/source or frozen execution order mismatch")
        if row["prompt_tokens"] is not None and row["prompt_tokens"] > limits.max_prompt_tokens and row["model_called"]:
            raise ReplayError("attempt exceeded frozen prompt budget")
        if row["generated_tokens"] is not None and row["generated_tokens"] > limits.max_new_tokens:
            raise ReplayError("attempt exceeded frozen generation budget")
        if row["transport_cancel_checks"] > limits.max_new_tokens + 16:
            raise ReplayError("unbounded recorded callback trace")
        calls = 0

        def stamp():
            nonlocal calls
            calls += 1
            return ast.CurrentStamp(entry.turn.identity, calls == row["cancel_check_index"])

        backend = _ReplayBackend(row, renderer, limits)
        actual = runners[entry.arm].run(backend, entry.turn, current=stamp).wire()
        if backend.bad is not None:
            raise ReplayError(backend.bad)
        if any(actual[k] != row[k] for k in _REPLAY_FIELDS):
            raise ReplayError("captured raw/source seal or canonical shadow decision does not replay")
        # For complete captured EOS, reason too must match. Technical
        # environmental failure causes cannot be authenticated retrospectively
        # from a record with no actual transport output.
        if row["termination"] == "eos" and actual["reason"] != row["reason"]:
            raise ReplayError("complete transport decision reason differs on replay")
        replayed.append(actual)
    return tuple(replayed)
