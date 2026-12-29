"""Opaque independent regressions for nested Repeat order in shadow history."""

from dataclasses import replace
import hashlib
import json

import pytest

from openskydive.duplex import transaction_ast as t


def _identity(source, epoch):
    return t.RequestIdentity("fixture", "session", epoch, hashlib.sha256(source.encode()).hexdigest())


def _span(source):
    return dict(start=0, end=len(source), text=source)


def _open(source, node, app):
    return dict(kind="open", id=node, app=app, span=_span(source))


def _seq(source, node, *items):
    return dict(kind="seq", id=node, items=list(items), span=_span(source))


def _repeat(source, node, count, body):
    return dict(kind="repeat", id=node, rounds=count, body=body, span=_span(source))


def _compile(source, epoch, program, history=None):
    ident = _identity(source, epoch)
    envelope = dict(schema=t.SCHEMA, identity=ident.wire(), status="proposal",
                    program=program, unresolved=[])
    return t.compile_shadow(source, json.dumps(envelope), identity=ident,
                            current=lambda: t.CurrentStamp(ident), predecessor=history)


def _history(plan):
    ident = plan.identity
    digest = plan.plan_sha256
    receipts = tuple(t.Receipt(o.ref, ident.caller_id, ident.session_id, ident.epoch, digest, "pending")
                     for o in plan.occurrences)
    return t.TrustedPredecessor(plan, digest, True, receipts, 1, 2, 3)


def _drop(source, ref):
    return dict(op="drop", scope=ref.wire(), span=_span(source))


def _insert(source, ref):
    # Intentionally reuse the leaf node name across versions, not within a tree.
    return dict(op="insert_after", scope=ref.wire(),
                tree=_open(source, "a", "mail"), span=_span(source))


def _revise(source, epoch, prior, edits):
    h = _history(prior)
    return _compile(source, epoch, dict(kind="revise",
                    base=dict(kind="predecessor", plan_sha256=h.plan_sha256),
                    edits=edits, constraints=[]), h)


def _apps(plan):
    return [o.app for o in plan.occurrences] if plan is not None else None


def _proposed(result, expected):
    assert result.status == "proposed", result.reason
    assert _apps(result.plan) == expected
    assert not result.commit_authorized and not result.plan.commit_authorized
    return result.plan


def _blocked(result):
    assert result.status == "clarify", (result.status, _apps(result.plan))
    assert result.plan is None and not result.commit_authorized


def _reorder(plan, members):
    # Simulate a digest-consistent flat history, not authentication tampering.
    position = {o.ref: i for i, o in enumerate(members)}
    return replace(plan, occurrences=tuple(members), scopes=tuple(
        replace(scope, members=tuple(sorted(scope.members, key=position.__getitem__)))
        for scope in plan.scopes))


def _public_control(case):
    source = "Opaque nested repeat fixture."
    a = _open(source, "a", "notes")
    b = _open(source, "b", "calc")
    if case == "two_invocations":
        tree = _repeat(source, "outer", 2, _repeat(source, "inner", 2, _seq(source, "g", a, b)))
        delete_positions = (2, 3, 4, 5)
        expected = ["notes", "calc"] * 4
    else:
        tree = _repeat(source, "outer", 2, _seq(source, "g", _repeat(source, "inner", 2, a), b))
        delete_positions = (1, 3)
        expected = ["notes", "notes", "calc"] * 2
    p7 = _proposed(_compile(source, 7, dict(kind="new", tree=tree, constraints=[])), expected)
    s8 = "Opaque partial removal."
    p8 = _proposed(_revise(s8, 8, p7, [_drop(s8, p7.occurrences[i].ref)
                                     for i in delete_positions]), ["notes", "calc", "notes", "calc"])
    return p8


@pytest.mark.parametrize("case", ["two_invocations", "nested_vs_leaf"])
def test_digest_consistent_reversal_after_different_nested_round_deletions_fails_closed(case):
    prior = _public_control(case)
    o = prior.occurrences
    forged = _reorder(prior, (*o[:2], o[3], o[2]))
    s9 = "Opaque following insertion."
    result = _revise(s9, 9, forged, [_insert(s9, o[0].ref)])
    _blocked(result)


@pytest.mark.parametrize("case", ["two_invocations", "nested_vs_leaf"])
def test_genuine_partial_nested_survivors_and_cross_epoch_reuse_remain_legal(case):
    prior = _public_control(case)
    s9 = "Opaque following insertion."
    p9 = _proposed(_revise(s9, 9, prior, [_insert(s9, prior.occurrences[0].ref)]),
                  ["notes", "mail", "calc", "notes", "calc"])
    # The new Origin's leaf can be placed inside the old body. It does not
    # become a member of the old Repeat definition.
    assert p9.occurrences[1].ref == t.ScopeRef(9, "a")
    s10 = "Opaque next deletion."
    _proposed(_revise(s10, 10, p9, [_drop(s10, prior.occurrences[1].ref)]),
              ["notes", "mail", "notes", "calc"])


def _partial_block_control():
    source = "Opaque uneven surviving nested blocks."
    tree = _repeat(source, "outer", 2, _seq(source, "g",
                    _repeat(source, "inner", 3, _open(source, "a", "notes")),
                    _open(source, "b", "calc")))
    p7 = _proposed(_compile(source, 7, dict(kind="new", tree=tree, constraints=[])),
                   ["notes", "notes", "notes", "calc"] * 2)
    s8 = "Opaque different rounds survive."
    p8 = _proposed(_revise(s8, 8, p7, [_drop(s8, p7.occurrences[i].ref) for i in (1, 4, 6)]),
                   ["notes", "notes", "calc", "notes", "calc"])
    return p8


def test_same_inner_block_cannot_straddle_same_origin_outside_leaf_after_scope_pruning():
    prior = _partial_block_control()
    o = prior.occurrences
    forged = _reorder(prior, (o[0], o[2], o[1], *o[3:]))
    s9 = "Opaque following insertion."
    _blocked(_revise(s9, 9, forged, [_insert(s9, o[0].ref)]))


def test_other_origin_insert_can_interpose_between_retained_members_of_one_block():
    prior = _partial_block_control()
    s9 = "Opaque insertion within surviving inner block."
    p9 = _proposed(_revise(s9, 9, prior, [_insert(s9, prior.occurrences[0].ref)]),
                   ["notes", "mail", "notes", "calc", "notes", "calc"])
    s10 = "Opaque next deletion."
    _proposed(_revise(s10, 10, p9, [_drop(s10, prior.occurrences[2].ref)]),
              ["notes", "mail", "notes", "notes", "calc"])


def test_distinct_nested_repeat_definitions_have_independent_orders():
    source = "Opaque independent nested definitions."
    tree = _repeat(source, "outer", 2, _seq(source, "g",
                    _repeat(source, "left", 2, _open(source, "a", "notes")),
                    _repeat(source, "right", 2, _open(source, "b", "calc"))))
    p7 = _proposed(_compile(source, 7, dict(kind="new", tree=tree, constraints=[])),
                   ["notes", "notes", "calc", "calc"] * 2)
    s8 = "Opaque uneven subtree survivors."
    p8 = _proposed(_revise(s8, 8, p7, [_drop(s8, p7.occurrences[i].ref) for i in (0, 3, 5, 6)]),
                   ["notes", "calc", "notes", "calc"])
    s9 = "Opaque following insertion."
    _proposed(_revise(s9, 9, p8, [_insert(s9, p8.occurrences[1].ref)]),
              ["notes", "calc", "mail", "notes", "calc"])
