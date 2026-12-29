"""Finite origin-interval and minimum-expansion controls for shadow history."""

from dataclasses import replace
from itertools import permutations

import pytest

from openskydive.duplex import transaction_ast as t
from test_transaction_ast_nested_order import (
    _blocked, _compile, _drop, _insert, _open, _proposed, _repeat, _reorder,
    _revise, _seq, _span,
)


def _insert_tree(source, ref, tree):
    return dict(op="insert_after", scope=ref.wire(), tree=tree, span=_span(source))


def _new(source, epoch, tree):
    return _compile(source, epoch, dict(kind="new", tree=tree, constraints=[]))


def _local(source, epoch, tree, edits):
    return _compile(source, epoch, dict(kind="revise", base=dict(kind="local", tree=tree),
                                        edits=edits, constraints=[]))


def _older_interval_fixture():
    s7 = "Opaque old siblings."
    p7 = _proposed(_new(s7, 7, _seq(s7, "root", _open(s7, "a", "notes"),
                                   _open(s7, "b", "calc"))), ["notes", "calc"])
    s8 = "Opaque newer inserted repeat."
    p8 = _proposed(_revise(s8, 8, p7, [_insert_tree(s8, p7.occurrences[0].ref,
                    _repeat(s8, "r", 3, _open(s8, "c", "files")))]),
                   ["notes", "files", "files", "files", "calc"])
    s9 = "Opaque removal from new repeat."
    return _proposed(_revise(s9, 9, p8, [_drop(s9, p8.occurrences[2].ref)]),
                     ["notes", "files", "files", "calc"])


# Every impossible order among the 24 permutations in which c1 still
# precedes c3, yet at least one strictly older leaf interposes.
_OLDER_INTERPOSE = tuple(order for order in permutations(range(4))
                        if order.index(1) < order.index(2)
                        and any(order.index(1) < order.index(i) < order.index(2)
                                for i in (0, 3)))


@pytest.mark.parametrize("order", _OLDER_INTERPOSE)
def test_older_leaf_cannot_interpose_newer_repeat_instance_after_removed_round(order):
    prior = _older_interval_fixture()
    forged = _reorder(prior, tuple(prior.occurrences[i] for i in order))
    s10 = "Opaque next insertion."
    # Always insert after actual old a, not whatever forged first slot happens to be.
    ref_a = t.ScopeRef(7, "a")
    _blocked(_revise(s10, 10, forged, [_insert_tree(s10, ref_a, _open(s10, "z", "settings"))]))


def test_older_siblings_outside_newer_repeat_and_round_gap_stay_legal():
    prior = _older_interval_fixture()
    assert [o.ref.rounds for o in prior.occurrences[1:3]] == [(("r", 1),), (("r", 3),)]
    s10 = "Opaque next insertion."
    _proposed(_revise(s10, 10, prior, [_insert_tree(s10, t.ScopeRef(7, "a"),
                      _open(s10, "z", "settings"))]),
              ["notes", "settings", "files", "files", "calc"])


def _only_last_nested(outer, inner):
    s7 = "Opaque nested repeat limits."
    p7 = _proposed(_new(s7, 7, _repeat(s7, "o", outer, _repeat(s7, "i", inner,
                      _open(s7, "a", "notes")))), ["notes"] * (outer * inner))
    s8 = "Opaque prune to last."
    return _proposed(_revise(s8, 8, p7, [_drop(s8, o.ref)
                         for o in p7.occurrences[:-1]]), ["notes"])


@pytest.mark.parametrize("round_o,round_i", [(3, 3), (8, 8)])
def test_single_survivor_cannot_claim_nested_round_product_above_limit(round_o, round_i):
    prior = _only_last_nested(2, 2)
    old = prior.occurrences[0]
    new_ref = t.ScopeRef(7, "a", (("o", round_o), ("i", round_i)))
    forged = replace(prior, occurrences=(replace(old, ref=new_ref),),
                     scopes=(t.Scope(new_ref, (new_ref,)),))
    s9 = "Opaque insert after surviving leaf."
    _blocked(_revise(s9, 9, forged, [_insert(s9, new_ref)]))


def test_sum_of_known_leaf_expansions_in_one_repeat_can_already_exceed_limit():
    s7 = "Opaque nested and direct sibling."
    tree = _repeat(s7, "o", 2, _seq(s7, "g",
                   _repeat(s7, "i", 2, _open(s7, "a", "notes")),
                   _open(s7, "b", "calc")))
    p7 = _proposed(_new(s7, 7, tree), ["notes", "notes", "calc"] * 2)
    s8 = "Opaque prune to one a and b."
    p8 = _proposed(_revise(s8, 8, p7, [_drop(s8, p7.occurrences[i].ref)
                       for i in (0, 1, 2, 3)]), ["notes", "calc"])
    # This single observed outer invocation implies >=3 rounds, including
    # >=2 a leaves and one b in each. The two products separately fit 8,
    # but the common Repeat definition already requires >=9 OPENs.
    a, b = p8.occurrences
    ar = t.ScopeRef(7, "a", (("o", 3), ("i", 2)))
    br = t.ScopeRef(7, "b", (("o", 3),))
    forged = replace(p8, occurrences=(replace(a, ref=ar), replace(b, ref=br)),
                     scopes=(t.Scope(ar, (ar,)), t.Scope(br, (br,))))
    s9 = "Opaque later insertion."
    _blocked(_revise(s9, 9, forged, [_insert(s9, ar)]))


def test_nested_exact_product_eight_and_single_sparse_round_eight_stay_legal():
    p8 = _only_last_nested(2, 4)
    assert p8.occurrences[0].ref.rounds == (("o", 2), ("i", 4))
    s9 = "Opaque later insertion."
    _proposed(_revise(s9, 9, p8, [_insert(s9, p8.occurrences[0].ref)]), ["notes", "mail"])
    s7 = "Opaque single repeat at limit."
    p7 = _proposed(_new(s7, 7, _repeat(s7, "r", 8, _open(s7, "a", "notes"))), ["notes"] * 8)
    s8 = "Opaque prune to last."
    p8 = _proposed(_revise(s8, 8, p7, [_drop(s8, o.ref) for o in p7.occurrences[:-1]]), ["notes"])
    assert p8.occurrences[0].ref.rounds == (("r", 8),)
    _proposed(_revise(s9, 9, p8, [_insert(s9, p8.occurrences[0].ref)]), ["notes", "mail"])


def test_same_origin_local_insert_between_repeat_members_is_legal():
    s7 = "Opaque local insert within repeat."
    tree = _repeat(s7, "r", 3, _open(s7, "a", "notes"))
    a1 = t.ScopeRef(7, "a", (("r", 1),))
    p7 = _proposed(_local(s7, 7, tree, [_insert_tree(s7, a1, _open(s7, "z", "mail"))]),
                   ["notes", "mail", "notes", "notes"])
    assert p7.occurrences[1].ref.origin_epoch == 7
    s8 = "Opaque later removal."
    _proposed(_revise(s8, 8, p7, [_drop(s8, p7.occurrences[-1].ref)]),
              ["notes", "mail", "notes"])


def test_newer_origin_insert_between_older_repeat_members_is_legal():
    s7 = "Opaque old repeat."
    p7 = _proposed(_new(s7, 7, _repeat(s7, "r", 3, _open(s7, "a", "notes"))),
                   ["notes", "notes", "notes"])
    s8 = "Opaque new insertion."
    p8 = _proposed(_revise(s8, 8, p7, [_insert(s8, p7.occurrences[0].ref)]),
                   ["notes", "mail", "notes", "notes"])
    s9 = "Opaque later removal."
    _proposed(_revise(s9, 9, p8, [_drop(s9, p7.occurrences[2].ref)]),
              ["notes", "mail", "notes"])


@pytest.mark.parametrize("same_origin", [False, True])
def test_distinct_repeat_definitions_are_not_globally_summed_even_with_large_round_limits(same_origin):
    s7 = "Opaque separate repeat subtrees."
    tree = _repeat(s7, "r", 8, _open(s7, "a", "notes"))
    rrefs = [t.ScopeRef(7, "a", (("r", n),)) for n in range(1, 9)]
    # Separate expansion root in an edit. Each subtree may expand to 8 or
    # 7, respectively, because intervening deletion keeps active OPENs <=8.
    if same_origin:
        p = _proposed(_local(s7, 7, tree,
            [*[_drop(s7, r) for r in rrefs[:-1]],
             _insert_tree(s7, rrefs[-1], _repeat(s7, "s", 7, _open(s7, "b", "calc")))]),
            ["notes"] + ["calc"] * 7)
        s_next, e_next = "Opaque next revision.", 8
    else:
        p7 = _proposed(_new(s7, 7, tree), ["notes"] * 8)
        s8 = "Opaque separate newer repeat."
        p = _proposed(_revise(s8, 8, p7,
             [*[_drop(s8, r) for r in rrefs[:-1]],
              _insert_tree(s8, rrefs[-1], _repeat(s8, "r", 7, _open(s8, "a", "calc")))]),
              ["notes"] + ["calc"] * 7)
        s_next, e_next = "Opaque next revision.", 9
    _proposed(_revise(s_next, e_next, p, [_drop(s_next, p.occurrences[-1].ref)]),
              ["notes"] + ["calc"] * 6)


def test_same_newer_origin_second_external_edit_can_split_first_inserted_repeat():
    s7 = "Opaque old siblings."
    p7 = _proposed(_new(s7, 7, _seq(s7, "root", _open(s7, "a", "notes"),
                                   _open(s7, "b", "calc"))), ["notes", "calc"])
    s8 = "Opaque two edits in one version."
    c1 = t.ScopeRef(8, "c", (("r", 1),))
    p8 = _proposed(_revise(s8, 8, p7, [
        _insert_tree(s8, p7.occurrences[0].ref,
                     _repeat(s8, "r", 3, _open(s8, "c", "files"))),
        _insert_tree(s8, c1, _open(s8, "z", "settings")),
    ]), ["notes", "files", "settings", "files", "files", "calc"])
    assert p8.occurrences[1].ref.origin_epoch == p8.occurrences[2].ref.origin_epoch == 8
    s9 = "Opaque later removal."
    _proposed(_revise(s9, 9, p8, [_drop(s9, t.ScopeRef(8, "c", (("r", 2),)))]),
              ["notes", "files", "settings", "files", "calc"])
