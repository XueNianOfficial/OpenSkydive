"""Independent reference/property and adversarial tests; no language model or desktop."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import random

import pytest
from openskydive.duplex import transaction_ast as t

VALID_PROPERTY_CASES = 240
SEQ_METAMORPHIC_CASES = 64
MALFORMED_REPETITIONS = 12
APPS = sorted(t.APPS)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def identity(source, epoch=1, caller="fixture_caller", session="fixture_session"):
    return t.RequestIdentity(caller, session, epoch, sha(source))


def span(source):
    return {"start": 0, "end": len(source), "text": source}


def op(key, app, source):
    return {"kind": "open", "id": key, "span": span(source), "app": app}


def seq(key, items, source):
    return {"kind": "seq", "id": key, "span": span(source), "items": list(items)}


def repeat(key, rounds, body, source):
    return {"kind": "repeat", "id": key, "span": span(source), "rounds": rounds, "body": body}


def ref(epoch, key, *rounds):
    return {"origin_epoch": epoch, "node_id": key,
            "rounds": [{"repeat_id": k, "round": n} for k, n in rounds]}


def program(tree, constraints=()):
    return {"kind": "new", "tree": tree, "constraints": list(constraints)}


def revise(tree, edits, constraints=()):
    return {"kind": "revise", "base": {"kind": "local", "tree": tree},
            "edits": edits, "constraints": list(constraints)}


def envelope(prog, ident):
    return {"schema": t.SCHEMA, "identity": ident.wire(), "status": "proposal",
            "program": prog, "unresolved": []}


def compile_program(prog, source, ident=None, current=None, history=None):
    ident = ident or identity(source)
    current = current or (lambda: t.CurrentStamp(ident))
    return t.compile_shadow(source, json.dumps(envelope(prog, ident), ensure_ascii=False),
                            identity=ident, current=current, predecessor=history)


def proposed(result, expected):
    assert result.status == "proposed", result.reason
    assert result.plan is not None and not result.commit_authorized and not result.plan.commit_authorized
    plan = result.plan
    assert [o.app for o in plan.occurrences] == list(expected)
    refs = [o.ref for o in plan.occurrences]
    assert len(refs) == len(set(refs))
    scopes = {s.ref: s.members for s in plan.scopes}
    assert len(scopes) == len(plan.scopes)
    for leaf in refs:
        assert scopes[leaf] == (leaf,)
    for members in scopes.values():
        a = refs.index(members[0])
        assert tuple(refs[a:a + len(members)]) == members
    return plan


def blocked(result, status=None):
    assert result.status in {"rejected", "clarify", "cancelled"}
    if status is not None:
        assert result.status == status, result.reason
    assert result.plan is None and not result.commit_authorized


class ReferenceFactory:
    """Build a tree plus an independent ordered list using direct list operations."""
    def __init__(self, rng, source):
        self.rng = rng
        self.source = source
        self.counter = 0

    def key(self):
        self.counter += 1
        return "n" + str(self.counter)

    def tree(self, length, depth=1):
        if length == 1:
            app = self.rng.choice(APPS)
            return op(self.key(), app, self.source), [app]
        if depth >= 4:
            items, expected = [], []
            for _ in range(length):
                app = self.rng.choice(APPS)
                items.append(op(self.key(), app, self.source))
                expected.append(app)
            return seq(self.key(), items, self.source), expected
        divisors = [v for v in range(2, length + 1) if length % v == 0]
        if divisors and self.rng.random() < 0.58:
            n = self.rng.choice(divisors)
            child, expected = self.tree(length // n, depth + 1)
            expanded = []
            for _ in range(n):
                expanded.extend(expected)
            return repeat(self.key(), n, child, self.source), expanded
        k = self.rng.randint(2, min(3, length))
        cuts = [0, *sorted(self.rng.sample(range(1, length), k - 1)), length]
        nodes, expected = [], []
        for a, b in zip(cuts, cuts[1:]):
            node, items = self.tree(b - a, depth + 1)
            nodes.append(node)
            expected.extend(items)
        return seq(self.key(), nodes, self.source), expected


def test_240_legal_random_independent_reference_programs():
    rng = random.Random(20261226)
    for i in range(VALID_PROPERTY_CASES):
        source = f"Opaque AST provenance fixture {i}; independent list reference only."
        ident = identity(source, epoch=i % 17 + 1)
        tree, expect = ReferenceFactory(rng, source).tree(rng.randint(1, 8))
        a = proposed(compile_program(program(tree), source, ident), expect)
        b = proposed(compile_program(program(tree), source, ident), expect)
        assert a.plan_sha256 == b.plan_sha256
        assert all(o.origin_source_sha256 == ident.source_sha256 for o in a.occurrences)
        assert all(o.span.text == source for o in a.occurrences)


def test_64_metamorphic_seq_grouping_retains_leaf_identity():
    rng = random.Random(1729)
    for i in range(SEQ_METAMORPHIC_CASES):
        source = f"Opaque equal grouping fixture {i}."
        apps = [rng.choice(APPS) for _ in range(rng.randint(3, 8))]
        leaves = [op(f"leaf{k}", app, source) for k, app in enumerate(apps)]
        plain = seq("root", leaves, source)
        grouped = seq("root", [leaves[0], seq("middle", leaves[1:-1], source), leaves[-1]], source)
        a = proposed(compile_program(program(plain), source), apps)
        b = proposed(compile_program(program(grouped), source), apps)
        assert tuple(o.ref for o in a.occurrences) == tuple(o.ref for o in b.occurrences)
        for x, y in zip(a.occurrences, b.occurrences):
            assert x == y


def test_nested_repeat_distinct_occurrence_paths_and_flat_equivalence():
    s = "Opaque nested scope."
    tree = repeat("outer", 2, repeat("inner", 2,
                  seq("group", [op("a", "notes", s), op("b", "notes", s)], s), s), s)
    result = proposed(compile_program(program(tree), s), ["notes"] * 8)
    expected_paths = [(("outer", x), ("inner", y)) for x in (1, 2) for y in (1, 2)]
    assert [o.ref.rounds for o in result.occurrences] == [p for p in expected_paths for _ in (1, 2)]
    flat = seq("flat", [op(f"q{i}", "notes", s) for i in range(8)], s)
    proposed(compile_program(program(flat), s), ["notes"] * 8)


def local_group(source, rounds=3):
    return seq("root", [op("prefix", "files", source),
                        repeat("rep", rounds, seq("group", [op("a", "notes", source),
                                                           op("b", "notepad", source)], source), source),
                        op("suffix", "calc", source)], source)


def test_local_replace_single_repeat_occurrence_and_retained_ids():
    s = "Opaque local one-occurrence revision."
    tree = local_group(s)
    edit = {"op": "replace", "scope": ref(1, "b", ("rep", 2)),
            "tree": op("replacement", "mail", s), "span": span(s)}
    old = proposed(compile_program(program(tree), s), ["files", "notes", "notepad", "notes", "notepad", "notes", "notepad", "calc"])
    new = proposed(compile_program(revise(tree, [edit]), s),
                   ["files", "notes", "notepad", "notes", "mail", "notes", "notepad", "calc"])
    original_refs = [o.ref for o in old.occurrences]
    assert [o.ref for o in new.occurrences] == original_refs[:4] + [t.ScopeRef(1, "replacement")] + original_refs[5:]
    assert t.ScopeRef(1, "rep") not in {scope.ref for scope in new.scopes}
    # The original group scope is invalid after editing one of its members.
    drop_ancestor = {"op": "drop", "scope": ref(1, "rep"), "span": span(s)}
    blocked(compile_program(revise(tree, [edit, drop_ancestor]), s), "clarify")


def test_drop_one_group_iteration_and_replace_whole_group():
    s = "Opaque exact group revision."
    tree = local_group(s)
    drop = {"op": "drop", "scope": ref(1, "group", ("rep", 2)), "span": span(s)}
    r = proposed(compile_program(revise(tree, [drop]), s), ["files", "notes", "notepad", "notes", "notepad", "calc"])
    assert [o.ref.rounds for o in r.occurrences[1:5]] == [(("rep", 1),), (("rep", 1),), (("rep", 3),), (("rep", 3),)]
    new_subtree = repeat("newrep", 2, seq("newbody", [op("n1", "mail", s), op("n2", "calendar", s)], s), s)
    full = {"op": "replace", "scope": ref(1, "rep"), "tree": new_subtree, "span": span(s)}
    proposed(compile_program(revise(tree, [full]), s), ["files", "mail", "calendar", "mail", "calendar", "calc"])


def test_retain_only_preserves_order_and_insert_after_exact_scope():
    s = "Opaque retained occurrences and insertion."
    tree = local_group(s, 2)
    edit = {"op": "retain_only", "scopes": [ref(1, "suffix"), ref(1, "group", ("rep", 1))], "span": span(s)}
    proposed(compile_program(revise(tree, [edit]), s), ["notes", "notepad", "calc"])
    insert = {"op": "insert_after", "scope": ref(1, "a", ("rep", 2)),
              "tree": op("x", "settings", s), "span": span(s)}
    new = proposed(compile_program(revise(tree, [insert]), s),
                   ["files", "notes", "notepad", "notes", "settings", "notepad", "calc"])
    assert t.ScopeRef(1, "group", (("rep", 2),)) not in {x.ref for x in new.scopes}
    repeated = {"op": "insert_after", "scope": insert["scope"], "tree": op("y", "mail", s), "span": span(s)}
    blocked(compile_program(revise(tree, [insert, repeated]), s), "rejected")
    overlap = {"op": "retain_only", "scopes": [ref(1, "rep"), ref(1, "a", ("rep", 1))], "span": span(s)}
    blocked(compile_program(revise(tree, [overlap]), s), "clarify")


def test_constraints_are_checks_not_implicit_reordering_or_scheduling():
    s = "Opaque explicit constraints."
    tree = seq("root", [op("a", "notes", s), op("b", "calc", s)], s)
    before = {"kind": "before", "first": ref(1, "a"), "second": ref(1, "b"), "span": span(s)}
    neg = {"kind": "exclude", "scope": None, "apps": ["terminal"], "span": span(s)}
    defer = {"kind": "defer", "scope": ref(1, "b"),
             "until": {"kind": "occurrence", "ref": ref(1, "a")}, "span": span(s)}
    r = proposed(compile_program(program(tree, [before, neg, defer]), s), ["notes", "calc"])
    assert [c.kind for c in r.constraints] == ["before", "exclude", "defer"]
    reverse = {**before, "first": ref(1, "b"), "second": ref(1, "a")}
    blocked(compile_program(program(tree, [reverse]), s), "clarify")
    blocked(compile_program(program(tree, [{**neg, "apps": ["notes"]}]), s), "clarify")
    blocked(compile_program(program(tree, [{**defer, "until": {"kind": "occurrence", "ref": ref(1, "root")}}]), s), "clarify")
    external = {**defer, "until": {"kind": "external", "span": span(s)}}
    blocked(compile_program(program(tree, [external]), s), "clarify")


def manual_predecessor(with_exclusion=False):
    """Construct independent trusted fixture without invoking the compiler."""
    s = "Opaque independently provided complete predecessor."
    ident = identity(s, 10)
    sp = t.Span(0, len(s), s)
    refs = [t.ScopeRef(10, "pre"), t.ScopeRef(10, "a", (("rep", 1),)),
            t.ScopeRef(10, "b", (("rep", 1),)), t.ScopeRef(10, "a", (("rep", 2),)),
            t.ScopeRef(10, "b", (("rep", 2),)), t.ScopeRef(10, "post")]
    apps = ["files", "notes", "notepad", "notes", "notepad", "calc"]
    occ = tuple(t.OpenOccurrence(r, a, ident.source_sha256, sp) for r, a in zip(refs, apps))
    scopes = [t.Scope(r, (r,)) for r in refs]
    scopes.extend([t.Scope(t.ScopeRef(10, "group", (("rep", 1),)), tuple(refs[1:3])),
                   t.Scope(t.ScopeRef(10, "group", (("rep", 2),)), tuple(refs[3:5])),
                   t.Scope(t.ScopeRef(10, "rep"), tuple(refs[1:5])),
                   t.Scope(t.ScopeRef(10, "root"), tuple(refs))])
    constraints = (t.ConstraintRecord("exclude", None, None, ("terminal",), ident.source_sha256, sp),) if with_exclusion else ()
    prior = t.CompiledPlan(ident, sha("independent manual prior program"), None,
                           occ, tuple(sorted(scopes, key=lambda x: x.ref)), constraints, ())
    return trusted(prior)


def trusted(prior):
    digest = prior.plan_sha256
    ident = prior.identity
    receipts = tuple(t.Receipt(o.ref, ident.caller_id, ident.session_id, ident.epoch, digest, "pending")
                     for o in prior.occurrences)
    return t.TrustedPredecessor(prior, digest, True, receipts, 10, 20, 30)


def external_program(history, edits, constraints=()):
    return {"kind": "revise", "base": {"kind": "predecessor", "plan_sha256": history.plan_sha256},
            "edits": edits, "constraints": list(constraints)}


def external_edit(s):
    return {"op": "replace", "scope": ref(10, "b", ("rep", 2)),
            "tree": op("new", "mail", s), "span": span(s)}


def test_external_pending_patch_uses_independent_manual_plan_and_old_origin_refs():
    hist = manual_predecessor()
    s = "Opaque new-version proposal."
    ident = identity(s, 11)
    p = proposed(compile_program(external_program(hist, [external_edit(s)]), s, ident, history=hist),
                 ["files", "notes", "notepad", "notes", "mail", "calc"])
    assert p.predecessor_sha256 == hist.plan_sha256
    assert [o.ref.origin_epoch for o in p.occurrences] == [10, 10, 10, 10, 11, 10]
    assert p.occurrences[4].ref == t.ScopeRef(11, "new")
    assert p.occurrences[0] == hist.plan.occurrences[0]
    assert t.ScopeRef(10, "rep") not in {scope.ref for scope in p.scopes}


def test_24_nonpending_receipt_positions_block_without_replay():
    hist = manual_predecessor()
    s = "Opaque revision with nonpending evidence."
    ident = identity(s, 11)
    prog = external_program(hist, [external_edit(s)])
    for i in range(6):
        for status in ("dispatched", "effect_observed", "unknown", "cancelled"):
            receipts = list(hist.receipts)
            receipts[i] = replace(receipts[i], state=status)
            blocked(compile_program(prog, s, ident, history=replace(hist, receipts=tuple(receipts))), "clarify")


def test_missing_incomplete_bad_identity_digest_clock_and_receipts_block():
    hist = manual_predecessor()
    s = "Opaque bad predecessor evidence."
    ident = identity(s, 11)
    prog = external_program(hist, [external_edit(s)])
    wrong_receipts = []
    for field, value in (("caller_id", "other"), ("session_id", "other"), ("epoch", 9), ("plan_sha256", "0" * 64)):
        wrong_receipts.append(replace(hist, receipts=(replace(hist.receipts[0], **{field: value}), *hist.receipts[1:])))
    for bad in [None, replace(hist, complete=False), replace(hist, plan=None),
                replace(hist, plan_sha256="0" * 64), replace(hist, invalidated_at=30),
                replace(hist, submitted_at=22), replace(hist, receipts=hist.receipts[:-1]),
                replace(hist, receipts=(*hist.receipts[:-1], hist.receipts[0])), *wrong_receipts]:
        blocked(compile_program(prog, s, ident, history=bad), "clarify")
    for bad_identity in (identity(s, 11, caller="other"), identity(s, 11, session="other"), identity(s, 12)):
        blocked(compile_program(prog, s, bad_identity, history=hist), "clarify")

    # Digest-consistent but incomplete/malformed prior structures still do not qualify.
    old = hist.plan
    alternatives = [
        replace(old, complete=False),
        replace(old, scopes=tuple(x for x in old.scopes if x.ref != old.occurrences[0].ref)),
        replace(old, scopes=(*old.scopes, t.Scope(t.ScopeRef(10, "bad"), (old.occurrences[0].ref, old.occurrences[2].ref)))),
        replace(old, occurrences=(replace(old.occurrences[0], app="external"), *old.occurrences[1:])),
    ]
    for altered in alternatives:
        bad = trusted(altered)
        blocked(compile_program(external_program(bad, [external_edit(s)]), s, ident, history=bad), "clarify")


def test_inherited_exclusion_is_not_silently_discarded_by_revision():
    hist = manual_predecessor(with_exclusion=True)
    s = "Opaque current proposal."
    edit = {**external_edit(s), "tree": op("new", "terminal", s)}
    blocked(compile_program(external_program(hist, [edit]), s, identity(s, 11), history=hist), "clarify")


def test_unresolved_node_or_clarify_envelope_never_returns_partial_plan():
    s = "Opaque unresolved intent."
    unknown = {"kind": "unresolved", "id": "u", "span": span(s), "reason": "ambiguous_target"}
    tree = seq("root", [op("a", "notes", s), unknown, op("b", "calc", s)], s)
    blocked(compile_program(program(tree), s), "clarify")
    ident = identity(s)
    obj = envelope(None, ident)
    obj.update(status="clarify", unresolved=[{"reason": "unknown_scope", "span": span(s)}])
    r = t.compile_shadow(s, json.dumps(obj), identity=ident, current=lambda: t.CurrentStamp(ident))
    blocked(r, "clarify")
    obj["program"] = program(op("a", "notes", s))
    blocked(t.compile_shadow(s, json.dumps(obj), identity=ident, current=lambda: t.CurrentStamp(ident)), "rejected")


def test_stale_or_cancelled_at_entry_and_return():
    s = "Opaque cancellation boundary."
    ident = identity(s)
    obj = envelope(program(op("a", "notes", s)), ident)
    raw = json.dumps(obj)
    for wrong in (identity(s, 2), identity(s, caller="other"), identity(s, session="other"),
                  identity(s + "changed")):
        blocked(t.compile_shadow(s, raw, identity=ident, current=lambda: t.CurrentStamp(wrong)), "cancelled")
        stamps = iter([t.CurrentStamp(ident), t.CurrentStamp(wrong)])
        blocked(t.compile_shadow(s, raw, identity=ident, current=lambda: next(stamps)), "cancelled")
    blocked(t.compile_shadow(s, raw, identity=ident, current=lambda: t.CurrentStamp(ident, True)), "cancelled")
    stamps = iter([t.CurrentStamp(ident), t.CurrentStamp(ident, True)])
    blocked(t.compile_shadow(s, raw, identity=ident, current=lambda: next(stamps)), "cancelled")

    def broken():
        raise RuntimeError("trusted snapshot unavailable")

    blocked(t.compile_shadow(s, raw, identity=ident, current=broken), "cancelled")


def _malformed_cases(source, ident):
    base = envelope(program(op("a", "notes", source)), ident)
    def case(edit):
        x = deepcopy(base)
        edit(x)
        return x
    def set_tree(x, tree):
        x["program"]["tree"] = tree
    return (
        case(lambda x: x.update(extra=True)),
        case(lambda x: x.update(schema="unknown-schema")),
        case(lambda x: x["identity"].update(epoch=True)),
        case(lambda x: x["identity"].update(source_sha256="0" * 64)),
        case(lambda x: x["program"]["tree"].update(app="external_command")),
        case(lambda x: x["program"]["tree"]["span"].update(text="mutated span")),
        case(lambda x: set_tree(x, seq("root", [op("a", "notes", source), op("a", "calc", source)], source))),
        case(lambda x: set_tree(x, repeat("r", True, op("a", "notes", source), source))),
        case(lambda x: set_tree(x, repeat("r", 9, op("a", "notes", source), source))),
        case(lambda x: set_tree(x, seq("root", [], source))),
        case(lambda x: set_tree(x, {"kind": "ref", "id": "cycle", "span": span(source), "target": "cycle"})),
        case(lambda x: x["program"].update(constraints=[{"kind": "run", "span": span(source)}])),
        case(lambda x: x.update(unresolved=[{"reason": "unknown_scope", "span": span(source)}])),
        case(lambda x: x["program"]["tree"].update(extra="arbitrary code")),
    )


def test_168_malformed_proposals_fail_closed():
    count = 0
    for i in range(MALFORMED_REPETITIONS):
        s = f"Opaque adversarial fixture {i}."
        ident = identity(s)
        for obj in _malformed_cases(s, ident):
            blocked(t.compile_shadow(s, json.dumps(obj), identity=ident,
                                     current=lambda: t.CurrentStamp(ident)), "rejected")
            count += 1
    assert count == 168


def test_expansion_depth_node_bounds_duplicate_json_and_nonfinite():
    s = "Opaque bound fixture."
    base = op("a", "notes", s)
    blocked(compile_program(program(repeat("r", 5, seq("body", [base, op("b", "calc", s)], s), s)), s), "rejected")
    deep = base
    for i in range(6):
        deep = seq(f"d{i}", [deep], s)
    blocked(compile_program(program(deep), s), "rejected")
    branches = []
    for i in range(8):
        branch = op(f"o{i}", "notes", s)
        for j in range(4):
            branch = seq(f"s{i}_{j}", [branch], s)
        branches.append(branch)
    blocked(compile_program(program(seq("root", branches, s)), s), "rejected")
    ident = identity(s)
    raw = json.dumps(envelope(program(base), ident))
    dup = raw[:-1] + ',"status":"proposal"}'
    blocked(t.compile_shadow(s, dup, identity=ident, current=lambda: t.CurrentStamp(ident)), "rejected")
    nan_tree = repeat("r", float("nan"), base, s)
    blocked(compile_program(program(nan_tree), s), "rejected")
    blocked(t.compile_shadow(s, "x" * (t.MAX_PROPOSAL + 1), identity=ident,
                             current=lambda: t.CurrentStamp(ident)), "rejected")


def test_empty_revision_missing_scope_zero_action_and_invalid_unicode():
    s = "Opaque empty or unknown patch."
    tree = op("a", "notes", s)
    blocked(compile_program(revise(tree, []), s), "rejected")
    drop = {"op": "drop", "scope": ref(1, "a"), "span": span(s)}
    blocked(compile_program(revise(tree, [drop]), s), "clarify")
    blocked(compile_program(revise(tree, [{**drop, "scope": ref(1, "not_present")}]), s), "clarify")
    invalid = "\ud800"
    ident = t.RequestIdentity("fixture_caller", "fixture_session", 1, "0" * 64)
    blocked(t.compile_shadow(invalid, "{}", identity=ident, current=lambda: t.CurrentStamp(ident)), "rejected")


def test_caller_link_cannot_be_bypassed_by_new_or_local_proposal():
    hist = manual_predecessor()
    bad_receipts = (replace(hist.receipts[0], state="effect_observed"), *hist.receipts[1:])
    hist = replace(hist, receipts=bad_receipts)
    s = "Opaque caller-linked revision; model proposal cannot omit link."
    ident = identity(s, 11)
    tree = seq("root", [op("notes", "notes", s), op("mail", "mail", s)], s)
    blocked(compile_program(program(tree), s, ident, history=hist), "clarify")
    local = revise(tree, [{"op": "drop", "scope": ref(11, "mail"), "span": span(s)}])
    blocked(compile_program(local, s, ident, history=hist), "clarify")


def test_repeated_patch_through_two_scope_ids_with_identical_members_rejected():
    s = "Opaque scope alias mutation."
    tree = seq("root", [seq("wrapper", [op("leaf", "notes", s)], s), op("other", "calc", s)], s)
    e1 = {"op": "insert_after", "scope": ref(1, "leaf"), "tree": op("x", "mail", s), "span": span(s)}
    e2 = {"op": "insert_after", "scope": ref(1, "wrapper"), "tree": op("y", "calendar", s), "span": span(s)}
    blocked(compile_program(revise(tree, [e1, e2]), s), "rejected")


def test_64_random_occurrence_and_group_patches_against_independent_list_edits():
    rng = random.Random(0x515C)
    for i in range(64):
        source = f"Opaque random exact-scope patch fixture {i}."
        rounds = rng.choice((2, 3))
        a, b = rng.choice(APPS), rng.choice(APPS)
        pre = [rng.choice(APPS)] if rng.getrandbits(1) else []
        post = [rng.choice(APPS)] if rng.getrandbits(1) else []
        root_items = [op("prefix", pre[0], source)] if pre else []
        root_items.append(repeat("rep", rounds, seq("group", [op("a", a, source), op("b", b, source)], source), source))
        if post:
            root_items.append(op("suffix", post[0], source))
        tree = seq("root", root_items, source)
        baseline = pre + [a, b] * rounds + post
        before = proposed(compile_program(program(tree), source), baseline)
        round_no = rng.randint(1, rounds)
        leaf_no = rng.choice((0, 1))
        at = len(pre) + (round_no - 1) * 2 + leaf_no
        leaf = "a" if leaf_no == 0 else "b"
        old_refs = [o.ref for o in before.occurrences]
        if i % 4 == 0:
            # Independent expected positional edit, including replacing an app with itself.
            replacement = rng.choice(APPS)
            expect = list(baseline)
            expect[at] = replacement
            edit = {"op": "replace", "scope": ref(1, leaf, ("rep", round_no)),
                    "tree": op("replacement", replacement, source), "span": span(source)}
            want_refs = old_refs[:at] + [t.ScopeRef(1, "replacement")] + old_refs[at + 1:]
        elif i % 4 == 1:
            start = len(pre) + (round_no - 1) * 2
            expect = baseline[:start] + baseline[start + 2:]
            edit = {"op": "drop", "scope": ref(1, "group", ("rep", round_no)), "span": span(source)}
            want_refs = old_refs[:start] + old_refs[start + 2:]
        elif i % 4 == 2:
            start = len(pre) + (round_no - 1) * 2
            expect = baseline[start:start + 2]
            edit = {"op": "retain_only", "scopes": [ref(1, "group", ("rep", round_no))], "span": span(source)}
            want_refs = old_refs[start:start + 2]
        else:
            replacement = rng.choice(APPS)
            expect = baseline[:at + 1] + [replacement] + baseline[at + 1:]
            edit = {"op": "insert_after", "scope": ref(1, leaf, ("rep", round_no)),
                    "tree": op("insertion", replacement, source), "span": span(source)}
            if len(expect) > t.MAX_OPENS:
                blocked(compile_program(revise(tree, [edit]), source), "rejected")
                continue
            want_refs = old_refs[:at + 1] + [t.ScopeRef(1, "insertion")] + old_refs[at + 1:]
        after = proposed(compile_program(revise(tree, [edit]), source), expect)
        assert [o.ref for o in after.occurrences] == want_refs


def test_nested_repeat_revision_scopes_exact_outer_and_inner_round():
    s = "Opaque nested single occurrence revision."
    tree = repeat("outer", 2, repeat("inner", 2,
                  seq("group", [op("a", "notes", s), op("b", "notepad", s)], s), s), s)
    before = proposed(compile_program(program(tree), s), ["notes", "notepad"] * 4)
    selected = ref(1, "b", ("outer", 2), ("inner", 1))
    edit = {"op": "replace", "scope": selected, "tree": op("x", "mail", s), "span": span(s)}
    after = proposed(compile_program(revise(tree, [edit]), s),
                     ["notes", "notepad", "notes", "notepad", "notes", "mail", "notes", "notepad"])
    assert [o.ref for o in after.occurrences[:5]] == [o.ref for o in before.occurrences[:5]]
    assert [o.ref for o in after.occurrences[6:]] == [o.ref for o in before.occurrences[6:]]
    assert after.occurrences[5].ref == t.ScopeRef(1, "x")


def test_scope_ref_round_bool_foreign_epoch_and_duplicate_repeat_path_rejected():
    s = "Opaque malformed scope path."
    tree = local_group(s, 2)
    for r in (ref(1, "a", ("rep", True)), ref(2, "a", ("rep", 1)),
              ref(1, "a", ("rep", 1), ("rep", 2))):
        edit = {"op": "drop", "scope": r, "span": span(s)}
        blocked(compile_program(revise(tree, [edit]), s), "rejected")


def trusted_scope_review_fixture():
    # Independent reviewer-supplied opaque structure; no task or user data.
    s = "opaque v7"
    i = identity(s, 7)
    tree = seq("root", [op("prefix", "files", s),
                        repeat("rep", 2, seq("g", [op("a", "notes", s), op("b", "notes", s)], s), s),
                        op("suffix", "calc", s)], s)
    prior = proposed(compile_program(program(tree), s, i),
                     ["files", "notes", "notes", "notes", "notes", "calc"])
    pfx, sfx = t.ScopeRef(7, "prefix"), t.ScopeRef(7, "suffix")
    a1, b1 = t.ScopeRef(7, "a", (("rep", 1),)), t.ScopeRef(7, "b", (("rep", 1),))
    a2, b2 = t.ScopeRef(7, "a", (("rep", 2),)), t.ScopeRef(7, "b", (("rep", 2),))
    g1, g2 = t.ScopeRef(7, "g", (("rep", 1),)), t.ScopeRef(7, "g", (("rep", 2),))
    return prior, (pfx, a1, b1, a2, b2, sfx, g1, g2)


def drop_old_scope(source, history, target, epoch):
    return compile_program(external_program(history, [
        {"op": "drop", "scope": target.wire(), "span": span(source)}
    ]), source, identity(source, epoch), history=history)


def test_forged_history_scope_wrong_repeat_round_fails_closed():
    prior, (pfx, a1, b1, a2, b2, sfx, g1, _) = trusted_scope_review_fixture()
    genuine = proposed(drop_old_scope("opaque v8", trusted(prior), g1, 8),
                       ["files", "notes", "notes", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (pfx, a2, b2, sfx)
    forged = replace(prior, scopes=tuple(replace(sc, members=(a2, b2)) if sc.ref == g1 else sc
                                         for sc in prior.scopes))
    # Recomputed self-consistent digest and every pending receipt; this is not an auth test.
    result = drop_old_scope("opaque v8", trusted(forged), g1, 8)
    blocked(result, "clarify")


def test_forged_history_scope_cross_epoch_and_wrong_round_fails_closed():
    prior, (pfx, a1, b1, a2, b2, sfx, g1, g2) = trusted_scope_review_fixture()
    s8 = "opaque v8"
    history = trusted(prior)
    edit = {"op": "replace", "scope": a1.wire(), "tree": op("a", "notes", s8), "span": span(s8)}
    p8 = proposed(compile_program(external_program(history, [edit]), s8, identity(s8, 8), history=history),
                  ["files", "notes", "notes", "notes", "notes", "calc"])
    r8 = t.ScopeRef(8, "a")
    assert tuple(o.ref for o in p8.occurrences) == (pfx, r8, b1, a2, b2, sfx)
    genuine = proposed(drop_old_scope("opaque v9", trusted(p8), g2, 9), ["files", "notes", "notes", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (pfx, r8, b1, sfx)
    blocked(drop_old_scope("opaque v9", trusted(p8), g1, 9), "clarify")
    forged = replace(p8, scopes=tuple(replace(sc, members=(r8, b1)) if sc.ref == g2 else sc
                                      for sc in p8.scopes))
    blocked(drop_old_scope("opaque v9", trusted(forged), g2, 9), "clarify")


def test_forged_history_identity_epoch_source_provenance_fails_closed():
    prior, (pfx, _, _, a2, b2, sfx, g1, _) = trusted_scope_review_fixture()
    genuine = proposed(drop_old_scope("opaque v8", trusted(prior), g1, 8),
                       ["files", "notes", "notes", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (pfx, a2, b2, sfx)
    forged = replace(prior, occurrences=tuple(replace(o, origin_source_sha256="9" * 64)
                                               if o.ref == pfx else o for o in prior.occurrences))
    blocked(drop_old_scope("opaque v8", trusted(forged), g1, 8), "clarify")


def reviewed_cross_epoch_plan(constraints=()):
    prior, refs = trusted_scope_review_fixture()
    a1 = refs[1]
    history = trusted(prior)
    source = "opaque v8"
    edit = {"op": "replace", "scope": a1.wire(), "tree": op("a", "notes", source), "span": span(source)}
    p8 = proposed(compile_program(external_program(history, [edit], constraints), source,
                                  identity(source, 8), history=history),
                  ["files", "notes", "notes", "notes", "notes", "calc"])
    return p8, refs


def test_retained_older_epoch_source_digests_cannot_diverge():
    p8, (pfx, _, _, a2, b2, sfx, _, g2) = reviewed_cross_epoch_plan()
    genuine = proposed(drop_old_scope("opaque v9", trusted(p8), g2, 9), ["files", "notes", "notes", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (pfx, t.ScopeRef(8, "a"), t.ScopeRef(7, "b", (("rep", 1),)), sfx)
    forged = replace(p8, occurrences=tuple(replace(o, origin_source_sha256="9" * 64)
                                           if o.ref == pfx else o for o in p8.occurrences))
    blocked(drop_old_scope("opaque v9", trusted(forged), g2, 9), "clarify")


def test_current_edit_provenance_and_insert_origin_bound():
    p8, (_, _, _, a2, _, _, _, g2) = reviewed_cross_epoch_plan()
    genuine = proposed(drop_old_scope("opaque v9", trusted(p8), g2, 9), ["files", "notes", "notes", "calc"])
    assert genuine is not None
    ed = p8.edits[0]
    assert ed.origin_source_sha256 == p8.identity.source_sha256
    assert tuple(r.origin_epoch for r in ed.inserted) == (8,)
    for forged_edit in (replace(ed, origin_source_sha256="9" * 64), replace(ed, inserted=(a2,))):
        forged = replace(p8, edits=(forged_edit,))
        blocked(drop_old_scope("opaque v9", trusted(forged), g2, 9), "clarify")


def test_current_scope_constraint_provenance_and_older_scope_legal_constraint():
    s8 = "opaque v8"
    _, (pfx, _, _, _, _, sfx, _, g2) = trusted_scope_review_fixture()
    current = {"kind": "before", "first": ref(8, "a"), "second": sfx.wire(), "span": span(s8)}
    p8, _ = reviewed_cross_epoch_plan((current,))
    proposed(drop_old_scope("opaque v9", trusted(p8), pfx, 9), ["notes", "notes", "notes", "notes", "calc"])
    forged = replace(p8, constraints=(replace(p8.constraints[0], origin_source_sha256="9" * 64),))
    blocked(drop_old_scope("opaque v9", trusted(forged), pfx, 9), "clarify")

    # A new-version constraint can legitimately refer only to older retained scopes.
    legacy_refs = {"kind": "before", "first": g2.wire(), "second": sfx.wire(), "span": span(s8)}
    p8, _ = reviewed_cross_epoch_plan((legacy_refs,))
    r = proposed(drop_old_scope("opaque v9", trusted(p8), pfx, 9), ["notes", "notes", "notes", "notes", "calc"])
    assert r.constraints[0].origin_source_sha256 == p8.identity.source_sha256


def test_inherited_global_constraint_without_old_leaves_is_not_misattributed():
    history = manual_predecessor(with_exclusion=True)
    s = "Opaque complete replacement, inherited global constraint."
    edit = {"op": "replace", "scope": ref(10, "root"),
            "tree": seq("newroot", [op("x", "notes", s), op("y", "mail", s)], s), "span": span(s)}
    p11 = proposed(compile_program(external_program(history, [edit]), s, identity(s, 11), history=history),
                   ["notes", "mail"])
    assert all(o.ref.origin_epoch == 11 for o in p11.occurrences)
    assert p11.constraints[0].origin_source_sha256 == history.plan.identity.source_sha256
    assert p11.constraints[0].origin_source_sha256 != p11.identity.source_sha256
    p12 = proposed(drop_old_scope("opaque v12", trusted(p11), t.ScopeRef(11, "x"), 12), ["mail"])
    assert p12.constraints == p11.constraints


def test_current_edit_historical_insert_ref_may_be_removed_by_later_edit():
    s = "Opaque previous two edits; inserted ref later removed."
    tree = seq("root", [op("a", "notes", s), op("b", "calc", s)], s)
    e1 = {"op": "insert_after", "scope": ref(1, "a"), "tree": op("x", "mail", s), "span": span(s)}
    e2 = {"op": "drop", "scope": ref(1, "x"), "span": span(s)}
    p1 = proposed(compile_program(revise(tree, [e1, e2]), s), ["notes", "calc"])
    assert p1.edits[0].inserted == (t.ScopeRef(1, "x"),)
    assert t.ScopeRef(1, "x") not in {o.ref for o in p1.occurrences}
    proposed(drop_old_scope("opaque next version", trusted(p1), t.ScopeRef(1, "b"), 2), ["notes"])


@pytest.mark.parametrize("field, value", [
    ("app", "settings"),
    ("span", t.Span(0, 2, "op")),
])
def test_forged_repeat_leaf_definition_varies_by_round_fails_closed(field, value):
    prior, (pfx, _, _, a2, _, _, _, _) = trusted_scope_review_fixture()
    forged = replace(prior, occurrences=tuple(replace(o, **{field: value}) if o.ref == a2 else o
                                               for o in prior.occurrences))
    blocked(drop_old_scope("opaque v8", trusted(forged), pfx, 8), "clarify")


def test_forged_repeated_node_ancestor_repeat_identity_fails_closed():
    prior, (pfx, _, _, a2, _, _, _, g2) = trusted_scope_review_fixture()
    r = t.ScopeRef(7, "a", (("alien", 1),))
    forged = replace(prior,
                     occurrences=tuple(replace(o, ref=r) if o.ref == a2 else o for o in prior.occurrences),
                     scopes=tuple(t.Scope(r if sc.ref == a2 else sc.ref,
                                          tuple(r if m == a2 else m for m in sc.members))
                                  for sc in prior.scopes if sc.ref not in (g2, t.ScopeRef(7, "rep"))))
    blocked(drop_old_scope("opaque v8", trusted(forged), pfx, 8), "clarify")


def test_forged_old_scope_crossing_intervals_are_not_tree_scopes():
    prior, (_, a1, b1, a2, b2, _, _, _) = trusted_scope_review_fixture()
    cross_a, cross_b = t.ScopeRef(7, "crossA"), t.ScopeRef(7, "crossB")
    forged = replace(prior, scopes=(*prior.scopes, t.Scope(cross_a, (a1, b1, a2)),
                                    t.Scope(cross_b, (b1, a2, b2))))
    blocked(drop_old_scope("opaque v8", trusted(forged), cross_a, 8), "clarify")


def test_forged_repeated_leaf_node_id_cannot_be_group_in_other_round():
    prior, (_, _, _, a2, b2, _, _, _) = trusted_scope_review_fixture()
    x = t.ScopeRef(7, "x", (("rep", 2),))
    forged = replace(prior,
                     occurrences=tuple(replace(o, ref=x) if o.ref == a2 else o for o in prior.occurrences),
                     scopes=tuple(t.Scope(x if sc.ref == a2 else sc.ref,
                                          tuple(x if m == a2 else m for m in sc.members)) for sc in prior.scopes)
                            + (t.Scope(a2, (x, b2)),))
    blocked(drop_old_scope("opaque v8", trusted(forged), a2, 8), "clarify")


def test_forged_container_same_node_id_cannot_change_ancestor_sequence_even_equal_members():
    prior, (_, a1, b1, _, _, _, _, _) = trusted_scope_review_fixture()
    alias = t.ScopeRef(7, "g")
    # Equal membership is normally legal, but 'g' is the same origin node
    # already expanded under rep. It cannot also have an empty ancestor path.
    forged = replace(prior, scopes=(*prior.scopes, t.Scope(alias, (a1, b1))))
    blocked(drop_old_scope("opaque v8", trusted(forged), alias, 8), "clarify")


def test_genuine_equal_member_aliases_from_distinct_nodes_stay_legal_history():
    s = "Opaque equal aliases."
    ident = identity(s, 7)
    tree = seq("root", [seq("wrapper", [op("leaf", "notes", s)], s), op("other", "calc", s)], s)
    prior = proposed(compile_program(program(tree), s, ident), ["notes", "calc"])
    scopes = {x.ref: x.members for x in prior.scopes}
    assert scopes[t.ScopeRef(7, "wrapper")] == scopes[t.ScopeRef(7, "leaf")]
    after = proposed(drop_old_scope("opaque equal history", trusted(prior), t.ScopeRef(7, "other"), 8), ["notes"])
    s8 = {x.ref: x.members for x in after.scopes}
    assert s8[t.ScopeRef(7, "wrapper")] == s8[t.ScopeRef(7, "leaf")]


def test_genuine_nested_repeat_may_have_skipped_round_numbers_in_later_history():
    s = "Opaque nested retained round history."
    prior = proposed(compile_program(program(repeat("outer", 2, repeat("inner", 2,
                      seq("group", [op("a", "notes", s), op("b", "calc", s)], s), s), s)),
                     s, identity(s, 7)), ["notes", "calc"] * 4)
    round12 = t.ScopeRef(7, "group", (("outer", 1), ("inner", 2)))
    after = proposed(drop_old_scope("opaque v8", trusted(prior), round12, 8), ["notes", "calc"] * 3)
    assert {o.ref.rounds for o in after.occurrences} == {
        (("outer", 1), ("inner", 1)), (("outer", 2), ("inner", 1)), (("outer", 2), ("inner", 2))}
    round21 = t.ScopeRef(7, "group", (("outer", 2), ("inner", 1)))
    later = proposed(drop_old_scope("opaque v9", trusted(after), round21, 9), ["notes", "calc"] * 2)
    assert {o.ref.rounds for o in later.occurrences} == {
        (("outer", 1), ("inner", 1)), (("outer", 2), ("inner", 2))}


def test_genuine_cross_epoch_insert_reuse_node_id_and_disjoint_retain_stay_legal():
    prior, (_, a1, b1, a2, b2, sfx, g1, g2) = trusted_scope_review_fixture()
    s8 = "Opaque cross epoch insertion."
    history = trusted(prior)
    edit = {"op": "insert_after", "scope": a1.wire(), "tree": op("a", "mail", s8), "span": span(s8)}
    p8 = proposed(compile_program(external_program(history, [edit]), s8, identity(s8, 8), history=history),
                  ["files", "notes", "mail", "notes", "notes", "notes", "calc"])
    refs = {sc.ref for sc in p8.scopes}
    assert g1 not in refs and g2 in refs and t.ScopeRef(8, "a") in refs
    s9 = "Opaque disjoint mixed origin retain."
    h8 = trusted(p8)
    edit = {"op": "retain_only", "scopes": [sfx.wire(), g2.wire(), t.ScopeRef(8, "a").wire()], "span": span(s9)}
    p9 = proposed(compile_program(external_program(h8, [edit]), s9, identity(s9, 9), history=h8),
                  ["mail", "notes", "notes", "calc"])
    assert tuple(o.ref for o in p9.occurrences) == (t.ScopeRef(8, "a"), a2, b2, sfx)
    proposed(drop_old_scope("Opaque v10", trusted(p9), g2, 10), ["mail", "calc"])



def forged_reordered_history(prior, occurrences):
    """Retain membership and refresh each ordered scope, digest, and pending receipt."""
    positions = {o.ref: i for i, o in enumerate(occurrences)}
    return replace(prior, occurrences=tuple(occurrences),
                   scopes=tuple(replace(sc, members=tuple(sorted(sc.members, key=positions.__getitem__)))
                                for sc in prior.scopes))


def test_forged_repeat_rounds_cannot_reverse_in_predecessor_history():
    prior, (pfx, a1, b1, a2, b2, sfx, _, _) = trusted_scope_review_fixture()
    genuine = proposed(drop_old_scope("opaque v8", trusted(prior), pfx, 8),
                       ["notes", "notes", "notes", "notes", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (a1, b1, a2, b2, sfx)
    o = prior.occurrences
    forged = forged_reordered_history(prior, (o[0], *o[3:5], *o[1:3], o[-1]))
    blocked(drop_old_scope("opaque v8", trusted(forged), pfx, 8), "clarify")


def test_forged_nested_repeat_cannot_reverse_one_inner_instance():
    s = "Opaque nested independent repeat instances."
    tree = repeat("outer", 2, repeat("inner", 2,
                 seq("g", [op("a", "notes", s), op("b", "calc", s)], s), s), s)
    prior = proposed(compile_program(program(tree), s, identity(s, 7)), ["notes", "calc"] * 4)
    o = prior.occurrences
    scope = t.ScopeRef(7, "g", (("outer", 1), ("inner", 2)))
    genuine = proposed(drop_old_scope("opaque v8", trusted(prior), scope, 8), ["notes", "calc"] * 3)
    assert [x.ref.rounds for x in genuine.occurrences] == [
        (("outer", 1), ("inner", 1)), (("outer", 1), ("inner", 1)),
        (("outer", 2), ("inner", 1)), (("outer", 2), ("inner", 1)),
        (("outer", 2), ("inner", 2)), (("outer", 2), ("inner", 2))]
    forged = forged_reordered_history(prior, (*o[:4], *o[6:8], *o[4:6]))
    blocked(drop_old_scope("opaque v8", trusted(forged), scope, 8), "clarify")


def test_genuine_round_gap_and_new_origin_insertion_preserve_monotone_rounds():
    source = "Opaque three repeated rounds."
    tree = seq("root", [op("prefix", "files", source),
                       repeat("rep", 3, seq("g", [op("a", "notes", source),
                                                  op("b", "calc", source)], source), source),
                       op("suffix", "mail", source)], source)
    prior = proposed(compile_program(program(tree), source, identity(source, 7)),
                     ["files", "notes", "calc", "notes", "calc", "notes", "calc", "mail"])
    s8 = "Opaque drop middle round and insert a newer origin."
    h = trusted(prior)
    g1, g2 = [t.ScopeRef(7, "g", (("rep", r),)) for r in (1, 2)]
    edits = [
        {"op": "drop", "scope": g2.wire(), "span": span(s8)},
        {"op": "insert_after", "scope": g1.wire(),
         "tree": repeat("rep", 2, op("a", "settings", s8), s8), "span": span(s8)},
    ]
    p8 = proposed(compile_program(external_program(h, edits), s8, identity(s8, 8), history=h),
                  ["files", "notes", "calc", "settings", "settings", "notes", "calc", "mail"])
    p9 = proposed(drop_old_scope("Opaque remove prefix", trusted(p8), t.ScopeRef(7, "prefix"), 9),
                  ["notes", "calc", "settings", "settings", "notes", "calc", "mail"])
    assert [(o.ref.origin_epoch, o.ref.rounds) for o in p9.occurrences] == [
        (7, (("rep", 1),)), (7, (("rep", 1),)), (8, (("rep", 1),)), (8, (("rep", 2),)),
        (7, (("rep", 3),)), (7, (("rep", 3),)), (7, ())]




@pytest.mark.parametrize("members_kind", ["unrelated", "one_round"])
def test_forged_repeat_scope_cannot_hide_or_replace_its_active_descendants(members_kind):
    prior, (pfx, a1, b1, a2, b2, sfx, _, _) = trusted_scope_review_fixture()
    rep = t.ScopeRef(7, "rep")
    genuine = proposed(drop_old_scope("opaque v8", trusted(prior), rep, 8), ["files", "calc"])
    assert tuple(o.ref for o in genuine.occurrences) == (pfx, sfx)
    members = (pfx,) if members_kind == "unrelated" else (a1, b1)
    forged = replace(prior, scopes=tuple(replace(sc, members=members) if sc.ref == rep else sc
                                         for sc in prior.scopes))
    blocked(drop_old_scope("opaque v8", trusted(forged), rep, 8), "clarify")


def remap_old_references(prior, remap):
    return replace(prior, occurrences=tuple(replace(o, ref=remap.get(o.ref, o.ref))
                                           for o in prior.occurrences),
                   scopes=tuple(t.Scope(remap.get(sc.ref, sc.ref),
                                        tuple(remap.get(m, m) for m in sc.members))
                                for sc in prior.scopes))


def three_leaf_history_fixture():
    s = "Opaque three distinct leaves."
    tree = seq("root", [op("anchor", "files", s), op("x", "notes", s),
                        op("y", "calc", s)], s)
    prior = proposed(compile_program(program(tree), s, identity(s, 40)), ["files", "notes", "calc"])
    return prior, t.ScopeRef(40, "x"), t.ScopeRef(40, "y")


def test_forged_repeat_ancestor_cannot_be_an_existing_leaf():
    prior, x, _ = three_leaf_history_fixture()
    proposed(drop_old_scope("opaque v41", trusted(prior), x, 41), ["files", "calc"])
    bad_x = t.ScopeRef(40, "x", (("anchor", 1),))
    forged = remap_old_references(prior, {x: bad_x})
    blocked(drop_old_scope("opaque v41", trusted(forged), bad_x, 41), "clarify")


def test_forged_inferred_repeat_node_cannot_have_two_ancestor_paths():
    prior, x, y = three_leaf_history_fixture()
    proposed(drop_old_scope("opaque v41", trusted(prior), x, 41), ["files", "calc"])
    bad_x = t.ScopeRef(40, "x", (("left", 1), ("shared", 1)))
    bad_y = t.ScopeRef(40, "y", (("right", 1), ("shared", 1)))
    forged = remap_old_references(prior, {x: bad_x, y: bad_y})
    blocked(drop_old_scope("opaque v41", trusted(forged), bad_x, 41), "clarify")

def test_forged_repeat_body_relative_order_cannot_swap_only_one_round():
    source = "Opaque independent body order review."
    tree = seq("root", [op("prefix", "files", source),
                        repeat("rep", 2, seq("g", [op("a", "notes", source),
                                                   op("b", "calc", source)], source), source)], source)
    prior = proposed(compile_program(program(tree), source, identity(source, 7)),
                     ["files", "notes", "calc", "notes", "calc"])
    prefix = t.ScopeRef(7, "prefix")
    proposed(drop_old_scope("Opaque v8", trusted(prior), prefix, 8), ["notes", "calc", "notes", "calc"])
    o = prior.occurrences
    forged = forged_reordered_history(prior, (*o[:3], o[4], o[3]))
    blocked(drop_old_scope("Opaque v8", trusted(forged), prefix, 8), "clarify")


def test_incompatible_partial_repeat_body_precedence_cycle_fails_closed():
    # Three visible pairs, each internally consistent, but no common ordering
    # of the normalized body leaves could satisfy A<B, B<C, C<A.
    source = "Opaque cyclic body precedence review."
    tree = seq("root", [op("prefix", "files", source),
                       repeat("rep", 2, seq("g", [op("a", "notes", source),
                                                  op("b", "calc", source),
                                                  op("c", "mail", source)], source), source)], source)
    prior = proposed(compile_program(program(tree), source, identity(source, 7)),
                     ["files", "notes", "calc", "mail", "notes", "calc", "mail"])
    prefix = prior.occurrences[0]
    a1, b1, c1, a2, b2, c2 = prior.occurrences[1:]
    c3 = replace(c1, ref=t.ScopeRef(7, "c", (("rep", 3),)))
    a3 = replace(a2, ref=t.ScopeRef(7, "a", (("rep", 3),)))
    forged_leaves = (prefix, a1, b1, b2, c2, c3, a3)
    refs = tuple(o.ref for o in forged_leaves)
    # Group scopes have been revoked; only active leaf and exact Repeat/root
    # scopes remain. All other checked fields, digest and receipts are coherent.
    scopes = tuple(t.Scope(ref, (ref,)) for ref in refs) + (
        t.Scope(t.ScopeRef(7, "rep"), refs[1:]), t.Scope(t.ScopeRef(7, "root"), refs))
    forged = replace(prior, occurrences=forged_leaves, scopes=scopes)
    blocked(drop_old_scope("Opaque v8", trusted(forged), prefix.ref, 8), "clarify")


def test_genuine_repeat_body_partial_survivors_and_new_origin_insert_stay_ordered():
    source = "Opaque three leaf repeats."
    tree = seq("root", [op("prefix", "files", source),
                       repeat("rep", 2, seq("g", [op("a", "notes", source),
                                                  op("b", "calc", source),
                                                  op("c", "mail", source)], source), source)], source)
    prior = proposed(compile_program(program(tree), source, identity(source, 7)),
                     ["files", "notes", "calc", "mail", "notes", "calc", "mail"])
    pfx, a1, b1, c1, a2, b2, c2 = (o.ref for o in prior.occurrences)
    s8 = "Opaque distinct deletion and insertion."
    h = trusted(prior)
    edits = [{"op": "drop", "scope": b1.wire(), "span": span(s8)},
             {"op": "drop", "scope": a2.wire(), "span": span(s8)},
             {"op": "insert_after", "scope": a1.wire(), "tree": op("a", "settings", s8), "span": span(s8)}]
    p8 = proposed(compile_program(external_program(h, edits), s8, identity(s8, 8), history=h),
                  ["files", "notes", "settings", "mail", "calc", "mail"])
    p9 = proposed(drop_old_scope("Opaque v9", trusted(p8), pfx, 9),
                  ["notes", "settings", "mail", "calc", "mail"])
    assert tuple(o.ref for o in p9.occurrences) == (a1, t.ScopeRef(8, "a"), c1, b2, c2)
