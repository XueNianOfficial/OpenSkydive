from itertools import combinations
from openskydive.duplex.listwise_navigation_protocol import allocate, candidate_lists, gold_plan, manifest, spec, EXTERNAL


def test_disjoint_frozen_formal_mother_allocation_and_caps():
    a=allocate()
    assert manifest(a)==manifest(allocate())
    assert [len(x) for x in a.values()]==[400,160,280]
    for x,y in combinations(a.values(),2):
        assert {m.id for m in x}.isdisjoint(m.id for m in y)
    counts=manifest(a)
    assert [v["expected_sources_before_review_and_dedup"] for v in counts.values()]==[884,176,308]
    assert all(v["expected_sources_before_review_and_dedup"]<=cap
               for v,cap in zip(counts.values(),spec()["maximum_source_rows"]))


def test_formal_mother_gold_and_context_pairs():
    for group in allocate().values():
        for m in group:
            g=gold_plan(m)
            if g is not None:
                assert 1<=len(g)<=8
            if m.family=="GROUP_REPEAT":
                assert g==m.roles*m.n
            if m.family=="TEMPORAL_NEG":
                assert g==m.roles[::-1]
            if m.family=="EXCLUDE":
                assert m.roles[2] not in g
            if m.family=="LOCAL_FULL_RESET":
                assert g==m.roles[2:]
            if m.family in EXTERNAL:
                assert g is not None and gold_plan(m,context_valid=False) is None
            if m.family.startswith("AMB_") or m.family in ("OUTSIDE","UNRESOLVED_OLD"):
                assert g is None


def test_ambiguous_unordered_family_canonicalized():
    for split in allocate().values():
        for m in split:
            if m.family=="AMB_ORDER":
                assert tuple(sorted(m.roles))==m.roles
            if m.family=="AMB_CHOICE":
                assert tuple(sorted(m.roles[1:]))==m.roles[1:]


def test_frozen_candidate_lists_and_missing_gold_context_pairs():
    for group in allocate().values():
        for m in group:
            gold=gold_plan(m)
            lists=candidate_lists(m)
            assert len(lists)==(2 if gold else 1)
            for q in lists:
                assert len(q.plans)==8 and len(set(q.plans))==8 and len(q.mutations)==8
                assert all(1<=len(plan)<=8 for plan in q.plans)
            if gold:
                assert lists[0].plans[lists[0].target]==gold
                assert lists[1].target==8 and gold not in lists[1].plans
            else:
                assert lists[0].target==8
            if m.family in EXTERNAL:
                invalid,=candidate_lists(m,context_valid=False)
                assert invalid.plans==lists[0].plans and invalid.target==8
