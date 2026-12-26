from collections import Counter, defaultdict
from itertools import combinations

from openskydive.duplex.learned_navigation_data import (
    MAX_PLAN, SPLITS, candidates, generate_sources, split_manifest,
)


def test_frozen_split_mother_sources_and_exact_text_do_not_leak():
    corpus = generate_sources()
    assert split_manifest(corpus) == split_manifest(generate_sources())
    for (a, x), (b, y) in combinations(corpus.items(), 2):
        assert {s.skeleton for s in x}.isdisjoint(s.skeleton for s in y)
        assert {s.realization_family for s in x}.isdisjoint(s.realization_family for s in y)
        assert {s.text for s in x}.isdisjoint(s.text for s in y)
    for split, rows in corpus.items():
        assert Counter(s.semantic_label for s in rows) == Counter(SPLITS[split])


def test_formal_plan_truth_mutations_and_same_bag_counterfactuals():
    for cases in generate_sources().values():
        wrong_same_bag = 0
        for case in cases:
            rows = candidates(case)
            assert len({p.plan for p in rows}) == len(rows)
            assert 1 <= len(rows) <= (9 if case.expected else 8)
            assert all(1 <= len(p.plan) <= MAX_PLAN for p in rows)
            if case.semantic_label == "explicit":
                exact = [p.plan for p in rows if p.label == "exact"]
                assert exact == [case.expected]
                assert all(p.label == "wrong" for p in rows if p.plan != case.expected)
                wrong_same_bag += sum(p.label == "wrong" and Counter(p.plan) == Counter(case.expected) for p in rows)
            else:
                assert not case.expected and all(p.label == "unresolved" for p in rows)
        assert wrong_same_bag > 0


def test_context_counterfactual_same_source_and_same_plan_different_validity():
    for cases in generate_sources().values():
        groups = defaultdict(list)
        for s in cases:
            groups[s.skeleton].append(s)
        paired = [rows for rows in groups.values() if len(rows) == 2]
        assert paired
        for a,b in paired:
            valid, invalid = (a,b) if a.context == "valid" else (b,a)
            assert valid.text == invalid.text and invalid.context != "valid"
            assert valid.expected == invalid.plausible and valid.expected
            assert any(p.label == "exact" and p.plan == valid.expected for p in candidates(valid))
            assert any(p.label == "unresolved" and p.plan == valid.expected for p in candidates(invalid))
