from collections import Counter
from pathlib import Path
import json

import pytest

from openskydive.duplex.listwise_navigation_data import developer_corpus, developer_templates, instantiate


def test_reviewed_train_and_development_exact_counts_and_hashes():
    sources,report=developer_corpus()
    frozen = Path(__file__).resolve().parents[1] / "research" / "duplex_listwise_developer_data_manifest.json"
    assert report == json.loads(frozen.read_text(encoding="utf-8"))
    assert report["train"]["sources"]==834 and report["development"]["sources"]==161
    assert report["train"]["source_data_sha256"]=="ca41644ba516b899e4ebc3956b3cce4713ddbe672e13770a65026b79244ee43f"
    assert report["development"]["source_data_sha256"]=="9ceb53dcbf211df2dffa5bbc33a896db4e919099cc50a92e12fe87136973b011"
    assert report["train"]["formal_mothers_used"]==375 and report["development"]["formal_mothers_used"]==145
    assert report["train"]["templates_used"]==80 and report["development"]["templates_used"]==32
    assert not report["train"]["duplicate_rows_removed"] and not report["development"]["cross_split_text_collision_rows_removed"]
    assert {s.text for s in sources["train"]}.isdisjoint(s.text for s in sources["development"])
    assert {s.mother for s in sources["train"]}.isdisjoint(s.mother for s in sources["development"])


def test_split_keys_cannot_relabel_a_reviewed_template():
    authors = developer_templates()
    for split, groups in (
        ("development", {"C": authors["A"]}),
        ("development", {"C": authors["C"] + authors["B"][:1]}),
        ("train", {"A": authors["B"], "B": authors["A"]}),
    ):
        with pytest.raises(ValueError, match="Template author role"):
            instantiate(split, groups)


def test_reviewed_template_rules_and_context_lists_are_not_augmented_from_d():
    templates=developer_templates()
    assert set(templates)=={"A","B","C"}
    assert [len(templates[k]) for k in ("A","B","C")]==[42,38,32]
    ids={t.id for rows in templates.values() for t in rows}
    assert not ids.intersection({"A23","A42","B14","B18","B22","B23","B25","B26","B45","C03","C32"})
    sources,_=developer_corpus()
    for split,rows in sources.items():
        seen={}
        for s in rows:
            if s.family.startswith("EXTERNAL"):
                key=(s.mother,s.author,s.text)
                seen.setdefault(key,[]).append(s)
            if s.label=="explicit":
                assert len(s.lists)==2 and s.lists[0].target<8 and s.lists[1].target==8
            else:
                assert len(s.lists)==1 and s.lists[0].target==8
        for pair in seen.values():
            assert len(pair)==2
            valid,invalid=sorted(pair,key=lambda s:s.context_kind!="valid")
            assert valid.lists[0].plans==invalid.lists[0].plans and invalid.label=="unresolved_context"
