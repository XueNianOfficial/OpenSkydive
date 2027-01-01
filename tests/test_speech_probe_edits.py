import itertools

import pytest

from openskydive.speech_intent.probe_edits import edit_counts, edit_kind
from openskydive.speech_intent.train_data import corruptions


@pytest.mark.parametrize(("text", "expected"), [
    ("先，按住！a1", "unchanged"), ("先按a1", "deletion"), ("先案住a1", "substitution"),
    ("先按住它a1", "insertion"), ("先案a1", "mixed"), (None, "missing"), ("？！", "missing"),
])
def test_transcript_groups(text, expected):
    assert edit_kind("先按住Ａ１", text) == expected


def test_tie_substitution_then_deletion_then_insertion():
    assert edit_counts("按住", "住按") == {"substitution": 2, "deletion": 0, "insertion": 0}
    assert edit_counts("反复反复", "反复")["deletion"] == 2
    assert edit_counts("按住", "") == dict(insertion=0, substitution=0, deletion=0)
    with pytest.raises(ValueError):
        edit_kind("…", "按住")


def test_counts_attain_minimum_distance():
    words = ["".join(w) for n in range(1, 5) for w in itertools.product("按住", repeat=n)]
    for left, right in itertools.product(words, repeat=2):
        last = list(range(len(right) + 1))
        for i, a in enumerate(left, 1):
            row = [i]
            for j, b in enumerate(right, 1):
                row.append(min(row[-1]+1, last[j]+1, last[j-1]+(a != b)))
            last = row
        c = edit_counts(left, right)
        assert sum(c.values()) == last[-1]
        assert c["insertion"] - c["deletion"] == len(right) - len(left)


def test_corruptions_use_fixed_midpoint_tie_order():
    assert corruptions("「按它手」") == {"normalized": "按它手", "deleted": "按手", "substituted": "暗它手"}
    assert corruptions("保持") == {"normalized": "保持", "deleted": "保"}
