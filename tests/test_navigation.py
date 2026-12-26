"""CPU controls for the frozen language experiment. No model is required here."""

from collections import Counter
from itertools import pairwise

import pytest

from openskydive.navigation import ARMS, FIXTURES, WARM, examples, inputs, plan
from openskydive.navigation.routes import Reply, control, reference, request, route


def test_source_only_four_arm_latin_order():
    jobs = plan()
    assert len(jobs) == 480 and len(inputs()) == 120
    assert jobs[0] == {
        "run": "n0001",
        "cohort": "spent64",
        "id": "H16",
        "arm": "chinese",
    }
    assert all(set(j) == {"run", "cohort", "id", "arm"} for j in jobs)
    for c in FIXTURES:
        rows = [j for j in jobs if j["cohort"] == c]
        assert len(rows) == len(examples(c)) * 4
        assert Counter(j["id"] for j in rows) == {i: 4 for i in examples(c)}
        for first in range(0, len(rows), 16):
            group = rows[first : first + 16]
            for j in range(4):
                assert {x["arm"] for x in group[j::4]} == set(ARMS)
            pairs = []
            for i in range(0, 16, 4):
                assert len({x["id"] for x in group[i : i + 4]}) == 1
                pairs.extend(pairwise(x["arm"] for x in group[i : i + 4]))
            assert len(set(pairs)) == 12
        assert all(
            set(request(e.source)) == {"text", "context"} for e in examples(c).values()
        )


@pytest.mark.parametrize(
    "cohort,admitted,accepted",
    [
        ("spent64", (64, 62, 62, 0), (27, 20, 20, 0)),
        ("revision56", (56, 46, 46, 24), (23, 7, 7, 24)),
    ],
)
def test_reference_injection_separate_from_source_admission(cohort, admitted, accepted):
    for a, n, correct in zip(ARMS, admitted, accepted, strict=True):
        controls = [control(a, e) for e in examples(cohort).values()]
        assert sum(r["source_admitted"] for r in controls) == n
        assert sum(r["reference_accepted"] is True for r in controls) == correct
        assert all(
            (r["reference"] is None) == (r["reference_accepted"] is None)
            for r in controls
        )


def test_original_repeats_context_and_memory_handling():
    spent = examples("spent64")
    assert spent["H16"].source.context.invalidated_at is None
    assert spent["H11"].source.context.validated()
    assert not spent["H26"].source.context.validated()
    assert not spent["H37"].source.context.validated()
    assert (
        "Unverified"
        in control("contextual", spent["H11"], withhold_identity=True)["result"][
            "reason"
        ]
    )
    assert reference("symbolic", spent["H05"]) == "OPEN:CALC|OPEN:CALC|OPEN:CALC"
    assert not control("complete", spent["H05"])["reference_accepted"]
    h19 = control("chinese", examples("revision56")["h19"])
    assert [s[0] for s in h19["result"]["steps"]] == ["open", "memorize"]
    assert not h19["reference_accepted"]
    with pytest.raises(ValueError):
        reference("chinese", spent["H02"])


@pytest.mark.parametrize("arm", ARMS)
def test_a_complete_looking_truncation_never_emits_steps(arm):
    raw = "OPEN:MAIL|OPEN:CALENDAR"
    if arm == "chinese":
        raw = "邮件|日历"
    elif arm != "symbolic":
        raw = f"PLAN\n{raw}\nEND"
    ok = Reply(raw)
    assert route(arm, ok, WARM)["status"] == "ready"
    assert ok.call["limit"] == (64 if arm == "chinese" else 96)
    truncated = route(arm, Reply(raw, ok.call["limit"]), WARM)
    assert truncated["status"] == "invalid" and not truncated["steps"]
