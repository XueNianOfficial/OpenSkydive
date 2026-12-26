"""CPU controls for the frozen language experiment. No model is required here."""

from collections import Counter
from copy import deepcopy
from itertools import pairwise

import pytest

from openskydive.navigation import ARMS, FIXTURES, WARM, examples, inputs, plan
from openskydive.navigation.archive import archived
from openskydive.navigation.audit import check_row, verify
from openskydive.navigation.replay import document
from openskydive.navigation.routes import Reply, control, reference, request, route
from openskydive.navigation.score import decision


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


def test_raw_alignment_is_only_a_diagnostic():
    for cohort, key, arm, expected in [
        ("spent64", "H05", "symbolic", "binding_failure"),
        ("revision56", "h19", "chinese", "wrong_ready"),
    ]:
        example = examples(cohort)[key]
        raw = reference(arm, example)
        reply = Reply(raw)
        out = route(arm, reply, example.source)
        d = decision(
            {
                "arm": arm,
                "decode": {**reply.call, "raw": raw, "tokens": 1},
                "result": out,
            },
            example,
        )
        assert d["raw_matches"] and d["outcome"] == expected
        assert not d["reference_control"]["reference_accepted"]


def test_reply_never_interpreted_as_markup():
    assert "</script><img" not in document({"raw": "</script><img src=x>"})


@pytest.fixture(scope="module")
def recorded():
    return archived("navigation01")


@pytest.mark.parametrize(
    "cohort, counts",
    [
        ("spent64", [(64, 22, 3, 21), (62, 17, 5, 24), (62, 19, 2, 17), (0, 0, 0, 0)]),
        (
            "revision56",
            [(56, 19, 4, 25), (46, 7, 4, 24), (46, 6, 3, 20), (24, 24, 0, 0)],
        ),
    ],
)
def test_historical_model_outcomes_remain_separate(recorded, cohort, counts):
    meta, rows, scores = recorded
    assert meta["finish"] == {"trials": 480, "warmups": 4, "calls": 364}
    assert sum(r["decode"]["tokens"] for r in rows if r["decode"]) == 2844
    for a, (calls, correct, wrong, other) in zip(ARMS, counts, strict=True):
        s = scores[cohort][a]
        x = s["groups"]["explicit"]["outcomes"]
        y = s["groups"]["nonexplicit"]["outcomes"]
        assert (
            s["decodes"],
            x.get("correct", 0),
            x.get("wrong_ready", 0),
            y.get("nonexplicit_ready", 0),
        ) == (calls, correct, wrong, other)
        assert s["ms"]["request_to_result_with_decode"]["n"] == calls
        assert s["ms"]["correct_request_to_ready"]["n"] == correct
        assert not s["ms"]["first_non_eos_from_request"]["under_30_ms"]
        assert not s["ms"]["request_to_result_with_decode"]["under_30_ms"]
        assert not s["pressure"]


def test_matching_repetition_can_fail_and_omission_can_pass(recorded):
    _, rows, scores = recorded
    complete = scores["spent64"]["complete"]
    assert complete["matches_lost"] == ["H05", "H18", "H32", "H53"]
    assert complete["wrong_ready_with_rejected_reference"] == ["H22", "H46"]
    assert complete["raw_matches"] == 23 and complete["reference_accepted"] == 20
    h19 = next(r for r in rows if r["id"] == "h19" and r["arm"] == "chinese")
    assert h19["decode"]["raw"] == "设置 | 终端"
    assert [s[:2] for s in h19["result"]["steps"]] == [
        ["open", "settings"],
        ["open", "terminal"],
        ["memorize", "常用"],
    ]
    assert scores["revision56"]["chinese"]["cases"]["h19"]["outcome"] == "wrong_ready"


@pytest.mark.parametrize("target", ["raw", "ids", "input_ids"])
def test_tokenizer_reconstruction_checks_both_directions(recorded, target):
    # CPU stub checks that the evidence is actually passed to both tokenizer
    # operations. The optional --tokens audit runs the pinned local tokenizer.
    from openskydive.navigation.audit import check_decode

    _, rows, _ = recorded
    d = deepcopy(rows[0]["decode"])
    truth = rows[0]["decode"]

    class Tok:
        def encode(self, prompt, *, add_special_tokens):
            assert not add_special_tokens and prompt == truth["prompt"]
            return truth["input_ids"]

        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens
            return truth["raw"] if ids == truth["ids"][:-1] else "different"

    check_decode(d, rows[0]["wall_ms"], Tok())
    if target == "raw":
        d["raw"] += "!"
    else:
        d[target][0] += 1
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        check_decode(d, rows[0]["wall_ms"], Tok())


@pytest.mark.parametrize(
    "corrupt",
    [
        "request",
        "prompt",
        "result",
        "source",
        "missing",
        "limit",
        "nan",
        "clock",
        "event",
        "eos",
        "early_eos",
        "id",
        "board",
        "peak",
        "wall",
        "extra",
        "identity",
        "negative_telemetry",
        "boolean_clock",
        "typed_step",
        "unrecorded_order",
    ],
)
def test_whole_route_audit_rejects_unlinked_evidence(recorded, corrupt):
    _, rows, _ = recorded
    idx = next(
        i
        for i, r in enumerate(rows)
        if r["decode"]
        and r["decode"]["tokens"] >= 2
        and r["decode"]["tokens"] < r["decode"]["limit"]
    )
    if corrupt in ("source", "identity"):
        idx = next(
            i
            for i, r in enumerate(rows)
            if r["id"] == "H16" and r["arm"] == "contextual"
        )
    if corrupt == "typed_step":
        idx = next(
            i for i, r in enumerate(rows) if r["id"] == "H05" and r["arm"] == "chinese"
        )
    item = plan()[idx]
    source = inputs()[item["cohort"], item["id"]]
    r = deepcopy(rows[idx])
    d = r["decode"]
    if corrupt == "request":
        r["request"]["text"] += "!"
    elif corrupt == "prompt":
        d["prompt"] += "!"
    elif corrupt == "result":
        r["result"]["reason"] += "!"
    elif corrupt == "source":
        r["decode"] = deepcopy(next(x["decode"] for x in rows if x["decode"]))
    elif corrupt == "missing":
        r["decode"] = None
    elif corrupt == "limit":
        d["limit"] += 1
    elif corrupt == "nan":
        d["cuda"][0]["cuda_ms"] = float("nan")
    elif corrupt == "clock":
        d["checks"][1] = d["cuda"][0]["start"] - 0.1
    elif corrupt == "event":
        d["cuda"].pop()
    elif corrupt == "eos":
        d["ids"][-1] = 0
    elif corrupt == "early_eos":
        d["ids"][0] = 248044
    elif corrupt == "id":
        d["input_ids"][0] = True
    elif corrupt == "board":
        r["board"] = []
    elif corrupt == "peak":
        r["peak_alloc_mib"] = float("inf")
    elif corrupt == "wall":
        r["wall_ms"] = d["end"] - 1
    elif corrupt == "extra":
        r["expected"] = []
    elif corrupt == "negative_telemetry":
        r["board"][0][3] = -1.0
    elif corrupt == "boolean_clock":
        d["cuda"][0]["cuda_ms"] = True
    elif corrupt == "typed_step":
        r["result"]["steps"].pop()
    elif corrupt == "unrecorded_order":
        d["cuda"][0]["other"] = 0
    else:
        r["request"]["context"]["invalidated_at"] = 23
    with pytest.raises(ValueError):
        check_row(r, item, source)


@pytest.mark.parametrize(
    "corrupt",
    [
        "reorder",
        "warm",
        "startup",
        "calls",
        "model",
        "script",
        "admission",
        "seed",
        "revision",
        "units",
        "format",
        "load",
    ],
)
def test_wrong_protocol_rejected(recorded, corrupt):
    base, original, _ = recorded
    meta = deepcopy(base)
    rows = original.copy()
    if corrupt == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif corrupt == "warm":
        meta["warmups"].pop()
    elif corrupt == "startup":
        meta["startup"]["prefix_callback"] = True
    elif corrupt == "calls":
        meta["finish"]["calls"] -= 1
    elif corrupt == "model":
        meta["manifest"]["shards"].clear()
    elif corrupt == "script":
        meta["startup"]["collector"].clear()
    elif corrupt == "admission":
        meta["manifest"]["idle"][-3][1] = 16
    elif corrupt == "revision":
        meta["manifest"]["backbone"]["revision"] = "unknown"
    elif corrupt == "units":
        meta["manifest"]["board_fields"].reverse()
    elif corrupt == "format":
        meta["format"] = "v0"
    elif corrupt == "load":
        meta["startup"]["load_ms"] = float("inf")
    else:
        meta["manifest"]["order_seed"] += 1
    with pytest.raises(ValueError):
        verify(meta, rows)
