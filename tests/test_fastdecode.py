"""CPU invariants for a separate opt-in GPU experiment. No generated test data dispatch."""

import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from openskydive.fastdecode.archive import verify_portable
from openskydive.fastdecode.availability import available
from openskydive.fastdecode.decisions import matches, measurements, revisions
from openskydive.fastdecode.graph import EXECUTIONS, GraphDecoder, greedy, masks
from openskydive.fastdecode.header import HeaderDecoder, PrefixState
from openskydive.fastdecode.live import (
    PREFIX_ARMS,
    UNOBSERVED_GATES,
    live_arms,
    release_tail,
    verify_final_checks,
    verify_live,
    verify_seed,
)
from openskydive.fastdecode.probe import order, validate_record, verify
from openskydive.fastdecode.replacement import group
from openskydive.paired.archive import archived
from openskydive.paired.protocol import verify_legacy
from openskydive.paired.record import Journal, RecordedQwen
from openskydive.relay.streams import plan


def test_prefill_mask_ignores_left_padding_and_future_kv():
    slots = torch.arange(9)
    pos, m = masks(slots, torch.tensor(2), 5)
    assert pos.tolist() == [[0, 0, 0, 1, 2]]
    assert m["linear_attention"].tolist() == [[False, False, True, True, True]]
    assert m["full_attention"].shape == (1, 1, 5, 9)
    for i in range(5):
        assert m["full_attention"][0, 0, i].nonzero().flatten().tolist() == list(
            range(2, i + 1)
        )
    for i in range(5, 9):
        pos, m = masks(slots, torch.tensor(2), 5, torch.tensor(i))
        assert pos.item() == i - 2
        assert m["linear_attention"] is None
        assert m["full_attention"][0, 0, 0].nonzero().flatten().tolist() == list(
            range(2, i + 1)
        )


TOK = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(str, ids)))


def test_greedy_never_exposes_cancelled_forward_or_terminator():
    ev = threading.Event()
    published = []

    def forward(i):
        if i == 1:
            ev.set()
        return 4 + i

    assert greedy(forward, TOK, {9}, 8, published.append, ev.is_set) == ("4", 1)
    assert published == ["4"]
    assert greedy(lambda i: 1 / 0, TOK, set(), 2, None, ev.is_set) == ("", 0)
    assert greedy(lambda i: i + 3, TOK, {5}, 7, None, None) == ("34", 2)
    assert greedy(lambda i: i + 3, TOK, {5}, 7, lambda _: True, None) == ("3", 1)
    assert greedy(lambda i: i + 3, TOK, {5}, 1, None, None) == ("3", 1)


def test_shape_rejection_and_concurrency_leave_next_request_clean():
    d = GraphDecoder.__new__(GraphDecoder)
    d.lock = threading.Lock()
    d.execution = "graph"
    d.width, d.limit = 4, 2
    d.tok = lambda *a, **kw: SimpleNamespace(input_ids=torch.zeros((1, 5)))
    with d.lock, pytest.raises(RuntimeError, match="already in use"):
        d.generate_stream_json("x", 2)
    with pytest.raises(ValueError, match="token budget"):
        d.generate_stream_json("x", 3)
    with pytest.raises(ValueError, match="expected one prompt"):
        d.generate_stream_json("x", 2)
    assert d.generate_stream_json("x", 2, cancel_check=lambda: True) == ("", 0)
    assert not d.lock.locked() and not d.ids


def test_counterbalance_and_matched_order():
    rows = order("full")
    assert len(rows) == 328
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        assert len({r["text"] for r in group}) == 1
        assert {r["mode"] for r in group} == set(EXECUTIONS)
    assert {r["mode"] for r in rows[:16:4]} == set(EXECUTIONS)


def test_immutable_header_resets_convolution_recurrence_kv_and_positions():
    linear = SimpleNamespace(
        conv_states={0: torch.tensor([2.0])},
        recurrent_states={0: torch.tensor([3.0])},
        has_previous_state={0: True},
        cumulative_length_linear=torch.tensor(128),
    )
    full = SimpleNamespace(
        keys=torch.tensor([4.0]),
        values=torch.tensor([5.0]),
        cumulative_length=torch.tensor(128),
    )
    prefix = PrefixState(SimpleNamespace(layers=[linear, full]))
    frozen = prefix.digest()
    for _ in range(3):
        linear.has_previous_state[0] = False
        for state, seed in prefix.pairs:
            assert state.data_ptr() != seed.data_ptr()
            state.zero_()
        prefix.restore()
        assert linear.has_previous_state == {0: True}
        assert [state.item() for state, _ in prefix.pairs] == [2, 3, 128, 4, 5, 128]
        assert frozen == prefix.digest()
    prefix.pairs[0][1].zero_()
    assert frozen != prefix.digest()


def test_wrong_system_or_length_cannot_use_static_prefix():
    d = HeaderDecoder.__new__(HeaderDecoder)
    d.execution = "header"
    d.header = [1, 2, 3]
    d.prefill = SimpleNamespace(paths={("header", 4): None})
    d.prompt = torch.zeros((1, 6), dtype=torch.long)
    with pytest.raises(ValueError, match="header mismatch"):
        d.stage(torch.tensor([[1, 2, 4, 8]]))
    with pytest.raises(ValueError, match="uncaptured"):
        d.stage(torch.tensor([[1, 2, 3, 6, 9]]))
    assert not d.prompt.any()
    d.stage(torch.tensor([[1, 2, 3, 8]]))
    assert d.prompt[0].tolist() == [1, 2, 3, 8, 0, 0]


@pytest.fixture(scope="module")
def archive():
    return verify_portable("graph02")


def test_preserve_bf16_variation_separately_from_parse_equivalence(archive):
    meta, rows, result = archive
    assert len(meta["interrupts"]) == 6
    assert result["native"]["different_ids"] == []
    for arm in EXECUTIONS[1:]:
        assert set(result[arm]["different_ids"]) == {1, 59, 75}
        assert result[arm]["different_plans"] == []
    for i in range(82):
        paired = [r for r in rows if r["case"] == i]
        assert len({r["raw"].replace(" ", "") for r in paired}) == 1
        assert len({tuple(r["ids"]) for r in paired if r["mode"] != "native"}) == 1


def test_header_changes_separator_spacing_and_never_releases_partial_names():
    meta, rows, result = verify_portable("header02")
    assert result["aligned"]["different_ids"] == [1]
    assert set(result["header"]["different_ids"]) == {1, 47}
    assert all(not v["different_plans"] for v in result.values())
    assert all(
        len({r["raw"].replace(" ", "") for r in rows if r["case"] == i}) == 1
        for i in range(82)
    )
    assert len(meta["startup"]["construction"]["shapes"]) == 38
    for q in rows:
        at = available(q)
        assert at > q["prefixes"][0][0]
        if "|" not in q["raw"]:
            assert at == q["wall_ms"]
    assert available(meta["interrupts"][1]) is None


@pytest.mark.parametrize("field", ["eos", "length", "prefix", "plan", "time", "event"])
def test_bad_decode_evidence_fails_closed(archive, field):
    meta, rows, _ = archive
    row = deepcopy(rows[0])
    if field == "eos":
        row["ids"][-1] = 123
    elif field == "length":
        row["tokens"] -= 1
    elif field == "prefix":
        row["prefixes"][-1][1] = "bad"
    elif field == "plan":
        row["parsed"] = "ZZZ"
    elif field == "time":
        row["cuda"][0]["submitted"] = row["wall_ms"] + 1
    else:
        row["cuda"].pop()
    with pytest.raises(ValueError):
        validate_record(row, meta["startup"]["eos"])


def test_wrong_prompt_on_every_arm_is_not_a_valid_pair(archive):
    meta, rows, _ = archive
    clones = deepcopy(rows)
    for r in clones[:4]:
        r["prompt"] += "!"
    with pytest.raises(ValueError, match="input prompt"):
        verify(meta["manifest"], meta["startup"], clones, meta["interrupts"])


def test_cancelled_output_cannot_replace_next_request(archive):
    meta, rows, _ = archive
    checks = deepcopy(meta["interrupts"])
    checks[1]["ids"][0] += 1
    with pytest.raises(ValueError, match="cache after interruption"):
        verify(meta["manifest"], meta["startup"], rows, checks)


@pytest.fixture(scope="module")
def live():
    _, rows, _ = archived("speed01")
    return {r["run"]: r for r in rows}


@pytest.mark.parametrize(
    "field",
    ["early", "demand", "eos", "length", "vocabulary", "binding", "false_cancel"],
)
def test_live_timing_or_token_tamper_rejected(live, field):
    row = deepcopy(live["r01-c008-graph_stream"])
    q = row["decoding"][0]
    ids = row["timings"]["ids"]
    if field == "early":
        q["prefixes"][0][0] = q["start"]
    elif field == "demand":
        row["demands"][1][2] = "B"
    elif field == "eos":
        ids[-1] = 123
    elif field == "length":
        ids.pop()
    elif field == "vocabulary":
        ids[0] = 248320
    elif field == "binding":
        row["bindings"].append({"version": 1})
    else:
        q["cancelled"] = True
    with pytest.raises(ValueError):
        verify_live(row)


def test_early_cancel_and_action_timing_are_separate(live):
    trials = list(live.values())
    pair = matches(trials, "eager_stream", "graph_stream")
    assert pair["counts"]["completed"] == pair["counts"]["same_valid_plan"] == 4
    assert pair["counts"]["cancelled_either"] == 2
    item = live["r01-c025-graph_stream"]
    data = measurements([item])
    assert data["counts"]["early_timer"] == 1 and data["early_prior_input"] == []
    assert data["ms"]["submit_to_issue"]["n"] == 1
    assert (
        data["ms"]["submit_to_issue"]["p50_p95"][0] == item["revision_to_new_action_ms"]
    )
    assert data["ms"]["first_open_accepted"]["p50_p95"][0] > item["first_action_ms"]


def test_publishing_a_longer_prefix_does_not_imply_an_extra_action(live):
    delta = revisions(list(live.values()), "eager_stream", "graph_stream")
    assert delta["n"] == 2
    assert delta["differences"]["published"] > 0
    assert delta["differences"]["consumed"] == delta["differences"]["issued"] == 0
    assert sum(delta["at_or_after_replacement"].values()) == 0


@pytest.fixture(scope="module")
def browser_prefix():
    return archived("prefix01")


def test_a_correct_last_window_can_still_fail_the_ordered_visits(browser_prefix):
    _, rows, summary = browser_prefix
    assert live_arms(rows) == PREFIX_ARMS
    r = next(r for r in rows if r["run"] == "r01-c025-header_stream")
    b, c = r["boundaries"][:2]
    assert b["at"] < 30 < r["requests"][1]["submitted_at"] < c["at"]
    assert r["last_window"] == r["task"]["visits"] == "F"
    assert r["opened"] == "DF"
    assert not r["success"] and not r["strict"] and r["obsolete_inputs"] == 0
    assert summary["decode"]["header_stream"]["prior_actions_early"] == [r["run"]]
    risk = group([r])
    assert (
        risk["overlapping_timer_replacement"]
        == risk["sub30_prior_to_timer_revision"]
        == 1
    )
    assert risk["sub30_pass"] == risk["at_or_after_timer_replacement"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        live_arms([r])


@pytest.mark.parametrize("field", ["digest", "shape", "path", "size", "warmup"])
def test_prefix_cache_trace_is_bound_to_each_decode(browser_prefix, field):
    meta, rows, _ = deepcopy(browser_prefix)
    r = next(r for r in rows if r["mode"] == "header_stream")
    if field == "digest":
        meta["postflight"]["seed_after"] = "0" * 64
    elif field == "shape":
        meta["startup"]["graph"]["shapes"].pop()
    elif field == "path":
        r["timings"]["prefills"][0] = ["graph", None]
    elif field == "size":
        r["timings"]["prefills"][0] = ["header", 192]
    else:
        meta["warmup_trials"].pop()
    with pytest.raises(ValueError):
        verify_seed(meta, rows)


@pytest.fixture(scope="module")
def heldout_prefix():
    return archived("prefixheldout01")


def test_formal_early_dispatch_costs_and_unmeasured_gates(heldout_prefix):
    _, rows, summary = heldout_prefix
    assert len(rows) == 192
    failures = [r for r in rows if not r["success"]]
    assert len(failures) == 4
    for r in failures:
        assert r["mode"] == "header_stream" and r["case"] == 109
        assert r["opened"] == "AKDH" and r["task"]["visits"] == "KDH"
        assert r["boundaries"][0]["at"] < 30 < r["requests"][1]["submitted_at"]
        assert r["requests"][1]["submitted_at"] < r["boundaries"][1]["at"]
        assert not r["obsolete_inputs"] and r["last_window"] == "H"
    events = summary["partial_releases_after_eos"]
    assert {e["run"] for e in events} == set(UNOBSERVED_GATES)
    for e in events:
        assert e["plan"] == "DFEAC" and e["released"] == "DFEA"
        assert e["evidence"] == "gate_unobserved"
        assert e["model_end"] < e["replacement"] <= e["invalidated"] < e["language_end"]
        record = next(r for r in rows if r["run"] == e["run"])
        assert record["opened"] == "D"
        assert [g for _, _, g in record["demands"] if g] == ["D"]
        changed = deepcopy(record)
        changed["decoding"][0]["published"].pop()
        with pytest.raises(ValueError, match="unverified partial"):
            verify_live(changed)


def test_prospective_checks_from_real_qwen_and_browser():
    meta, rows, scores = archived("prefix02")
    assert meta["manifest"]["final_checks"] is True
    assert len(rows) == 16 and all(r["success"] for r in rows)
    assert sum(r["strict"] for r in rows) == 8
    assert not scores.get("partial_releases_after_eos")
    traces = [t for r in (*meta["warmup_trials"], *rows) for t in r["decoding"]]
    assert len(traces) == 28 and sum(len(t["final_checks"]) for t in traces) == 60
    blocked = [t for t in traces if any(c[2] for c in t["final_checks"])]
    assert len(blocked) == 4
    for r in rows:
        if r["case"] == 25:
            t = r["decoding"][0]
            assert t in blocked and t["cancelled"] and not t["published"]
            assert t["end"] <= t["final_checks"][0][0]
            assert r["opened"] == "F"
            corrupted = deepcopy(r)
            corrupted["decoding"][0]["final_checks"][0][2] = False
            with pytest.raises(ValueError):
                verify_live(corrupted)
    meta["manifest"].pop("final_checks")
    with pytest.raises(ValueError, match="unrecognized recorder"):
        verify_final_checks(meta, rows)


def simulated_release(stream, after):
    """Use the real Relay publisher, deterministic time and a CPU decoder stub."""
    journal = Journal()
    journal.at = iter(range(100)).__next__
    cancel = threading.Event()
    first = {"status": "complete", "invalidated_at": None, "error": ""}
    row = {"run": "simulated", "requests": [first], "decoding": journal.decoding}

    def stop():
        row["requests"].append({"submitted_at": journal.at()})
        cancel.set()
        first.update(status="cancelled", invalidated_at=journal.at())

    def generate(prompt, limit, callback, cancelled):
        raw = "邮件|相机|日历"
        if callback:
            for i in range(1, len(raw) + 1):
                callback(raw[:i])
        if after == 0:
            stop()
        return raw, len(raw)

    model = RecordedQwen(
        SimpleNamespace(
            tok=SimpleNamespace(apply_chat_template=lambda *args, **kw: "prompt"),
            generate_stream_json=generate,
        ),
        journal,
        1,
    )

    def send(goal):
        out = model.row["published"]
        out.append([journal.at(), goal])
        if len(out) == after:
            stop()

    plan(model, "test", stream, send, model.final_gate(cancel.is_set))
    first["language"] = [0, journal.at()]
    return row, model.row


@pytest.mark.parametrize(
    "stream,after,expected",
    [
        (False, 0, [True]),
        (False, 1, [False, False, True, True]),
        (False, 2, [False, False, False, True]),
        (False, 3, [False] * 4),
        (False, None, [False] * 4),
        (True, None, [False, False]),
        (True, 2, [True]),
    ],
)
def test_final_checks_track_the_publisher_and_skip_forward_checks(
    stream, after, expected
):
    row, q = simulated_release(stream, after)
    assert [v for _, _, v in q["final_checks"]] == expected
    detail = release_tail(row, q)
    verify_legacy(q, stream, interrupted_tail=detail is not None)
    if not stream and after in (1, 2):
        assert detail["evidence"] == "cancel_checked"
        assert detail["released"] == "DFE"[:after] and detail["plan"] == "DFE"
    else:
        assert detail is None
    meta = {
        "manifest": {"suite": "speed-pilot", "final_checks": True},
        "warmup_trials": [],
    }
    verify_final_checks(meta, [row])
    del q["final_checks"]
    with pytest.raises(ValueError, match="manifest"):
        verify_final_checks(meta, [row])


@pytest.mark.parametrize(
    "change",
    [
        "erase",
        "skip",
        "unblock",
        "reorder",
        "too_early",
        "late",
        "wrong",
        "uncancel",
        "pre_eos",
        "missing",
        "null",
    ],
)
def test_missing_or_false_terminal_checks_cannot_authorize_releases(change):
    row, q = simulated_release(False, 1)
    checks = q["final_checks"]
    if change == "erase":
        del q["final_checks"]
    elif change == "skip":
        checks.pop()
    elif change == "unblock":
        checks[-1][2] = False
    elif change == "reorder":
        checks[:2] = checks[:2][::-1]
    elif change == "too_early":
        checks[1][2] = True
    elif change == "late":
        q["published"][0][0] = checks[-1][1]
    elif change == "wrong":
        q["published"][0][1] = "A"
    elif change == "uncancel":
        row["requests"][0]["status"] = "complete"
    elif change == "pre_eos":
        row["requests"][1]["submitted_at"] = q["end"] - 1
    elif change == "missing":
        checks.clear()
    else:
        q["final_checks"] = None
    with pytest.raises(ValueError):
        release_tail(row, q)
