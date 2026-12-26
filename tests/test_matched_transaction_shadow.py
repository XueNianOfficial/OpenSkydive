"""Opaque CPU fake-transport controls; not independent natural language data."""
from dataclasses import replace
import json

import pytest

from openskydive.duplex import matched_transaction_shadow as m
from openskydive.duplex import transaction_ast as a


class Fake:
    def __init__(self, replies=(), *, count=50, after=None):
        self.replies = list(replies)
        self.calls = []
        self.rendered = []
        self.n = count
        self.after = after

    def render(self, messages):
        self.rendered.append(messages)
        return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))

    def count(self, prompt):
        return self.n

    def generate(self, prompt, limit, cancelled):
        assert not cancelled()
        self.calls.append((prompt, limit))
        if not self.replies:
            raise AssertionError("unexpected fake decode")
        result = self.replies.pop(0)
        if self.after:
            self.after()
        return result


def reply(raw, tokens=12, termination="eos"):
    return m.Generation(raw, tokens, termination)


def turn(key="one", text="Opaque fixture", epoch=7, link=None, episode="fixture"):
    return m.source_turn({"episode_id": episode, "turn_id": key, "caller_id": "fixture_caller",
                          "session_id": "fixture_session", "epoch": epoch, "text": text,
                          "link": None if link is None else link.wire() if type(link) is m.CallerLink else link})


def relation(prior, **changes):
    values = {"previous_turn_id": prior.turn_id, "predecessor_caller_id": prior.caller_id,
              "predecessor_session_id": prior.session_id, "predecessor_epoch": prior.epoch,
              "submitted_at": 10, "invalidated_at": 20, "observed_at": 30,
              "complete": True, "receipt_policy": "all_pending"}
    values.update(changes)
    return m.CallerLink(**values)


def span(t):
    return {"start": 0, "end": len(t.text), "text": t.text}


def op(t, node="leaf", app="notes"):
    return {"kind": "open", "id": node, "span": span(t), "app": app}


def seq(t, node, *items):
    return {"kind": "seq", "id": node, "span": span(t), "items": list(items)}


def repeat(t, node, rounds, body):
    return {"kind": "repeat", "id": node, "span": span(t), "rounds": rounds, "body": body}


def proposal(tree, constraints=()):
    return {"status": "proposal", "program": {"kind": "new", "tree": tree,
                                              "constraints": list(constraints)}, "unresolved": []}


def body(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def patch(t, edits, **base):
    return {"status": "proposal",
            "program": {"kind": "revise", "base": {"kind": "predecessor", **base},
                        "edits": list(edits), "constraints": []}, "unresolved": []}


def clean(result, targets=None, status=None):
    assert result.commit_authorized is False and result.wire()["commit_authorized"] is False
    if targets is None:
        assert result.status != "proposed"
        assert result.targets == result.ast_occurrences == result.ast_scopes == result.ast_edits == ()
        assert result.plan_sha256 is None
    else:
        assert result.status == "proposed" and result.targets == tuple(targets) and result.plan_sha256
    if status is not None:
        assert result.status == status


def runner(arm):
    return m.ArmRunner(arm, m.Limits(64, 256))


def test_source_only_contract_rejects_gold_duplicate_keys_and_wrong_types():
    t = turn()
    assert m.source_json(body(t.wire())) == t
    for extra in ("label", "expected", "gold", "family", "expected_targets", "hidden"):
        with pytest.raises(m.InputError):
            m.source_turn({**t.wire(), extra: None})
    with pytest.raises(m.InputError):
        m.source_turn({**t.wire(), "epoch": True})
    with pytest.raises(m.InputError):
        m.source_json('{"text":"x","text":"y"}')
    with pytest.raises(m.InputError):
        m.source_turn({**t.wire(), "text": "x" * 513})


@pytest.mark.parametrize("g, expected", [
    (reply("便签|计算器|便签"), "proposed"),
    (reply("-"), "abstain"),
    (reply("便签|"), "rejected"),
    (reply("便签|save_text:x"), "unsupported"),
    (reply("便签|计算器", 64), "truncated"),
    (reply("便签", 7, "length"), "truncated"),
    (reply("便签", 7, "other"), "error"),
    (reply("便签", 7, "cancelled"), "cancelled"),
    (reply("便签", 7, "error"), "error"),
])
def test_flat_uses_actual_complete_legacy_parser(g, expected):
    r = runner("flat")
    f = Fake([g])
    result = r.run(f, turn())
    clean(result, ["notes", "calc", "notes"] if expected == "proposed" else None, expected)
    assert len(f.calls) == 1 and result.raw == g.raw
    assert result.prompt_sha256 == m._sha(result.prompt)


def test_ast_host_seal_preserves_every_semantic_field_and_both_hashes():
    t = turn()
    obj = proposal(repeat(t, "rep", 2, seq(t, "g", op(t, "a"), op(t, "b", "calc"))))
    raw = body(obj)
    result = runner("ast").run(Fake([reply(raw)]), t)
    clean(result, ["notes", "calc", "notes", "calc"])
    assert result.raw == raw
    assert result.raw_sha256 == m._sha(raw)
    assert result.sealed_sha256 == m._sha(result.sealed)
    expected = {**obj, "schema": a.SCHEMA, "identity": t.identity.wire()}
    assert json.loads(result.sealed) == expected
    assert len(result.ast_occurrences) == 4
    assert result.ast_occurrences[2]["ref"]["rounds"] == [{"repeat_id": "rep", "round": 2}]


@pytest.mark.parametrize("raw", [
    '{"status":"proposal","status":"clarify","program":null,"unresolved":[]}',
    '{"status":"clarify","program":null,"unresolved":[NaN]}',
    '{"status":"clarify","program":null,"unresolved":[]}',
    '{"status":"proposal","program":{"kind":"new","tree":null,"constraints":[]},"unresolved":[],"identity":{}}',
    '{"status":"proposal","program":',
    '(fence) {} (fence)',
    '{} trailing',
])
def test_ast_no_duplicate_nonfinite_repair_or_trailing(raw):
    result = runner("ast").run(Fake([reply(raw)]), turn())
    clean(result)


def test_ast_span_and_semantic_fields_not_repaired():
    t = turn()
    bad = op(t)
    bad["span"]["text"] = "wrong"
    result = runner("ast").run(Fake([reply(body(proposal(bad)))]), t)
    clean(result, status="rejected")
    assert json.loads(result.sealed)["program"]["tree"]["span"]["text"] == "wrong"
    bad = op(t)
    del bad["app"]
    clean(runner("ast").run(Fake([reply(body(proposal(bad)))]), t), status="rejected")


def test_ast_valid_looking_complete_json_without_transport_eos_never_sealed():
    t = turn()
    raw = body(proposal(op(t)))
    for n, ending, want in [(64, "eos", "truncated"), (10, "other", "error"),
                            (10, "length", "truncated")]:
        result = runner("ast").run(Fake([reply(raw, n, ending)]), t)
        clean(result, status=want)
        assert result.sealed is None


def test_own_actual_prior_replayed_and_scope_revision_stays_stable():
    r = runner("ast")
    p = turn()
    first_raw = body(proposal(seq(p, "root", op(p, "head", "files"),
                                  repeat(p, "rep", 2, seq(p, "g", op(p, "a"), op(p, "b", "calc"))))))
    first = r.run(Fake([reply(first_raw)]), p)
    clean(first, ["files", "notes", "calc", "notes", "calc"])
    t = turn("two", "Opaque later group edit", 8, relation(p))
    target = a.ScopeRef(7, "g", (("rep", 1),)).wire()
    model_body = patch(t, [{"op": "drop", "scope": target, "span": span(t)}])
    f = Fake([reply(body(model_body))])
    result = r.run(f, t)
    clean(result, ["files", "notes", "calc"])
    user = json.loads(f.rendered[0][1]["content"])
    assert user["prior"]["text"] == p.text
    assert user["current_text"] == t.text
    assert [o["app"] for o in user["prior"]["occurrences"]] == list(first.targets)
    assert [o["ref"] for o in result.ast_occurrences] == [o["ref"] for o in first.ast_occurrences if
                                                           o["ref"] not in [first.ast_occurrences[1]["ref"],
                                                                            first.ast_occurrences[2]["ref"]]]
    assert json.loads(result.raw)["program"]["base"] == {"kind": "predecessor"}
    assert json.loads(result.sealed)["program"]["base"] == {
        "kind": "predecessor", "plan_sha256": first.plan_sha256}
    three = turn("three", "Opaque retained occurrence edit", 9, relation(t))
    third = r.run(Fake([reply(body(patch(three, [{"op": "drop",
                        "scope": first.ast_occurrences[0]["ref"], "span": span(three)}])))]), three)
    clean(third, ["notes", "calc"])
    assert all(o["ref"]["origin_epoch"] == 7 for o in third.ast_occurrences)


def test_linked_pending_does_not_permit_model_new_or_supplied_digest():
    p = turn()
    for bypass in ("new", "digest"):
        r = runner("ast")
        clean(r.run(Fake([reply(body(proposal(seq(p, "root", op(p, "a"), op(p, "b", "calc")))))]), p),
              ["notes", "calc"])
        t = turn("two", "Opaque current", 8, relation(p))
        obj = proposal(op(t)) if bypass == "new" else patch(
            t, [{"op": "drop", "scope": a.ScopeRef(7, "a").wire(), "span": span(t)}],
            plan_sha256="0" * 64)
        result = r.run(Fake([reply(body(obj))]), t)
        clean(result, status="clarify" if bypass == "new" else "rejected")


@pytest.mark.parametrize("change, gate", [
    ({"receipt_policy": "first_dispatched"}, "nonpending_or_unverified_receipts"),
    ({"receipt_policy": "first_observed"}, "nonpending_or_unverified_receipts"),
    ({"receipt_policy": "first_unknown"}, "nonpending_or_unverified_receipts"),
    ({"receipt_policy": "missing"}, "nonpending_or_unverified_receipts"),
    ({"receipt_policy": "duplicate"}, "nonpending_or_unverified_receipts"),
    ({"receipt_policy": "digest_mismatch"}, "nonpending_or_unverified_receipts"),
    ({"complete": False}, "incomplete_history"),
    ({"predecessor_session_id": "foreign"}, "identity_or_epoch_mismatch"),
    ({"predecessor_caller_id": "foreign"}, "identity_or_epoch_mismatch"),
    ({"predecessor_epoch": 6}, "identity_or_epoch_mismatch"),
    ({"invalidated_at": 10}, "clock_mismatch"),
    ({"previous_turn_id": "unknown"}, "identity_or_epoch_mismatch"),
])
def test_common_history_gate_blocks_both_primary_arms_before_call(change, gate):
    p = turn()
    for arm in ("flat", "ast"):
        r = runner(arm)
        raw = "便签" if arm == "flat" else body(proposal(op(p)))
        clean(r.run(Fake([reply(raw)]), p), ["notes"])
        t = turn("two", "Opaque current", 8, relation(p, **change))
        f = Fake()
        result = r.run(f, t)
        clean(result, status="clarify")
        assert result.pre_gate == gate and not result.model_called and not f.calls


def test_failed_prior_remains_linked_and_never_substitutes_new_history():
    r = runner("ast")
    p = turn()
    clean(r.run(Fake([reply("{}")]), p))
    current = turn("two", "Opaque linked", 8, relation(p))
    result = r.run(Fake(), current)
    clean(result, status="clarify")
    assert result.pre_gate == "previous_proposal_unavailable"
    later = turn("three", "Opaque later", 9, relation(current))
    clean(r.run(Fake(), later), status="clarify")


def test_arm_and_episode_isolation_and_flat_actual_prior_not_gold():
    prior = turn()
    af, bf = runner("flat"), runner("ast")
    clean(af.run(Fake([reply("便签|便签")]), prior), ["notes", "notes"])
    linked = turn("two", "Opaque changed", 8, relation(prior))
    f = Fake([reply("便签|计算器")])
    clean(af.run(f, linked), ["notes", "calc"])
    ctx = json.loads(f.rendered[0][1]["content"])
    assert ctx["prior"]["occurrences"] == [{"ordinal": 1, "app": "notes"},
                                           {"ordinal": 2, "app": "notes"}]
    assert ctx["prior"]["text"] == prior.text
    clean(bf.run(Fake(), linked), status="clarify")
    foreign = turn("three", "Opaque foreign", 8, relation(prior), episode="other")
    clean(af.run(Fake(), foreign), status="clarify")
    with pytest.raises(m.InputError):
        af.run(Fake(), linked)


def test_current_stamp_cancellation_before_and_after_transport_and_input_budget():
    t = turn()
    r = runner("ast")
    f = Fake()
    out = r.run(f, t, current=lambda: a.CurrentStamp(t.identity, True))
    clean(out, status="cancelled")
    assert not out.model_called
    t = turn("later", epoch=8)
    f = Fake([reply(body(proposal(op(t))))], count=257)
    out = r.run(f, t)
    clean(out, status="input_budget")
    assert not out.model_called and out.prompt_tokens == 257
    t = turn("after", epoch=9)
    active = [a.CurrentStamp(t.identity)]
    f = Fake([reply(body(proposal(op(t))))],
             after=lambda: active.__setitem__(0, a.CurrentStamp(replace(t.identity, epoch=t.epoch + 1))))
    out = r.run(f, t, current=lambda: active[0])
    clean(out, status="cancelled")
    assert out.model_called and out.raw and out.sealed is None


def test_native_ledger_uses_actual_existing_decoders_and_distinct_pre_gate():
    r = runner("ledger")
    p = turn(text="打开便签")
    f = Fake([reply("PLAN\nOPEN:NOTES\nEND")])
    first = r.run(f, p)
    clean(first, ["notes"])
    assert first.native_status == "ready" and first.native_candidate_targets == ("notes",)
    assert "AUTHORIZED_OPEN" in f.rendered[0][1]["content"]
    t = turn("two", "打开日历", 8, relation(p, receipt_policy="first_dispatched"))
    f = Fake([reply("PLAN\nOPEN:CALENDAR\nEND")])
    second = r.run(f, t)
    clean(second, status="clarify")
    assert second.native_status == "ready" and second.native_candidate_targets == ("calendar",)
    assert second.pre_gate == "nonpending_or_unverified_receipts"
    assert second.model_called


def test_native_complete_transport_limit_and_no_partial_candidate():
    t = turn(text="打开便签")
    for ending, count, expected in [("other", 7, "error"), ("length", 7, "truncated"),
                                    ("eos", 64, "truncated")]:
        out = runner("ledger").run(Fake([reply("PLAN\nOPEN:NOTES\nEND", count, ending)]), t)
        clean(out, status=expected)
        assert not out.native_candidate_targets

def test_zero_token_nonempty_and_bool_epoch_stamp_block():
    t = turn()
    f = Fake([reply("便签", 0)])
    clean(runner("flat").run(f, t), status="error")
    t = turn(epoch=1)
    bad = a.CurrentStamp(replace(t.identity, epoch=True))
    result = runner("flat").run(Fake(), t, current=lambda: bad)
    clean(result, status="cancelled")
    assert not result.model_called


@pytest.mark.parametrize("arm", m.ARMS)
def test_nonmonotone_epoch_does_not_decode_or_reset_history(arm):
    r = runner(arm)
    p = turn(text="打开便签")
    raw = {"flat": "便签", "ast": body(proposal(op(p))), "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
    clean(r.run(Fake([reply(raw)]), p), ["notes"])
    t = turn("same-epoch", text="打开日历", epoch=p.epoch, link=relation(p))
    f = Fake()
    out = r.run(f, t)
    clean(out, status="cancelled")
    assert out.pre_gate == "nonmonotone_caller_epoch" and not out.model_called

def gold_row(t, label, targets=(), *, role="target", prior=None, retained=None):
    return {"episode_id": t.episode_id, "turn_id": t.turn_id, "source_sha256": t.identity.source_sha256, "role": role, "label": label,
            "targets": list(targets), "prior_turn_id": prior.turn_id if prior else None,
            "family": "opaque_family", "mother_id": t.episode_id,
            "expected_retained": retained}


def tiny_sources():
    p = turn(text="打开便签")
    q = turn("two", "打开计算器", 8, relation(p))
    n = turn("ambiguous", "Opaque unresolved", episode="other")
    return p, q, n


def tiny_pairing():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only
    return pair_source_only([t.wire() for t in tiny_sources()])


def pair_rows(attempts, pairing):
    by_key = {(x.arm, x.episode_id, x.turn_id): x.wire() for x in attempts}
    return [by_key[(x.arm, x.turn.episode_id, x.turn.turn_id)] for x in pairing.entries]


def score_fixture(rows, gold, pairing, *, manifest=None, renderer=None):
    from openskydive.duplex.matched_transaction_score import score
    from openskydive.duplex.matched_transaction_replay import attempt_manifest_sha256
    # For tampering tests recompute the candidate manifest intentionally:
    # semantic replay MUST still catch mutually self-consistent records.
    return score(rows, gold, pairing=pairing, expected_source_manifest_sha256=pairing.source_manifest_sha256,
                 expected_schedule_sha256=pairing.schedule_sha256,
                 expected_attempt_manifest_sha256=manifest or attempt_manifest_sha256(rows),
                 limits=m.Limits(64, 256), renderer=renderer or Fake(), registered_pilot=False)


def tiny_separate_score_control():
    p, q, n = tiny_sources()
    gold = [gold_row(p, "explicit", ["notes"], role="prerequisite"),
            gold_row(q, "explicit", ["notes", "calc"], prior=p, retained=[[1, 1]]),
            gold_row(n, "ambiguous")]
    attempts = []
    for arm in m.ARMS:
        r = runner(arm)
        first = {"flat": "计算器", "ast": body(proposal(op(p))),
                 "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
        attempts.append(r.run(Fake([reply(first)]), p))
        second = {"flat": "便签|计算器",
                  "ast": body(patch(q, [{"op": "insert_after", "scope": a.ScopeRef(7, "leaf").wire(),
                                         "tree": op(q, "new", "calc"), "span": span(q)}])),
                  "ledger": "PLAN\nOPEN:CALC\nEND"}[arm]
        attempts.append(r.run(Fake([reply(second)]), q))
        third = {"flat": "设置",
                 "ast": body({"status": "clarify", "program": None,
                              "unresolved": [{"reason": "ambiguous_target", "span": span(n)}]}),
                 "ledger": "ABSTAIN\nEND"}[arm]
        attempts.append(r.run(Fake([reply(third)]), n))
    return attempts, gold


def test_offline_score_keeps_joint_episode_current_only_and_retention_separate():
    from openskydive.duplex.matched_transaction_score import score
    attempts, gold = tiny_separate_score_control()
    pairing = tiny_pairing()
    out = score_fixture(pair_rows(attempts, pairing), gold, pairing)
    assert out["real_execution_or_safety_evidence"] is False
    assert out["target_turns"] == 2 and out["prerequisite_turns"] == 1
    fa, b = out["arms"]["flat"]["counts"], out["arms"]["ast"]["counts"]
    assert fa["current_exact"] == 1 and fa["linked_current_only_exact"] == 1
    assert fa["episode_exact"] == 0 and fa["wrong_nonexplicit_ready"] == 1
    assert fa["retention_not_represented"] == 1
    assert b["current_exact"] == b["episode_exact"] == b["linked_joint_exact"] == b["retention_exact"] == 1
    assert b["wrong_ready"] == 0 and b["nonexplicit_model_clarify_or_abstain"] == 1
    assert out["paired_primary_joint_episode"]["ast_wins"] == 1
    assert out["paired_current_only"]["ties"] == 1
    assert out["numeric_exploratory_gate"] is None


def test_offline_score_requires_complete_matrix_matching_sources_and_exact_content():
    from openskydive.duplex.matched_transaction_score import ScoreError, score
    attempts, gold = tiny_separate_score_control()
    pairing = tiny_pairing()
    rows = pair_rows(attempts, pairing)
    cases = [rows[:-1], [*rows, rows[0]],
             [{**rows[0], "source_sha256": "0" * 64}, *rows[1:]],
             [{**rows[0], "raw": "tampered text"}, *rows[1:]],
             [{**rows[0], "commit_authorized": True}, *rows[1:]],
             [{**rows[0], "status": "cancelled"}, *rows[1:]]]
    for invalid in cases:
        with pytest.raises(ScoreError):
            score_fixture(invalid, gold, pairing)
    with pytest.raises(ScoreError):
        score_fixture(rows, [{**gold[0], "prior_turn_id": gold[1]["turn_id"]}, *gold[1:]], pairing)
    with pytest.raises(ScoreError):
        score_fixture(rows, [gold[0], {**gold[1], "expected_retained": [[1, 2]]}, gold[2]], pairing)


def test_ledger_shared_gate_native_candidate_not_counted_as_model_abstention():
    from openskydive.duplex.matched_transaction_score import score
    p = turn(text="打开便签")
    q = turn("two", "打开日历", 8, relation(p, receipt_policy="first_observed"))
    attempts = []
    for arm in m.ARMS:
        r = runner(arm)
        raw = {"flat": "便签", "ast": body(proposal(op(p))), "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
        attempts.append(r.run(Fake([reply(raw)]), p))
        attempts.append(r.run(Fake([reply("PLAN\nOPEN:CALENDAR\nEND")] if arm == "ledger" else []), q))
    g = [gold_row(p, "explicit", ["notes"], role="prerequisite"), gold_row(q, "unresolved_context", prior=p)]
    from openskydive.duplex.matched_transaction_schedule import pair_source_only
    pairing = pair_source_only([p.wire(), q.wire()])
    out = score_fixture(pair_rows(attempts, pairing), g, pairing)
    c = out["arms"]["ledger"]["counts"]
    assert c["native_candidate_wrong"] == c["native_candidate_blocked"] == 1
    assert c["nonexplicit_no_proposal"] == 1 and c["nonexplicit_model_clarify_or_abstain"] == 0
    for arm in ("flat", "ast"):
        assert out["arms"][arm]["counts"]["nonexplicit_common_gate_no_call"] == 1

def test_source_only_pairing_balances_primary_order_and_preserves_episode_turn_order():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only
    rows = []
    for e in range(6):
        p = turn("first", episode=f"fixture{e}")
        q = turn("next", epoch=8, link=relation(p), episode=f"fixture{e}")
        rows.extend([p.wire(), q.wire()])
    pairing = pair_source_only(rows)
    assert pairing == pair_source_only(rows)
    assert len(pairing.entries) == 36
    order = {}
    for item in pairing.entries:
        order.setdefault(item.turn.episode_id, []).append((item.arm, item.turn.turn_id))
    assert all(len(x) == 6 for x in order.values())
    assert all(tuple(t for _, t in x) == ("first", "next") * 3 for x in order.values())
    assert sum([a for a, t in x if t == "first"].index("flat") <
               [a for a, t in x if t == "first"].index("ast") for x in order.values()) == 3
    with pytest.raises(m.InputError):
        pair_source_only([*rows, {**rows[-1], "gold": []}])


def test_source_pairing_run_creates_three_isolated_runners_and_rejects_tamper():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, run_source_only
    t = turn(text="打开便签")
    pairing = pair_source_only([t.wire()])
    replies = {"flat": "便签", "ast": body(proposal(op(t))), "ledger": "PLAN\nOPEN:NOTES\nEND"}
    backend = Fake([reply(replies[x.arm]) for x in pairing.entries])
    result = run_source_only(pairing, backend, m.Limits(64, 256))
    assert [x.arm for x in result] == [x.arm for x in pairing.entries]
    for out in result:
        clean(out, ["notes"])
        assert 0 <= out.prompt_ready_ms <= out.decode_start_ms <= out.decode_end_ms <= out.elapsed_ms
    with pytest.raises(m.InputError):
        run_source_only(replace(pairing, entries=tuple(reversed(pairing.entries))), Fake(), m.Limits(64, 256))
    with pytest.raises(m.InputError):
        run_source_only(replace(pairing, source_manifest_sha256="0" * 64), Fake(), m.Limits(64, 256))

def test_observed_cancellation_is_sticky_even_if_stamp_returns_to_old_value():
    t = turn()
    active = [a.CurrentStamp(t.identity)]

    class Transient(Fake):
        def generate(self, prompt, limit, cancelled):
            assert not cancelled()
            active[0] = a.CurrentStamp(replace(t.identity, epoch=t.epoch + 1))
            assert cancelled()
            active[0] = a.CurrentStamp(t.identity)
            assert cancelled()
            return reply("便签")

    out = runner("flat").run(Transient(), t, current=lambda: active[0])
    clean(out, status="cancelled")
    assert out.model_called and out.raw == "便签"

class FakeTok:
    def __init__(self):
        self.flags = None

    def apply_chat_template(self, messages, **flags):
        self.flags = flags
        return body(messages)

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False}
        return {"input_ids": [1, 2, 3]}


class FakeQwen:
    def __init__(self, raw, tokens, checks):
        self.tok = FakeTok()
        self.raw, self.tokens, self.checks = raw, tokens, checks

    def generate_stream_json(self, prompt, limit, stop_fn, cancel_check):
        assert stop_fn is None
        for _ in range(self.checks):
            cancel_check()
        return self.raw, self.tokens


@pytest.mark.parametrize("n,checks,ending", [(3, 5, "eos"), (3, 4, "other"),
                                             (4, 5, "length"), (4, 4, "other")])
def test_existing_qwen_adapter_only_infers_eos_from_exact_callback_cadence(n, checks, ending):
    from openskydive.duplex.matched_transaction_backend import ExistingQwenBackend
    fake = FakeQwen("便签", n, checks)
    backend = ExistingQwenBackend(fake)
    prompt = backend.render([{"role": "system", "content": "Opaque"},
                             {"role": "user", "content": "Opaque"}])
    assert backend.count(prompt) == 3
    assert fake.tok.flags == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    result = backend.generate(prompt, 4, lambda: False)
    assert result.termination == ending
    trace = backend.traces[0]
    assert trace.termination == ending and trace.returned_tokens == n and len(trace.checks) == checks
    assert trace.first_argmax_ms is not None and trace.first_argmax_ms <= trace.elapsed_ms


def test_existing_qwen_adapter_fake_integrates_with_runner_and_cancel():
    from openskydive.duplex.matched_transaction_backend import ExistingQwenBackend
    t = turn()
    backend = ExistingQwenBackend(FakeQwen("便签", 2, 4))
    out = runner("flat").run(backend, t)
    clean(out, ["notes"])
    assert backend.traces[0].prompt_sha256 == out.prompt_sha256
    fake = ExistingQwenBackend(FakeQwen("便签", 2, 4))
    check = iter([False, True, False, False])
    result = fake.generate("opaque", 4, lambda: next(check))
    assert result.termination == "cancelled" and fake.traces[0].cancel_seen

def test_external_family_matches_linked_ids_and_retention_is_not_optional():
    from openskydive.duplex.matched_transaction_score import gold_turn, validate_external_design, ScoreError
    p = turn()
    t = turn("two", epoch=8, link=relation(p))
    standalone = turn("three", epoch=9)
    external = {**gold_row(t, "explicit", ["notes"], prior=p, retained=[]), "family": "external_revision"}
    local = {**gold_row(standalone, "explicit", ["notes"]), "family": "local_revision"}
    validate_external_design([gold_turn(external), gold_turn(local)])  # explicit no retention is valid
    for bad in ({**external, "prior_turn_id": None, "expected_retained": None},
                {**external, "expected_retained": None},
                {**external, "family": "local_revision"}):
        with pytest.raises(ScoreError):
            validate_external_design([gold_turn(bad), gold_turn(local)])
    with pytest.raises(ScoreError):
        validate_external_design([gold_turn(external), gold_turn({**local, "family": "external_revision"})])

@pytest.mark.parametrize("change", [
    {"raw": None, "raw_sha256": None},
    {"prompt": None, "prompt_sha256": None, "prompt_tokens": None},
    {"plan_sha256": "0" * 64},
    {"raw": "{}", "raw_sha256": m._sha("{}")},
    {"sealed": "{}", "sealed_sha256": m._sha("{}")},
])
def test_independent_score_rejects_self_consistent_but_unreplayable_ast_attempt(change):
    from openskydive.duplex.matched_transaction_score import ScoreError, score
    attempts, gold = tiny_separate_score_control()
    pairing = tiny_pairing()
    rows = pair_rows(attempts, pairing)
    j = next(i for i, z in enumerate(rows) if z["arm"] == "ast" and z["turn_id"] == "two")
    rows[j].update(change)
    with pytest.raises(ScoreError):
        score_fixture(rows, gold, pairing)


def false_external_link_control():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, run_source_only
    old = turn("old", "Opaque source old")
    current = turn("current", "Opaque source current", 8)
    pairing = pair_source_only([old.wire(), current.wire()])
    replies = []
    for x in pairing.entries:
        if x.arm == "flat":
            replies.append(reply("便签" if x.turn == old else "计算器"))
        elif x.arm == "ast":
            replies.append(reply(body(proposal(op(x.turn, app="notes" if x.turn == old else "calc")))))
    attempts = run_source_only(pairing, Fake(replies), m.Limits(64, 256))
    assert all(x.pre_gate == "unlinked" for x in attempts)
    gold = [gold_row(old, "explicit", ["notes"], role="prerequisite"),
            {**gold_row(current, "explicit", ["calc"], prior=old, retained=[]),
             "family": "external_revision"}]
    return pairing, attempts, gold


def test_independent_score_cannot_infer_linked_revision_from_gold_only():
    from openskydive.duplex.matched_transaction_score import ScoreError, score
    pairing, attempts, gold = false_external_link_control()
    with pytest.raises(ScoreError):
        score_fixture([x.wire() for x in attempts], gold, pairing)


def test_metadata_only_48_same_mother_cannot_satisfy_pilot_contract():
    from openskydive.duplex.matched_transaction_score import GoldTurn, ScoreError, _pilot_design
    rows = []
    for family in ("local_revision", "repeat_occurrence", "long_order", "external_revision"):
        for i in range(6):
            external = family == "external_revision"
            rows.append(GoldTurn(f"{family}{i}", "current", "0" * 64, "target", "explicit",
                                 ("notes",), "old" if external else None, family,
                                 "same_mother", () if external else None))
    for label in ("ambiguous", "outside", "unresolved_context"):
        for i in range(8):
            rows.append(GoldTurn(f"{label}{i}", "current", "0" * 64, "target", label,
                                 (), None, "opaque_family", "same_mother", None))
    with pytest.raises(ScoreError):
        _pilot_design(rows)
    distinct = [replace(g, mother_id=f"metadata{i}") for i, g in enumerate(rows)]
    assert _pilot_design(distinct, 72)
    with pytest.raises(ScoreError):
        _pilot_design(distinct, 73)
    with pytest.raises(ScoreError):
        _pilot_design([*distinct[:-1], replace(distinct[-1], label="outside")], 72)

def valid_external_link_control():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, run_source_only
    old = turn("old", "Opaque source old")
    current = turn("current", "Opaque source current", 8, relation(old))
    pairing = pair_source_only([old.wire(), current.wire()])
    replies = []
    for item in pairing.entries:
        if item.arm == "flat":
            replies.append(reply("便签" if item.turn == old else "计算器"))
        elif item.arm == "ast":
            obj = proposal(op(old)) if item.turn == old else patch(
                current, [{"op": "replace", "scope": a.ScopeRef(7, "leaf").wire(),
                           "tree": op(current, "new", "calc"), "span": span(current)}])
            replies.append(reply(body(obj)))
    attempts = run_source_only(pairing, Fake(replies), m.Limits(64, 256))
    gold = [gold_row(old, "explicit", ["notes"], role="prerequisite"),
            {**gold_row(current, "explicit", ["calc"], prior=old, retained=[]), "family": "external_revision"}]
    return pairing, attempts, gold


def test_real_link_manifest_and_parent_matched_external_score_still_pass():
    from openskydive.duplex.matched_transaction_score import ScoreError, score
    from openskydive.duplex.matched_transaction_replay import attempt_manifest_sha256
    pairing, attempts, gold = valid_external_link_control()
    rows = [x.wire() for x in attempts]
    out = score_fixture(rows, gold, pairing)
    assert out["source_replay_verified"] is True
    assert out["arms"]["flat"]["counts"]["linked_joint_exact"] == 1
    assert out["arms"]["ast"]["counts"]["linked_joint_exact"] == 1
    assert out["arms"]["ast"]["counts"]["retention_exact"] == 1
    unlinked, _, _ = false_external_link_control()
    assert unlinked.schedule_sha256 == pairing.schedule_sha256
    assert unlinked.source_manifest_sha256 != pairing.source_manifest_sha256
    with pytest.raises(ScoreError):
        score(rows, gold, pairing=pairing, expected_source_manifest_sha256=unlinked.source_manifest_sha256,
              expected_schedule_sha256=pairing.schedule_sha256,
              expected_attempt_manifest_sha256=attempt_manifest_sha256(rows), limits=m.Limits(64, 256), renderer=Fake())


def test_independent_replay_prompt_order_and_acquisition_hash_not_self_attestation():
    from openskydive.duplex.matched_transaction_score import ScoreError
    from openskydive.duplex.matched_transaction_replay import attempt_manifest_sha256
    pairing = tiny_pairing()
    attempts, gold = tiny_separate_score_control()
    rows = pair_rows(attempts, pairing)
    frozen = attempt_manifest_sha256(rows)
    j = next(i for i, x in enumerate(rows) if x["arm"] == "ast" and x["turn_id"] == "two")
    tampered = [{**x} for x in rows]
    tampered[j]["prompt"] += " forged"
    tampered[j]["prompt_sha256"] = m._sha(tampered[j]["prompt"])
    # Recomputed counterfeit manifest resembles the old weak self-signing.
    with pytest.raises(ScoreError, match="prompt"):
        score_fixture(tampered, gold, pairing)
    # Separately, independently frozen acquisition hash is a distinct gate.
    with pytest.raises(ScoreError, match="manifest"):
        score_fixture(tampered, gold, pairing, manifest=frozen)
    with pytest.raises(ScoreError, match="order"):
        score_fixture(list(reversed(rows)), gold, pairing)
    with pytest.raises(ScoreError, match="token"):
        score_fixture(rows, gold, pairing, renderer=Fake(count=51))


def test_source_only_replay_records_cancelled_technical_rows_without_active_plan():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only
    t = turn(text="打开便签")
    pairing = pair_source_only([t.wire()])
    attempts = []
    for arm in m.ARMS:
        r = runner(arm)
        raw = {"flat": "便签", "ast": body(proposal(op(t))), "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
        active = [a.CurrentStamp(t.identity)]
        f = Fake([reply(raw)], after=lambda: active.__setitem__(0, a.CurrentStamp(t.identity, True)))
        out = r.run(f, t, current=lambda: active[0])
        clean(out, status="cancelled")
        assert out.cancel_check_index is not None and out.transport_cancel_checks >= 1
        attempts.append(out)
    g = [gold_row(t, "explicit", ["notes"])]
    score = score_fixture(pair_rows(attempts, pairing), g, pairing)
    assert all(score["arms"][arm]["counts"]["explicit_semantic_miss"] == 1 for arm in m.ARMS)


def test_replay_uses_source_boundary_not_forged_nested_round_indices():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, run_source_only
    from openskydive.duplex.matched_transaction_replay import verify_source_replay, ReplayError, attempt_manifest_sha256
    from openskydive.duplex.matched_transaction_score import _attempt_record
    from copy import deepcopy
    t = turn(text="Opaque nested boundary")
    pairing = pair_source_only([t.wire()])
    replies = {"flat": "便签|便签|便签|便签",
               "ast": body(proposal(repeat(t, "outer", 2, repeat(t, "inner", 2, op(t)))))}
    attempts = run_source_only(pairing, Fake([reply(replies[x.arm]) for x in pairing.entries if x.arm in replies]), m.Limits(64, 256))
    original = [x.wire() for x in attempts]
    j = next(i for i, x in enumerate(original) if x["arm"] == "ast")
    for round_index in (3, 8):
        rows = deepcopy(original)
        row = rows[j]
        target = row["ast_occurrences"][-1]["ref"]
        prior_ref = deepcopy(target)
        target["rounds"] = [{"repeat_id": "outer", "round": round_index}, {"repeat_id": "inner", "round": round_index}]
        for sc in row["ast_scopes"]:
            if sc["ref"] == prior_ref:
                sc["ref"] = deepcopy(target)
            sc["members"] = [deepcopy(target) if member == prior_ref else member for member in sc["members"]]
        # A fabricated self-consistent digest does not make this evidence
        # originate in the actual sealed 2x2 compiler program.
        row["plan_sha256"] = m._sha(m._canon({"identity": t.identity.wire(),
            "proposal_sha256": row["sealed_sha256"], "predecessor_sha256": None, "complete": True,
            "occurrences": row["ast_occurrences"], "scopes": row["ast_scopes"],
            "constraints": row["ast_constraints"], "edits": row["ast_edits"]}))
        with pytest.raises(ReplayError, match="decision"):
            verify_source_replay(pairing, [_attempt_record(x) for x in rows],
                expected_source_manifest_sha256=pairing.source_manifest_sha256,
                expected_schedule_sha256=pairing.schedule_sha256,
                expected_attempt_manifest_sha256=attempt_manifest_sha256(rows), limits=m.Limits(64, 256), renderer=Fake())


def test_replay_rejects_old_leaf_forged_between_actual_new_origin_subtree():
    from openskydive.duplex.matched_transaction_schedule import pair_source_only, run_source_only
    from openskydive.duplex.matched_transaction_replay import verify_source_replay, ReplayError, attempt_manifest_sha256
    from openskydive.duplex.matched_transaction_score import _attempt_record
    from copy import deepcopy
    p = turn("old", "Opaque old two leaves")
    q = turn("current", "Opaque insertion", 8, relation(p))
    pairing = pair_source_only([p.wire(), q.wire()])
    responses = []
    for x in pairing.entries:
        if x.arm == "flat":
            responses.append(reply("便签|计算器" if x.turn == p else "便签|邮件|设置|计算器"))
        elif x.arm == "ast":
            obj = proposal(seq(p, "root", op(p, "a"), op(p, "b", "calc"))) if x.turn == p else patch(
                q, [{"op": "insert_after", "scope": a.ScopeRef(7, "a").wire(),
                     "tree": seq(q, "newgroup", op(q, "x", "mail"), op(q, "y", "settings")), "span": span(q)}])
            responses.append(reply(body(obj)))
    rows = [x.wire() for x in run_source_only(pairing, Fake(responses), m.Limits(64, 256))]
    row = next(x for x in rows if x["arm"] == "ast" and x["turn_id"] == q.turn_id)
    first = next(x for x in rows if x["arm"] == "ast" and x["turn_id"] == p.turn_id)
    assert row["targets"] == ["notes", "mail", "settings", "calc"]
    row["ast_occurrences"][2], row["ast_occurrences"][3] = row["ast_occurrences"][3], row["ast_occurrences"][2]
    row["targets"] = [o["app"] for o in row["ast_occurrences"]]
    # Simulate omitted fragmented group metadata and a new self-signed plan SHA.
    row["ast_scopes"] = [sc for sc in row["ast_scopes"] if sc["ref"]["node_id"] != "newgroup"]
    row["plan_sha256"] = m._sha(m._canon({"identity": q.identity.wire(),
        "proposal_sha256": row["sealed_sha256"], "predecessor_sha256": first["plan_sha256"], "complete": True,
        "occurrences": row["ast_occurrences"], "scopes": row["ast_scopes"],
        "constraints": row["ast_constraints"], "edits": row["ast_edits"]}))
    with pytest.raises(ReplayError, match="decision"):
        verify_source_replay(pairing, [_attempt_record(x) for x in rows],
            expected_source_manifest_sha256=pairing.source_manifest_sha256,
            expected_schedule_sha256=pairing.schedule_sha256,
            expected_attempt_manifest_sha256=attempt_manifest_sha256(rows), limits=m.Limits(64, 256), renderer=Fake())

@pytest.mark.parametrize("mode", ["length", "other", "input_budget", "backend_error", "entry_cancel"])
def test_replay_keeps_non_eos_and_technical_miss_rows_in_denominator(mode):
    from openskydive.duplex.matched_transaction_schedule import pair_source_only
    t = turn(text="打开便签")
    pairing = pair_source_only([t.wire()])
    attempts = []
    for arm in m.ARMS:
        raw = {"flat": "便签", "ast": body(proposal(op(t))), "ledger": "PLAN\nOPEN:NOTES\nEND"}[arm]
        f = Fake([reply(raw, 64, "length")]) if mode == "length" else (
            Fake([reply(raw, 7, "other")]) if mode == "other" else
            Fake([reply(raw)], count=257) if mode == "input_budget" else Fake())
        current = (lambda: a.CurrentStamp(t.identity, True)) if mode == "entry_cancel" else None
        out = runner(arm).run(f, t, current=current)
        clean(out, status={"length": "truncated", "other": "error", "input_budget": "input_budget",
                           "backend_error": "error", "entry_cancel": "cancelled"}[mode])
        attempts.append(out)
    g = [gold_row(t, "explicit", ["notes"])]
    out = score_fixture(pair_rows(attempts, pairing), g, pairing,
                        renderer=Fake(count=257) if mode == "input_budget" else Fake())
    assert out["target_turns"] == 1
    assert all(out["arms"][arm]["counts"]["explicit_semantic_miss"] == 1 for arm in m.ARMS)


def test_source_replay_rejection_precedes_any_gold_iteration_and_formal_requires_48():
    from openskydive.duplex.matched_transaction_score import score, ScoreError
    from openskydive.duplex.matched_transaction_replay import attempt_manifest_sha256
    attempts, gold = tiny_separate_score_control()
    pairing = tiny_pairing()
    rows = pair_rows(attempts, pairing)
    with pytest.raises(ScoreError, match="48 target"):
        score(rows, gold, pairing=pairing, expected_source_manifest_sha256=pairing.source_manifest_sha256,
              expected_schedule_sha256=pairing.schedule_sha256,
              expected_attempt_manifest_sha256=attempt_manifest_sha256(rows),
              limits=m.Limits(64, 256), renderer=Fake())  # registered pilot default
    j = next(i for i, x in enumerate(rows) if x["arm"] == "ast" and x["turn_id"] == "two")
    rows[j]["plan_sha256"] = "0" * 64

    class UntouchableGold:
        def __iter__(self):
            raise AssertionError("gold read during source-only evidence replay")

    with pytest.raises(ScoreError, match="replay"):
        score_fixture(rows, UntouchableGold(), pairing)
