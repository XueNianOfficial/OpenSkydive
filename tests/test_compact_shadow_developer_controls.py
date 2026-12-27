"""Developer-only illustrative controls, NOT CWP1's independent 192 cases.

No model, tokenizer, device or actual user context. Keep the original evaluator
independent: these tiny hand-written examples never become formal gold rows.
"""
import pytest

from openskydive.duplex import transaction_ast as ast
from openskydive.duplex import matched_transaction_shadow as matched
from openskydive.duplex import compact_transaction_shadow as compact


class _TinyFake:
    def __init__(self, raw, check_count=2):
        self.raw = raw
        self.check_count = check_count

    def render(self, messages):
        return matched._canon(messages)

    def count(self, prompt):
        # Explicitly synthetic metadata, not an actual tokenizer count.
        return 25

    def generate(self, prompt, limit, cancelled):
        for _ in range(self.check_count):
            if cancelled():
                return matched.Generation(self.raw, 9, "cancelled")
        return matched.Generation(self.raw, 9, "eos")


def _source():
    return matched.source_turn({"episode_id": "developer_control", "turn_id": "alpha",
                                "caller_id": "fake", "session_id": "local", "epoch": 1,
                                "text": "x", "link": None})


_COMPACT = '["P",["N",["O","leaf",[0,1,"x"],"calc"],[]],[]]'
_VERBOSE = ('{"status":"proposal","program":{"kind":"new",'
            '"tree":{"kind":"open","id":"leaf","span":{"start":0,"end":1,"text":"x"},'
            '"app":"calc"},"constraints":[]},"unresolved":[]}')


def _valid_live():
    turn = _source()
    runner = compact.CompactArmRunner(compact.CWP1_LIMITS)
    result = runner.run(_TinyFake(_COMPACT), turn)
    assert result.status == "proposed" and result.targets == ("calc",)
    assert result.commit_authorized is False
    return turn, runner, result


def test_developer_valid_proposed_uses_original_checkpoint_count_and_replays():
    turn, runner, got = _valid_live()
    old = matched.ArmRunner("ast", compact.CWP1_LIMITS).run(_TinyFake(_VERBOSE), turn)
    assert got.cancel_check_index is old.cancel_check_index is None
    assert got.transport_cancel_checks == old.transport_cancel_checks == 2
    assert got.current_check_total == old.current_check_total == 9
    assert got.plan_sha256 == old.plan_sha256
    assert runner.audit_episode(turn.episode_id).plan_sha256 == got.plan_sha256


@pytest.mark.parametrize(("field", "value"), [
    ("cancel_check_index", 1), ("cancel_check_index", False),
    ("current_check_total", False), ("transport_cancel_checks", False),
    ("current_check_total", 8), ("current_check_total", 1),
    ("transport_cancel_checks", -1), ("transport_cancel_checks", 10),
])
def test_developer_proposed_replay_rejects_mutated_cancel_receipt(field, value):
    turn, _, got = _valid_live()
    row = got.wire()
    row[field] = value
    # Mutation changes only one receipt field; raw/expanded/sealed/source and
    # all canonical plan digests remain the genuine one's originals.
    stored = matched._Stored(turn, matched._canon(row))
    with pytest.raises(matched._NoResult, match="contradictory compact cancellation evidence"):
        compact._replay_compact_history([stored], compact.CWP1_LIMITS)


def test_developer_proposed_replay_binds_reason_to_compiler_decision():
    turn, _, got = _valid_live()
    row = got.wire()
    row["reason"] = "claimed action approved"
    stored = matched._Stored(turn, matched._canon(row))
    with pytest.raises(matched._NoResult, match="canonical replay mismatch"):
        compact._replay_compact_history([stored], compact.CWP1_LIMITS)


def test_developer_real_fake_sticky_cancel_stays_nonproposed_and_replay_empty():
    turn = _source()
    compact_runner = compact.CompactArmRunner(compact.CWP1_LIMITS)
    old_runner = matched.ArmRunner("ast", compact.CWP1_LIMITS)

    def current_factory():
        checks = 0

        def current():
            nonlocal checks
            checks += 1
            return ast.CurrentStamp(turn.identity, checks >= 3)

        return current

    got = compact_runner.run(_TinyFake(_COMPACT), turn, current=current_factory())
    old = old_runner.run(_TinyFake(_VERBOSE), turn, current=current_factory())
    assert got.status == old.status == "cancelled"
    assert got.cancel_check_index == old.cancel_check_index == 3
    assert got.current_check_total == old.current_check_total
    assert got.transport_cancel_checks == old.transport_cancel_checks == 1
    assert not got.targets and got.plan_sha256 is None and got.commit_authorized is False
    assert compact_runner.audit_episode(turn.episode_id) is None
