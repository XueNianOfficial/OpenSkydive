"""Recovery must not resubmit a completed or indeterminate language request."""
import json
from pathlib import Path

import pytest

from openskydive.refer import dialog_collect as collect
from openskydive.refer import dialog_journal as journal


class Guard:
    def __init__(self, _folder):
        pass

    def metadata(self):
        return dict(manifest_sha256="1" * 64)

    def probe(self, text):
        return dict(prediction="unsure")

    def explain(self, probe, logits):
        return dict(decisions={a: "unsure" for a in collect.ARMS}, reasons={a: [] for a in collect.ARMS})


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "IntentGuard", Guard)
    path = tmp_path / "sample.json"
    items = [dict(id=f"x-{i}", first=f"审计虚拟句{i}", reply=f"核验模拟答复{i}") for i in range(3)]
    path.write_text(json.dumps(dict(items=items)), encoding="utf8")
    return path, items


def test_real_collection_refuses_unregistered_guard(sample, tmp_path, monkeypatch):
    path, _ = sample
    items = [dict(id=str(i), first=f"测试首句{i}", reply=f"测试答复{i}") for i in range(collect.N_PAIRS)]
    path.write_text(json.dumps(dict(items=items)), encoding="utf8")
    monkeypatch.setattr(collect, "model_files", lambda _: {"not.a.model": "dummy"})
    def unexpected(*args, **kwargs):
        pytest.fail("The mock guard must never authorize a real model run")
    monkeypatch.setattr(collect, "DialogueProcess", unexpected)
    with pytest.raises(ValueError, match="registered intent guard"):
        collect.collect(path, tmp_path / "invalid", model_path="no-model")


def _serials(rows):
    return [row[k]["serial"] for row in rows for k in ("first", "reply")]


def test_derive_complete_and_partial_journals_without_reissue(sample, tmp_path, monkeypatch):
    path, items = sample
    live = tmp_path / "live"
    meta = collect.collect(path, live, mock_ms=0)
    original = collect.read_records(live, input_path=path, allow_mock=True)
    assert not meta["recovered"] and len(meta["sessions"]) == 1
    assert _serials(original) == [7, 8, 9, 10, 11, 12]
    log = (live / journal.FILENAME).read_bytes().splitlines(keepends=True)
    assert len(log) == 2 + len(items) * 4 + 1
    def prefix(name, n):
        folder = tmp_path / name
        folder.mkdir()
        (folder / journal.FILENAME).write_bytes(b"".join(log[:n]))
        return folder

    cut = prefix("partial", 4)  # header, warmup, submitted first, first answer
    origin_hash = collect.sha(cut / journal.FILENAME)
    with pytest.raises(ValueError, match="all answers"):
        collect.recover(path, cut, tmp_path / "missing-tail")
    with pytest.raises(ValueError, match="different"):
        collect.collect(path, tmp_path / "wrong-latency", mock_ms=3, resume_from=cut)

    resumed = tmp_path / "resumed"
    tail = collect.collect(path, resumed, mock_ms=0, resume_from=cut)
    assert tail["previous_requests"] == 1
    assert tail["previous_journal_sha256"] == origin_hash == collect.sha(cut / journal.FILENAME)
    assert tail["split_pairs"] == [0]
    assert tail["warmup_calls"] == 12 and tail["evaluated_calls"] == 6 and tail["total_requests"] == 18
    assert [s["exitcode"] for s in tail["sessions"]] == [None, 0]
    completed = collect.read_records(resumed, input_path=path, allow_mock=True)
    assert _serials(completed) == _serials(original)
    assert completed[0]["first"] == original[0]["first"]
    assert (resumed / journal.FILENAME).read_bytes().startswith((cut / journal.FILENAME).read_bytes())
    with pytest.raises(ValueError, match="already has a manifest"):
        collect.recover(path, live, tmp_path / "duplicate")

    def unexpected(*args, **kwargs):
        pytest.fail("Offline recovery may not load or call the language model")
    monkeypatch.setattr(collect, "DialogueProcess", unexpected)
    done = prefix("all-answers", -1)
    sealed = tmp_path / "rebuilt"
    restored = collect.recover(path, done, sealed)
    assert restored["previous_requests"] == 6
    assert restored["sessions"][-1]["exitcode"] is None
    assert collect.read_records(sealed, input_path=path, allow_mock=True) == original
    assert (sealed / "records.jsonl").read_bytes() == (live / "records.jsonl").read_bytes()
    with pytest.raises(ValueError, match="offline recovery"):
        collect.collect(path, tmp_path / "repeat", mock_ms=0, resume_from=done)
    outstanding = prefix("uncertain", 3)
    with pytest.raises(ValueError, match="without a durable answer"):
        collect.collect(path, tmp_path / "repeat-unknown", mock_ms=0, resume_from=outstanding)
    with pytest.raises(ValueError, match="without a durable answer"):
        collect.recover(path, outstanding, tmp_path / "unknown")
    with (done / journal.FILENAME).open("ab") as f:
        f.write(b"torn")
    with pytest.raises(ValueError, match="partial"):
        collect.recover(path, done, tmp_path / "torn")
    with (resumed / journal.FILENAME).open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="mismatch"):
        collect.read_records(resumed, allow_mock=True)


def test_journal_rejects_wrong_order_or_double_submits(tmp_path):
    items = [dict(id="x")]
    path = Path(tmp_path, "measure.log")
    with journal.Journal(path, {}, None) as log:
        log.append("session", offset=0, warmup_ns=[], backend={})
        log.append("dispatch", index=0, id="x", turn="first")
        log.append("dispatch", index=0, id="x", turn="first")
    with pytest.raises(ValueError, match="Repeated"):
        journal.read(path, items)
    with pytest.raises(ValueError, match="order"):
        journal.read(path, [dict(id="wrong")])
