"""Recovery and recording invariants for independent speech collection."""
import pytest

from openskydive.speech_intent import voice_batch as batch
from openskydive.speech_intent.voice_client import VoiceClient
from openskydive.speech_intent.synth import CONTROLS, GAPS, VOICES, WARMUP


def _sample(n=2):
    return [dict(id=str(i), text=WARMUP, voice=VOICES[i % 3], onset_ms=50+100*(i % 5))
            for i in range(n)]


def test_registered_suite_conditions():
    clips = _sample(240)
    noises = [dict(id=f"{kind}{t}", control=kind, onset_ms=t)
              for kind in CONTROLS for t in (50, 150, 250, 350, 450)]
    pauses = [dict(id=kind+voice, control=kind, voice=voice, onset_ms=50)
              for kind in GAPS for voice in VOICES]
    jobs = batch.plan(clips+noises+pauses, "suite", False, {str(i) for i in range(24)})
    assert len(jobs) == 240*3 + 24*2 + 26
    assert sum(j["paced"] for j in jobs) == 240+48+26
    assert all(i == job["job"] for i, job in enumerate(jobs))
    assert all(j["mode"] == "quiet600" and j["paced"] for j in jobs[-26:])
    assert [(j["mode"], j["paced"]) for j in jobs[:5]] == [
        ("quiet600", True), ("quiet400", False), ("file", False),
        ("quiet400", True), ("file", True)]


@pytest.mark.parametrize("change", [{"label": "hidden"}, {"voice": "other"}, {"onset_ms": 55}])
def test_inputs_exclude_labels_and_bad_onsets(change):
    item = {**_sample()[0], **change}
    with pytest.raises(ValueError):
        batch.plan([item], "suite", False, set())


def test_duplicate_or_unknown_ids():
    a, b = _sample()
    with pytest.raises(ValueError):
        batch.plan([a, b, a], "suite", False, set())
    with pytest.raises(ValueError):
        batch.plan([a, b], "suite", False, {"x"})
    with pytest.raises(ValueError):
        batch.plan([a, b], "file", True, {"0"})


def test_recovery_never_reissues_missing_reply(tmp_path):
    jobs = batch.plan(_sample(), "suite", False, set())
    lock = {"schema": "test"}
    prior = batch._prior(None, jobs, lock)
    batch._write(tmp_path/"manifest.json", dict(lock=lock, prior=prior))
    with (tmp_path/"started.jsonl").open("xb") as f:
        batch._append(f, jobs[0])
        batch._append(f, jobs[1])
    with (tmp_path/"rows.jsonl").open("xb") as f:
        batch._append(f, dict(**jobs[0], pcm={"digest": "test-only"}))
        f.write(b'{"partial"')
    old = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    resumed = batch._prior(tmp_path, jobs, lock)
    assert resumed["issued"] == 2 and resumed["completed"] == 1
    assert jobs[resumed["issued"]]["job"] == 2
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == old
    with pytest.raises(ValueError):
        batch._prior(tmp_path, jobs, {"schema": "changed"})
    with (tmp_path/"started.jsonl").open("ab") as f:
        f.write(b"{")
    with pytest.raises(ValueError, match="Truncated issue"):
        batch._prior(tmp_path, jobs, lock)


def test_empty_event_queue_is_nonblocking():
    from queue import SimpleQueue

    obj = VoiceClient.__new__(VoiceClient)
    obj._events = SimpleQueue()
    assert obj.next_event() is None
    obj._events.put({"kind": "vad"})
    assert obj.next_event() == {"kind": "vad"}
    assert obj.next_event() is None
