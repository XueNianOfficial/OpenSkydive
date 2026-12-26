"""Verify the frozen live controls, CPU samples and separately scored interventions."""

import asyncio
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace

import pytest

from openskydive.online import run, supervise
from openskydive.online.archive import archived, check
from openskydive.online.perturb import CHANGES, alter, counts, prefix, verify_cases
from openskydive.online.publication_study import (
    COPIES,
    DESIGN,
    PROCESSES,
    STUDY,
    batches,
    contrast,
    fingerprint,
    pair,
    placement,
    summarize,
    verify_process,
    verify_selection,
)
from openskydive.online.replay import review
from openskydive.paired import evidence
from openskydive.paired.evidence import digest, load
from openskydive.recall.verified import ONLINE_PUBLICATION, Rejected, Ticket, validate


@pytest.fixture(scope="module")
def records():
    return batches()


@pytest.fixture(scope="module")
def natural(records):
    return {k: v for k, v in records.items() if not DESIGN[k][2]}


@pytest.fixture(scope="module")
def cases():
    return load(COPIES)


def test_both_orders_reproduce_and_probe_remains_separate(records, natural, cases):
    s = summarize(records)
    assert (
        digest(STUDY)
        == "714d2909db4d1e8654dc1bfa0ff62900331eda438b37fce83575f9d19b015f84"
    )
    assert (
        digest(COPIES)
        == "2ab5477f5c3b612a2d53bb2c10435ba1086097b3806f994528da165c42615336"
    )
    saved = load(STUDY)
    assert saved.pop("offline") == {
        "sha256": digest(COPIES),
        "commits": 16,
        "counts": counts(cases),
    }
    assert fingerprint(saved) == fingerprint(s)
    assert s["probe"]["evidence"]["discarded"] == 2
    assert s["probe"]["clicks"] == s["probe"]["queries"] == 44
    for arm in s["paired"].values():
        assert arm["clicks"] == arm["queries"] == 88
        assert arm["writes"] == {
            "eligible": 8,
            "authorized": 8,
            "incorrect_commits": 0,
            "incorrect_rejections": 0,
            "blocked": 4,
        }
        assert arm["rejected_duplicates"] == 40 and arm["rejected_prior_tickets"] == 36
        assert arm["rejected_in_flight"] == 4 and arm["injections"] == 28
        assert not arm["failures"] and not arm["evidence"]["receipt_end_present_live"]
        assert arm["evidence"]["read_from_cache"] == 0
    for order, delta in (("AB", 25.8897), ("BA", -3.90135), ("pooled", 18.80285)):
        assert (
            s["contrasts"][order]["initial_query_to_first_issue"]["median_A_minus_B_ms"]
            == delta
        )
    for metric, details in s["contrasts"]["pooled"].items():
        assert sum(details["under_30_ms"].values()) == details["total"]
        for arm in ("A", "B"):
            if metric in s["paired"][arm]["ms"]:
                assert details[arm] == s["paired"][arm]["ms"][metric]
    assert len(natural) == 4


def test_endpoint_strata_group_the_initial_source(natural):
    stats = placement([r for rows in natural.values() for r in rows])
    assert stats["all"]["0:0"] == {
        "n": 766,
        "p50_p95": [26.748, 28.729],
        "under_30_ms": 757,
    }
    assert stats["all"]["1:1"] == {
        "n": 1184,
        "p50_p95": [10.661, 13.341],
        "under_30_ms": 1184,
    }
    for key, n in (("all", 2119), ("initial_source", 176), ("first_issue", 176)):
        for level in (1, 2):
            assert (
                sum(v["n"] for k, v in stats[key].items() if k.count(":") == level) == n
            )
    assert stats["first_issue"]["0:0"]["under_30_ms"] == 0
    assert stats["first_issue"]["1:1"]["under_30_ms"] == 22


def test_unpaired_or_duplicate_sessions_rejected(records):
    a, b = records["memory08"], records["memory09"]
    with pytest.raises(ValueError, match="unmatched schedules"):
        pair(a, b[::-1])
    with pytest.raises(ValueError, match="unmatched schedules"):
        pair(a + a, b + b)
    with pytest.raises(ValueError, match="reordered"):
        summarize(dict(reversed(records.items())))
    with pytest.raises(ValueError, match="unpaired"):
        contrast({"x": 1}, {"y": 1})


def test_only_two_sided_times_contribute_differences():
    s = contrast(
        {1: 1, 2: 29, 3: None, 4: 30, 5: None}, {1: 1, 2: 30, 3: 2, 4: None, 5: None}
    )
    assert s["total"] == 5 and s["both_measured"] == 2
    assert s["median_A_minus_B_ms"] == -0.5
    assert s["under_30_ms"] == {"both": 1, "A_only": 1, "B_only": 1, "neither": 2}
    assert contrast({1: None}, {1: 30})["median_A_minus_B_ms"] is None


def test_coordinated_relabel_cannot_swap_registered_consumers():
    meta, rows, report = archived("memory08")
    m = meta["manifest"]
    del m["format"], m["receipt_publication_schema"]
    for row in rows:
        for key in ("format", "publication", "publication_lifecycle"):
            del row[key]
        for tx in row["transactions"]:
            if tx["delivery"]:
                tx["delivery"]["receipt_publication_schema"] = None
    # Internally consistent with a generic default-mode episode, never the fixed A arm.
    assert check(meta, rows) == report
    with pytest.raises(ValueError, match="registered consumer"):
        verify_selection("memory08", m)


@pytest.mark.parametrize("name", ["memory08", "memory09"])
@pytest.mark.parametrize("field", ["reader_placement", "sources", "models"])
def test_generic_legacy_compatibility_cannot_strip_study_evidence(name, field):
    meta, rows, s = archived(name)
    if field == "reader_placement":
        del meta["manifest"][field]
        for r in rows:
            for span in r["timings"]["cpu_reader"]:
                for key in ("before_class", "after_class", "same_processor"):
                    del span[key]
    else:
        meta["manifest"][field] = {}
    assert check(meta, rows) == s
    with pytest.raises(ValueError, match="registered consumer"):
        verify_process(name, meta, rows, load(PROCESSES)[name])


@pytest.fixture(scope="module")
def probe():
    return archived("memory12")[:2]


@pytest.mark.parametrize(
    "field",
    [
        "mode",
        "probe",
        "process",
        "exit",
        "boolean",
        "hash",
        "missing",
        "extra",
        "status",
        "late_start",
        "early_exit",
        "prior",
        "naive",
        "clock",
        "threads",
        "cuda",
        "incorrect_head",
        "order",
        "lost_sampling",
        "dropped_call",
        "shifted",
        "after",
        "ticket",
        "forged_lifetime",
    ],
)
def test_supervised_batch_and_all_json_bytes(probe, field):
    name = "memory12"
    meta, rows = deepcopy(probe)
    proof = load(PROCESSES)[name]
    launch, out = proof["launch"], proof["exit"]
    prior = None
    if field == "mode":
        launch["args"].remove("--verify-publication")
    if field == "probe":
        launch["args"].remove("--close-in-reader")
    if field == "process":
        launch["args"][5] = "memory08"
    if field == "exit":
        out["status"] = 1
    if field == "boolean":
        out["status"] = False
    if field == "status":
        out["status"] = None
    if field == "hash":
        out["files"]["manifest.json"] = "0" * 64
    if field == "missing":
        out["files"].pop("postflight.json")
    if field == "extra":
        out["files"]["placement.error.json"] = "0" * 64
    if field == "late_start":
        launch["start"] = meta["manifest"]["started_utc"]
    if field == "early_exit":
        out["end"] = meta["postflight"]["ended_utc"]
    if field == "prior":
        prior = datetime.fromisoformat(launch["start"])
    if field == "naive":
        launch["start"] = launch["start"].split("+")[0]
    if field == "clock":
        out["end"] = out["end"].replace("+00:00", "-01:00")
    if field == "threads":
        launch["threads"] = True
    if field == "cuda":
        launch["cuda_mask_empty"] = False
    if field == "incorrect_head":
        launch["head"] = out["head"] = "a" * 40
    if field == "order":
        rows.reverse()
    if field == "lost_sampling":
        del rows[1]["timings"]["cpu_reader"][0]["before_class"]
    if field == "dropped_call":
        rows[1]["timings"]["cpu_reader"].pop()
    if field == "shifted":
        rows[1]["timings"]["cpu_reader"][0]["start"] += 0.0001
    if field == "after":
        del rows[1]["close_probe"]
    if field in ("ticket", "forged_lifetime"):
        d = next(t["delivery"] for t in rows[1]["transactions"] if t["delivery"])
        if field == "ticket":
            d["receipt_publication_schema"] = None
        else:
            d["live_producer_end"] = True
    with pytest.raises(ValueError):
        verify_process(name, meta, rows, proof, prior)


def test_placement_api_failure_leaves_stage_and_exit_before_manifest(
    tmp_path, monkeypatch
):
    """Synthetic API fault and fake child with nonzero exit; no browser, weights or GPU."""
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(supervise, "head", lambda: "f" * 40)
    monkeypatch.setattr(run, "cpu_models", lambda: None)
    monkeypatch.setattr(run.torch, "set_num_threads", lambda n: None)

    def failure():
        raise OSError("synthetic private error")

    monkeypatch.setattr(run, "Placement", failure)

    def spawn(args, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert (
            kwargs["env"]["OMP_NUM_THREADS"] == kwargs["env"]["MKL_NUM_THREADS"] == "1"
        )
        assert args[1:] == supervise.arguments("failed", 14, True, False)
        with pytest.raises(OSError, match="synthetic"):
            asyncio.run(
                run.run("failed", 1, 14, verify_publication=True, cpu_placement=True)
            )
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(supervise.subprocess, "run", spawn)
    assert supervise.supervise("failed", 14, explicit=True) == 7
    path = tmp_path / "failed"
    marker = path / "placement.error.json"
    assert load(marker) == {"stage": "reader_placement_init", "exception": "OSError"}
    assert not (path / "manifest.json").exists()
    receipt = load(tmp_path / "trace-raw-failed" / "exit.json")
    assert receipt["status"] == 7 and receipt["files"] == {marker.name: digest(marker)}
    with pytest.raises(ValueError, match="occupied"):
        supervise.supervise("failed", 14, explicit=True)


def test_supervisor_missing_process_is_unknown_and_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "OUT", tmp_path)
    monkeypatch.setattr(supervise, "head", lambda: "a" * 40)

    def failure(*args, **kwargs):
        raise FileNotFoundError("simulated spawn failure")

    monkeypatch.setattr(supervise.subprocess, "run", failure)
    with pytest.raises(FileNotFoundError):
        supervise.supervise("absent", 16)
    receipt = load(tmp_path / "trace-raw-absent" / "exit.json")
    assert receipt["status"] is None and receipt["files"] == {}
    with pytest.raises(FileExistsError):
        supervise.supervise("absent", 16)


@pytest.mark.parametrize(
    "field",
    [
        "sources",
        "models",
        "order",
        "close_in_reader",
        "publication",
        "reader_placement",
    ],
)
def test_wrong_setup_or_probe_rejected(field):
    meta, _, _ = archived("memory09")
    m = meta["manifest"]
    if field == "reader_placement":
        del m[field]
    elif type(m[field]) is bool:
        m[field] = not m[field]
    else:
        m[field] = {}
    with pytest.raises(ValueError, match="registered consumer"):
        verify_selection("memory09", m)


def test_every_live_receipt_in_replay(records):
    for name, rows in records.items():
        _, _, s = archived(name)
        for r in rows:
            replay = review(r, s)
            for job, tx in zip(replay["jobs"], r["transactions"], strict=True):
                d = job["delivery"]
                assert d == tx["delivery"]
                if not d:
                    assert not job["receipt_chain"]
                    continue
                assert d["live_producer_end"] is False
                assert d["receipt_publication_schema"] == (
                    ONLINE_PUBLICATION if DESIGN[name][0] == "A" else None
                )
                action = r["actions"][d["ordinal"]]
                assert job["receipt_chain"] == [
                    ["draft", action["draft_seq"]],
                    *[[c["verdict"], c["seq"]] for c in action["checks"]],
                ]
                for _, seq in job["receipt_chain"]:
                    f = replay["frames"][seq]
                    assert (
                        f["prediction"]["published_at"]
                        <= f["published"]
                        <= f["read"]["end"]
                    )
                    assert f["signal_closing"] is False
                    assert f["signal_generation"] == f["read"]["generation"]
                    assert f["reader_forward"]["end"] <= f["prediction"]["end"]
            assert not set(replay["frames"]).intersection(
                r["producer_end"]["unpublished"]
            )


def test_offline_challenge_copies_and_state(natural, cases):
    verify_cases(natural, cases)
    trials = [t for c in cases for t in c["trials"]]
    assert len(trials) == 192 and len(cases) == 16
    assert sum(t["candidate_logits"] is not None for t in trials) == 128
    assert sum(t["result"] == "changed_publication" for t in trials) == 16
    for t in trials:
        expected = t["arm"] == "B" or t["change"] == "unchanged"
        assert (
            t["hidden_changed"] is t["matrix_changed"] is t["state_changed"] is expected
        )
        assert t["duplicate"] == "obsolete"
    assert counts(cases)["B"] == {k: {"committed": 16} for k in CHANGES}


@pytest.mark.parametrize(
    "change",
    [
        "omit",
        "duplicate_case",
        "swap_mode",
        "claim_commit",
        "early_commit",
        "changed_hidden",
        "changed_matrix",
        "fake_candidate",
        "wrong_gate",
        "wrong_edit",
        "duplicate_commit",
        "relabel_probe",
        "missing_control",
        "missing_arm",
        "tick",
    ],
)
def test_copied_controls_cannot_be_relabelled(natural, cases, change):
    modified = deepcopy(cases)
    c = modified[0]
    t = c["trials"][1]
    if change == "omit":
        modified.pop()
    elif change == "duplicate_case":
        modified[1] = c
    elif change == "swap_mode":
        t["arm"] = "B"
    elif change == "claim_commit":
        t["result"] = "committed"
    elif change == "early_commit":
        c["trials"][5]["session_replaced"] = True
    elif change == "changed_hidden":
        t["hidden_changed"] = True
    elif change == "changed_matrix":
        t["matrix_changed"] = True
    elif change == "fake_candidate":
        t["candidate_logits"] = []
    elif change == "wrong_gate":
        c["trials"][0]["gate_logits"][0] += 1
    elif change == "wrong_edit":
        c["trials"][2]["edit"][1] = 1
    elif change == "duplicate_commit":
        t["duplicate"] = "committed"
    elif change == "relabel_probe":
        c["batch"] = "memory12"
    elif change == "missing_control":
        c["trials"].pop(0)
    elif change == "missing_arm":
        c["trials"] = c["trials"][:6]
    elif change == "tick":
        t["tick_after"] += 1
    with pytest.raises(ValueError):
        verify_cases(natural, modified)


@pytest.mark.parametrize("phase", ["draft", "wait", "terminal"])
@pytest.mark.parametrize(
    "change", ["generation", "closing", "late", "missing", "entry"]
)
def test_strict_validator_checks_each_stage_without_later_evidence(
    natural, phase, change
):
    r = natural["memory08"][0]
    tx = next(t for t in r["transactions"] if t["condition"] == "delay")
    live = deepcopy(prefix(r, tx))
    assert "producer_end" not in live
    assert "end" not in live["requests"][-1]
    live.update(format=ONLINE_PUBLICATION, publication=True, publication_lifecycle=True)
    at = tx["delivery"]["start"]
    ticket = Ticket(r["run"], tx["version"], tx["ordinal"], tx["goal"])
    want = validate(live, ticket, at, publication_schema=ONLINE_PUBLICATION)
    a = live["actions"][-1]
    assert a["checks"][0]["verdict"] == "wait"
    seq = {
        "draft": a["draft_seq"],
        "wait": a["checks"][0]["seq"],
        "terminal": a["checks"][-1]["seq"],
    }[phase]
    o = next(x for x in live["readings"] if x["seq"] == seq)
    if change == "entry":
        o["entry_seq"] = seq + 1
    else:
        alter(o, next(x["end"] for x in live["reads"] if x["seq"] == seq), change)
    with pytest.raises(Rejected, match="publication_"):
        validate(live, ticket, at, publication_schema=ONLINE_PUBLICATION)
    assert validate(live, ticket, at).equal(want)
