"""Recount public effect01 evidence without opening any private data or loading models."""

import gzip
import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from openskydive.effect_study import (
    archive,
    collect,
    diagnostics,
    inputs,
    metrics,
    replay,
    supervision,
    verification,
)
from openskydive.overlap.disclosure import fingerprint
from openskydive.paired.evidence import digest


@pytest.fixture(scope="module")
def published():
    return archive.study()


def test_probability_rounding_does_not_imply_margin_invariance():
    x = {
        "logits": [27.0, -3.0, 4.0],
        "probabilities": [1.0, 1e-13, 1e-10],
        "verdict": "accept",
    }
    y = {**x, "logits": [27.0, 6.0, -1.0], "probabilities": [1.0, 1e-9, 1e-12]}
    changed = diagnostics.change([x], [y])
    assert changed["both_accept_probability_one_different_margin"] == 1
    assert changed["decreased_margin"] == 1
    assert changed["same_probabilities"] == changed["same_logits"] == 0
    assert changed["changed_verdict"] == 0
    assert changed["margin_change"] == {"min": -2.0, "max": -2.0, "median": -2.0}
    assert diagnostics.change([], [])["margin_change"]["median"] is None
    with pytest.raises(ValueError):
        diagnostics.change([x, y], [x])


def test_rgb_partition_does_not_replace_full_match():
    a = {"before": {"rgb": "b"}, "verified": {"rgb": "v"}}
    d = {name: {"features": [0.5] * 15, "verdict": "accept"} for name in ("BB", "VV")}
    regions = {"b": (b"upper", b"first"), "v": (b"upper", b"second")}
    summary = diagnostics.split_counts([(a, d)], regions)
    assert summary == {
        "unchanged_top": 1,
        "unchanged_bottom": 0,
        "changed_only_below": 1,
        "changed_only_below_same_features": 1,
        "changed_only_below_bb_accepted": 1,
    }
    with pytest.raises(ValueError, match="regions"):
        diagnostics.split_counts([(a, d)], {**regions, "v": regions["b"]})


def test_diagnostics_compare_fp32_bits_including_the_sign_of_zero():
    row = {"features": [0.0] * 15}
    changed = deepcopy(row)
    changed["features"][6] = -0.0
    assert diagnostics.same_features(row)
    assert not diagnostics.same_features(changed)
    assert not diagnostics.same_input(row, changed)


def test_separate_diagnostics_bind_both_arms_to_original_counts(published):
    _, rows, _, outputs, stats = published
    report = diagnostics.report(rows, outputs)
    for arm in ("H", "P4"):
        assert sum(group[arm]["n"] for group in report.values()) == 692
        for label, group in report.items():
            z = stats[arm][label]
            g = group[arm]
            assert z["n"] == g["n"]
            if not g["n"]:
                continue
            assert g["same_features"] == z["features"]["same_visual_features"]
            assert (
                g["bb_and_prior_target"] + g["bb_and_other_target"]
                == z["predictions"]["BB"]["verdicts"]["accept"]
            )
            assert g["vv_same_point"] == z["predictions"]["VV"]["same_action"]["accept"]
            assert sum(g["bb_vv_vb"].values()) == g["n"]
            assert "split" not in g
            for key, change in g["distinct"].items():
                ref = z["features"]["contrasts"][key]["distinct"]
                assert change["n"] == ref["n"]
                if ref["n"]:
                    assert (
                        change["same_accept_probability"]
                        == ref["delta_accept_probability"]["equal"]
                    )
                    assert change["changed_verdict"] == sum(
                        n
                        for i, t in ref["transitions"].items()
                        for j, n in t.items()
                        if i != j
                    )
    with pytest.raises(ValueError, match="unmatched"):
        diagnostics.report(rows[:1], outputs[1:2])
    with pytest.raises(ValueError, match="unpaired"):
        diagnostics.report(rows[:1], outputs[:1])


def test_lightweight_recount_and_overlapping_during_subsets(published, tmp_path):
    _, rows, _, outputs, stats = published
    assert diagnostics.RAW == archive.RAW
    assert diagnostics.evidence() == (rows, outputs)
    wrong = tmp_path / "other.gz"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="different study"):
        diagnostics.evidence(wrong)
    counts = diagnostics.timing(rows, outputs)
    total = Counter()
    for key, both in counts["groups"].items():
        arm, kind = key.split("_")
        ref = stats[arm][kind]["groups"]["during"]
        assert both["frames"]["all"] == ref["frames"]
        assert both["actions"]["all"] == ref["actions"]
        assert both["actions"]["offline_accept"] == ref["actions_with_offline_accept"]
        assert both["frames"]["offline_accept"] == ref["offline_accepted"]
        assert both["actions"]["matches_V"] == ref["actions_reaching_step"]["same_rgb"]
        total.update(both["frames"])
    assert (
        total["matches_V"] == total["matches_V_stale"] == total["matches_V_own"] == 363
    )
    assert total["matches_V_returned_under_30"] == 42
    assert total["matches_V_published_under_30"] == 0
    assert total["published_under_30"] == total["published_under_30_is_B"] == 507
    assert (
        total["offline_accept_published_under_30"]
        == total["offline_accept_published_under_30_B_old_unread"]
        == 7
    )
    assert total["offline_accept_returned_by_sent"] == 7
    assert total["offline_accept_published_under_30_returned_by_sent"] == 2
    assert total["offline_accept_current"] == 0
    examples = counts["offline_accept_examples"]
    assert len(examples) == len({(*e["identity"], e["seq"]) for e in examples}) == 12


@pytest.mark.parametrize(
    "issue,publication,early",
    [
        (12, 30000011, True),
        (12, 30000012, False),
        (12, 30000013, False),
        (12, None, False),
    ],
)
def test_posthoc_clock_uses_strict_issue_and_requires_the_same_frame(
    issue, publication, early
):
    x = {
        "seq": 2,
        "rgb": "B",
        "start": issue,
        "end": 22,
        "view": {
            "published": publication,
            "source": 2,
            "source_rgb": "B",
            "cached": False,
            "generation": 1,
            "signal_generation": 2,
            "closing": False,
            "read": None,
        },
    }
    row = {
        "before": {"seq": 1, "rgb": "B"},
        "verified": {"seq": 3, "rgb": "V"},
        "images": [x],
        "groups": {"during": [2]},
        "issue": issue,
        "sent": 22,
    }
    calls = [{"pair": role} for role in ("BV", "BB", "VV", "VB")] + [
        {"pair": "BX", "seq": [1, 2], "verdict": "accept"}
    ]
    (result,) = list(diagnostics.during(row, calls))
    assert result[1] == 2
    assert result[0]["offline_accept_published_under_30"] is early
    assert result[0]["offline_accept_returned_by_sent"] is True
    assert result[0]["matches_V"] is False
    assert result[0]["offline_accept_current"] is False
    calls[-1]["seq"] = [3, 2]
    with pytest.raises(ValueError, match="unbound"):
        list(diagnostics.during(row, calls))
    x["start"] = 22
    with pytest.raises(ValueError, match="dispatch"):
        list(diagnostics.during(row, calls))


def test_frozen_record_counts_and_clocks(published):
    header, rows, images, outputs, stats = published
    assert digest(archive.paths()[0]) == archive.RAW
    assert digest(archive.paths()[1]) == archive.REPORT
    done = header["complete"]
    assert len(images) == len(inputs.gallery(rows)) == done["images"]
    assert len(rows) == len(outputs) == done["actions"] == 1384
    assert done["calls"] == sum(4 + len(a["images"]) for a in rows)
    assert all(
        a["verified"]["start"] >= a["sent"]
        and a["verified"]["view"]["source"] == a["verified"]["seq"]
        for a in rows
    )
    assert done["files"]["calls.jsonl"] == archive.jsonl_digest(
        collect.journal(outputs)
    )
    assert stats["paired"]["all"]["n"] == 692
    assert stats["paired"]["open"]["n"] == 528
    assert stats["paired"]["page"]["n"] == 164
    assert stats["pooled"]["all"]["n"] == 1384
    for arm in ("H", "P4"):
        assert stats[arm]["open_direct"]["n"] == 364
        assert stats[arm]["open_after_page"]["n"] == 164
        assert (
            stats[arm]["open"]["timing_ms"]["query_start"]["accept"]["under_30_ms"] == 0
        )
        for kind, n in (("page", 164), ("open", 528)):
            g = stats[arm][kind]
            assert g["predictions"]["BV"]["verdicts"] == {
                "accept": n,
                "retry": 0,
                "wait": 0,
            }
            assert sum(g["accepted_together"].values()) == n
            for name, values in g["groups"].items():
                assert values["actions"] == n
                assert sum(values["per_action"].values()) == n
                assert (
                    sum(int(k) * v for k, v in values["per_action"].items())
                    == values["frames"]
                )
                assert sum(values["matches"].values()) == values["frames"]
                assert sum(values["unique_verdicts"].values()) == values["unique_pairs"]
                assert (
                    sum(values["affine_verdicts"].values())
                    == values["unique_affine_inputs"]
                    <= values["unique_pairs"]
                )
                assert (
                    values["actions_with_offline_accept"] <= values["represented"] <= n
                )
                for col in ("steps", "actions_reaching_step"):
                    counts = [values[col][k] for k in metrics.STEPS]
                    assert counts == sorted(counts, reverse=True)
                    if name in (
                        "during",
                        "complete_during",
                        "cross_sent",
                        "cross_issue",
                    ):
                        assert counts[-1] == 0
            for variants in g["features"]["contrasts"].values():
                assert variants["all"]["n"] == n
                assert (
                    variants["distinct"]["n"]
                    == g["features"]["distinct_visual_features"]
                )
                for group in variants.values():
                    assert (
                        sum(sum(v.values()) for v in group["transitions"].values())
                        == group["n"]
                    )
                    p = group["delta_accept_probability"]
                    assert p["lower"] + p["equal"] + p["higher"] == group["n"]


def test_real_calls_retain_distinct_online_and_offline_semantics(published):
    header, rows, images, outputs, stats = published
    groups = Counter()
    for action, record in zip(rows, outputs, strict=True):
        assert record["identity"] == inputs.identity(action)
        assert (
            sum(metrics.durations(action).values())
            == action["accepted"] - action["issue"]
        )
        assert record["calls"][0]["seq"] == [
            action["before"]["seq"],
            action["verified"]["seq"],
        ]
        actual = record["calls"][0]["probabilities"]
        for x, y in zip(actual, action["original_probabilities"], strict=True):
            assert abs(x - y) <= 1e-5 * (1 + abs(y))
        assert [c["seq"][1] for c in record["calls"][1:-3]] == sorted(
            {i for seq in action["groups"].values() for i in seq}
        )
        assert [c["pair"] for c in record["calls"][-3:]] == ["BB", "VV", "VB"]
        groups.update(c["pair"] for c in record["calls"])
    assert set(groups) == {"BV", "BX", "BB", "VV", "VB"}
    assert all(stats["checks"]["verified"]["effect"][k] == groups[k] for k in groups)
    assert stats["checks"]["independent"]["pool"]["items"] == len(images) * 29
    assert (
        stats["checks"]["independent"]["effect"]["calls"] == header["complete"]["calls"]
    )


def test_paired_results_keep_both_sides_in_each_stratum(published):
    *_, stats = published
    for name, summary in stats["paired"].items():
        n = summary["n"]
        assert n == stats["H"][name]["n"] == stats["P4"][name]["n"]
        for counts in summary["counts_both_H_P4_neither"].values():
            assert len(counts) == 4 and sum(counts) == n
        for values in summary["paired_ms"].values():
            for delta in values.values():
                assert delta["total"] == delta["measured"] == n
                assert delta["P4_faster"] + delta["H_faster"] + delta["tied"] == n


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_fields",
        "new_outer",
        "empty_order",
        "reversed",
        "naive",
        "cutoff",
        "late_child",
        "wrong_slot",
        "wrong_comment",
        "nonzero_exit",
        "bool_exit",
        "extra_key",
        "revision",
        "bad_log",
    ],
)
def test_supervision_rejects_mismatched_projection_even_with_recomputed_digest(
    published, mutation, monkeypatch
):
    header = deepcopy(published[0])
    outer = header["outer"]
    jobs = outer["jobs"]
    if mutation == "missing_fields":
        del outer["tests"]
    elif mutation == "new_outer":
        outer["wrapper"] = "unknown"
    elif mutation == "empty_order":
        jobs.clear()
    elif mutation == "reversed":
        jobs[1]["end"] = jobs[0]["start"]
    elif mutation == "naive":
        jobs[-1]["start"] = jobs[-1]["start"].split("+")[0]
    elif mutation == "cutoff":
        jobs[-1]["end"] = "2026-12-27T03:18:35.000001+00:00"
    elif mutation == "late_child":
        header["exit"]["end"] = "2026-12-27T03:19:00+00:00"
    elif mutation == "wrong_slot":
        outer["opened"] = outer["cutoff"]
    elif mutation == "wrong_comment":
        jobs[-1]["issue"] = jobs[-2]["issue"]
    elif mutation == "nonzero_exit":
        jobs[1]["status"] = 1
    elif mutation == "bool_exit":
        jobs[0]["status"] = False
    elif mutation == "extra_key":
        jobs[1]["other"] = "unexpected"
    elif mutation == "revision":
        jobs[2]["revision"] = collect.PROTOCOL
    else:
        jobs[1]["sha"] = "?"
    monkeypatch.setattr(supervision, "PROJECTION", fingerprint(outer))
    with pytest.raises(ValueError):
        supervision.verify(outer, header["launch"], header["exit"])


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown",
        "args",
        "status",
        "launch_body",
        "console",
        "imports",
        "grid",
        "calls",
        "journal",
        "summary",
        "CUDA",
        "images",
        "missing_output",
        "extra_image",
        "sequence",
    ],
)
def test_outer_identity_does_not_replace_internal_evidence_checks(
    published, mutation, monkeypatch
):
    original, rows, images, outputs, _ = published
    header = deepcopy(original)
    done = header["complete"]
    if mutation == "unknown":
        header["manifest"]["host"] = "unexpected"
    elif mutation == "args":
        header["launch"]["args"].append("--extra")
    elif mutation == "status":
        header["exit"]["status"] = False
    elif mutation == "launch_body":
        header["exit"]["launch"] = "0" * 64
    elif mutation == "console":
        header["exit"]["console"] = "bad"
    elif mutation == "imports":
        done["imports"] = ["../out.py"]
    elif mutation == "grid":
        done["grid_keys"] = "f" * 64
    elif mutation == "calls":
        done["calls"] -= 1
    elif mutation == "journal":
        done["files"]["calls.jsonl"] = "f" * 64
    elif mutation == "summary":
        header["checks"]["verified"]["effect"]["BX"] += 1
    elif mutation == "CUDA":
        done["cuda_initialized"] = 0
    elif mutation == "images":
        done["images"] += 1
    elif mutation == "missing_output":
        outputs = outputs[:-1]
    elif mutation == "extra_image":
        images = [*images, images[0]]
    else:
        rows = rows[::-1]
    monkeypatch.setattr(archive, "RECEIPT", fingerprint(header))
    with pytest.raises(ValueError):
        archive.envelope(header, rows, images, outputs, git=False)


def test_encoded_vectors_and_derived_acts_are_immutable(published, monkeypatch):
    header, rows, images, outputs, _ = published
    one = rows[:1]
    keys = inputs.gallery(one)
    subset = [r for r in images if r["rgb"] in keys]
    r = deepcopy(outputs[0])
    verification.check({}, one, subset, [r], [])
    r["calls"][0]["features"][0] = float(r["calls"][0]["features"][0] == 0)
    with pytest.raises(ValueError, match="affine"):
        verification.check({}, one, subset, [r], [])
    changed = deepcopy(one)
    changed[0]["issue"] += 1
    monkeypatch.setattr(archive, "envelope", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="binding"):
        archive.audit((header, one, subset, [r]), {}, changed)


@pytest.mark.parametrize("case", ["bad_header", "extra", "duplicate", "nonfinite"])
def test_reject_invalid_evidence_lines(case, monkeypatch):
    h = {"complete": {"images": 0}}
    monkeypatch.setattr(archive, "RECEIPT", fingerprint(h))
    lines = [collect.encoded(h)]
    if case == "bad_header":
        lines = [b"{}\n"]
    elif case == "extra":
        lines.append(b'{"action":0,"offline":{},"extra":4}\n')
    elif case == "duplicate":
        lines.append(b'{"action":1,"offline":{},"action":1}\n')
    else:
        lines.append(b'{"action":NaN,"offline":{}}\n')
    with pytest.raises(ValueError):
        archive.decode(gzip.compress(b"".join(lines)))


def test_replay_embeds_bound_pair_escapes_text_and_keeps_calls(published):
    _, rows, images, outputs, _ = published
    paired = [i for i, a in enumerate(rows) if a["key"] == rows[0]["key"]]
    assert len(paired) == 2
    selected = [deepcopy(rows[i]) for i in paired]
    calls = [outputs[i] for i in paired]
    selected[0]["example"] = "</script><script>comment</script>"
    html = replay.document(selected, images, calls).decode()
    assert selected[0]["example"] not in html
    data = json.loads(html.split('id="evidence">', 1)[1].split("</script>", 1)[0])
    assert data["pairs"] == [
        {
            a["arm"]: {**a, "calls": r["calls"]}
            for a, r in zip(selected, calls, strict=True)
        }
    ]
    assert data["reader"] == {r["rgb"]: r for r in images}
    assert "default-src 'none'" in html
    with pytest.raises(ValueError, match="missing"):
        replay.document(selected[:1], images, calls[:1])
    with pytest.raises(ValueError, match="unbound"):
        replay.document(selected, images, calls[::-1])
    with pytest.raises(ValueError, match="unbound"):
        replay.document(selected * 2, images, calls * 2)


def test_unique_zip_and_content_checks(tmp_path):
    folder = tmp_path / "synthetic"
    file = "images/" + "1" * 64 + ".png"
    members = {"index.html": b"test", file: b"fixture"}
    data = replay.packed(members)
    with ZipFile(BytesIO(data)) as z:
        assert z.namelist() == list(members)
    result = replay.bundle(folder, members, create=True)
    assert result["zip"] == sha256(data).hexdigest() and result["files"] == 2
    assert replay.bundle(folder, members) == result
    with pytest.raises(FileExistsError):
        replay.bundle(folder, members, create=True)
    (folder / file).write_bytes(b"altered fixture")
    with pytest.raises(ValueError, match="content"):
        replay.bundle(folder, members)
    (folder / "extra.txt").touch()
    with pytest.raises(ValueError, match="inventory"):
        replay.bundle(folder, members)


@pytest.mark.parametrize(
    "key",
    ["../data", "images/../escape.png", "images/7.png", "images/" + "x" * 64 + ".png"],
)
def test_member_names_are_checked_before_writing(tmp_path, key):
    folder = tmp_path / "sample"
    with pytest.raises(ValueError, match="invalid member"):
        replay.bundle(folder, {"index.html": b"x", key: b"y"}, create=True)
    assert not folder.exists()


@pytest.mark.parametrize("which", [0, 1])
def test_archive_refuses_previous_or_partial_evidence(tmp_path, monkeypatch, which):
    targets = (tmp_path / "new.gz", tmp_path / "result.json")
    targets[which].write_bytes(b"keep")
    monkeypatch.setattr(archive, "paths", lambda: targets)
    with pytest.raises(ValueError, match="exists"):
        archive.study(create=True)
    assert not targets[1 - which].exists() and targets[which].read_bytes() == b"keep"
