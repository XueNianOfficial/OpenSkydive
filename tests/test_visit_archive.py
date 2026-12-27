"""Read-only visit01 public checks; no live application, private files or weights."""

import gzip
import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from struct import pack_into
from zipfile import ZipFile

import pytest
from PIL import Image

from openskydive.overlap.disclosure import fingerprint
from openskydive.paired.evidence import digest
from openskydive.visit_study import (
    archive,
    contrasts,
    events,
    journal,
    metrics,
    plan,
    recount,
    regions,
    replay,
    supervision,
    timing,
)


@pytest.fixture(scope="module")
def published():
    return archive.study()


def edit(obj, path, value):
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def test_private_model_replay_is_not_a_public_dependency(published, monkeypatch):
    header, rows, stats = published

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected private access")

    monkeypatch.setattr(archive, "original", forbidden)
    monkeypatch.setattr(archive, "git_check", forbidden)
    monkeypatch.setattr(archive, "inputs", forbidden)
    monkeypatch.setattr(replay.local, "read", forbidden)
    assert archive.study() == (header, rows, stats)
    assert recount.read(archive.paths()[0]) == rows


def test_public_digests_and_process_evidence(published):
    header, rows, stats = published
    raw, report = archive.paths()
    assert digest(raw) == archive.RAW == recount.SHA == stats["archive_sha256"]
    assert digest(report) == archive.REPORT
    assert fingerprint(header) == archive.RECEIPT
    assert fingerprint(header["manifest"]) == archive.PIN
    assert len(gzip.decompress(raw.read_bytes()).splitlines()) == 97
    assert header["exit"]["files"]["journal.jsonl"] == archive.lines(
        journal.events(rows)
    )
    assert header["exit"]["files"]["episodes.jsonl"] == archive.lines(rows)
    assert header["outer"]["tests"] == supervision.COUNT == 129
    assert [x["stage"] for x in header["outer"]["jobs"]] == [
        "tests",
        "preflight",
        "formal",
    ]
    outer = header["outer"]
    tests, preflight, formal = outer["jobs"]
    assert outer["approval"] == supervision.APPROVAL
    assert outer["clearance"] == supervision.CLEARANCE
    assert outer["proposal"] == supervision.PROPOSAL
    assert outer["release"] == supervision.RELEASE
    assert outer["booking"] == supervision.BOOKING
    assert tests["issue"] == preflight["issue"] != formal["issue"]
    assert tests["confirmed_at"] == preflight["confirmed_at"]
    assert all(
        supervision.utc_time(x["proposed_at"])
        < supervision.utc_time(x["cleared_at"])
        < supervision.utc_time(x["confirmed_at"])
        for x in outer["jobs"]
    )
    reply = outer["formal_review"]
    assert reply["approval"] == supervision.FINAL_APPROVAL
    assert reply["report"] == supervision.RESULTS
    assert reply["binding"] == supervision.FINAL_BINDING
    assert (
        supervision.utc_time(preflight["end"])
        < supervision.utc_time(reply["reported_at"])
        < supervision.utc_time(reply["approved_at"])
        < supervision.utc_time(formal["confirmed_at"])
    )
    assert all(
        supervision.utc_time(x["proposed_at"])
        < supervision.utc_time(x["approved_at"])
        < supervision.utc_time(x["confirmed_at"])
        <= supervision.utc_time(x["reviewed_at"])
        <= supervision.utc_time(x["start"])
        for x in outer["jobs"]
    )
    assert (
        len(header["resources"]["checks"]) - header["resources"]["cold_checks"] == 102
    )
    assert header["checks"]["verified"]["reader"] == 384
    assert header["independent"]["scores"] == 384 * 29
    count = sum(q["point"] is not None for row in rows for q in row["requests"])
    assert (
        count
        == header["independent"]["effect"]
        == stats["overall"]["requests"]["issued"]
    )
    assert len(list(journal.events(rows))) == 96 * 3 + 192 * 5 + count * 3
    assert header["complete"]["cuda_initialized"] is False


def test_timely_counts_use_recorded_request_and_accept_boundaries(published):
    _, rows, stats = published
    actual = stats["timing_ms"]["requests"]
    for j in (1, 2):
        qs = [r["requests"][j - 1] for r in rows]
        x = actual[f"request_{j}"]
        accepted = [q for q in qs if q["effect"] and q["effect"]["verdict"] == "accept"]
        issued = [q for q in qs if q["issue"] is not None]
        assert x["query_to_accept"]["n"] == x["query_to_issue"]["n"] == len(qs) == 96
        assert x["query_to_accept"]["measured"] == len(accepted)
        assert x["query_to_issue"]["measured"] == len(issued)
        assert x["query_to_issue"]["under_30_ms"] == sum(
            q["issue"] - q["query_start"] < 30_000_000 for q in issued
        )
        for key, stamp in (
            ("query", "query_start"),
            ("issue", "issue"),
            ("sent", "sent"),
        ):
            assert x[key + "_to_accept"]["under_30_ms"] == sum(
                q["effect"]["times"][1] - q[stamp] < 30_000_000 for q in accepted
            )
        for q in qs:
            parts = timing.intervals(q)
            assert (
                sum(
                    x
                    for k, x in parts.items()
                    if k.startswith("part_") and x is not None
                )
                == q["end"] - q["query_start"]
            )


def test_reports_retain_missing_evidence_and_all_control_cells(published):
    _, rows, stats = published
    assert stats["overall"]["episodes"] == 96
    all_q = [q for r in stats["episodes"] for q in r["requests"]]
    assert stats["evidence_complete"] == all(
        q["target_visit"] is not None for q in all_q
    )
    assert stats["overall"]["requests"]["n"] == 192
    for goal, word, i in product("BC", plan.WORDS, (1, 2)):
        requests = stats["targets"][goal]["by_control"][word]["requests"][str(i)]
        chosen = [
            s["requests"][i - 1]
            for s in stats["episodes"]
            if s["word"] == word and s["goal"] == goal
        ]
        assert requests["n"] == len(chosen) == 12
        assert sum(sum(v.values()) for v in requests["event_verdict"].values()) == 12
        assert requests["target_visits"] == sum(
            q["target_visit"] is True for q in chosen
        )
        assert requests["unknown_visits"] == sum(
            q["target_visit"] is None for q in chosen
        )
        assert requests["accepted_without_target_visit"] == sum(
            q["verdict"] == "accept" and q["target_visit"] is False for q in chosen
        )
        assert requests["accepted"] == sum(
            sum(k.values()) for k in requests["accepted_state_visit"].values()
        )
        for rule in metrics.RULES:
            assert sum(requests["rules"][rule].values()) == 12
    assert len(rows) == len(stats["episodes"])
    for row, record in zip(rows, stats["episodes"], strict=True):
        a, b = row["requests"]
        assert a["V"]["seq"] + 1 == b["B"]["seq"]
        assert a["V"]["times"][-1] <= b["B"]["times"][0]
        assert record["middle"]["rgb"] == (a["V"]["rgb"] == b["B"]["rgb"])


def test_each_pair_checks_coordinates_and_every_frame_in_order(published):
    _, rows, stats = published
    groups = stats["comparisons"]["groups"]
    assert len(groups) == 24
    assert len(stats["comparisons"]["repeat"]) == 48
    seen = set()
    for group in groups:
        ids = group["episodes"]
        assert not seen.intersection(ids)
        seen.update(ids)
        assert [rows[i - 1]["spec"]["word"] for i in ids] == list(plan.WORDS)
        assert len(group["pairs"]) == 6
        for pair, (a, b) in zip(group["pairs"], combinations(ids, 2), strict=True):
            assert pair["episodes"] == [a, b]
            qa, qb = (rows[i - 1]["requests"] for i in (a, b))
            if any(q["point"] is None for q in qa + qb):
                assert all(v is None for v in pair["same"].values())
                continue
            same_points = [q["point"] for q in qa] == [q["point"] for q in qb]
            assert pair["same"]["coordinates"] is same_points
            for tag in ("rgb", "jpeg", "grid"):
                equal = all(
                    x[k][tag] == y[k][tag]
                    for x, y in zip(qa, qb, strict=True)
                    for k in "BV"
                )
                assert pair["same"][tag] == (same_points and equal)
        assert group["matched"] == (
            all(pair["complete"] and pair["same"]["rgb"] for pair in group["pairs"])
            and group["distinct_visit_sequences"] == 4
        )
    assert seen == set(range(1, 97))


def test_independent_recount_and_empirical_ambiguity(published):
    _, rows, stats = published
    recovered = recount.recount(rows)
    for row in rows:
        labels = events.label(row)
        expected = (
            tuple(t["target_visit"] for t in labels)
            if all(t["complete"] for t in labels)
            else None
        )
        assert recount.prefix_visits(row) == expected
    for goal in "BC":
        comparison = stats["comparisons"]["targets"][goal]
        independent = recovered[goal]
        assert set(contrasts.LEVELS) <= independent["levels"].keys()
        assert independent["match_denominator"] == comparison["complete_episodes"]
        assert (
            independent["uniformity_episode_denominator"]
            == 4 * comparison["complete_groups"]
        )
        for k in ("groups", "matched_groups", "complete_groups"):
            assert independent[k] == comparison[k]
        assert (
            len(independent["incomplete_episodes"])
            == 48 - comparison["complete_episodes"]
        )
        for level, summary in independent["levels"].items():
            n = 4 * comparison["complete_groups"]
            assert summary["flag_denominator"] == 2 * n
            assert summary["known_sequence"] <= min(
                summary["known_first"], summary["known_second"]
            )
            assert summary["known_sequence"] <= summary["known_count"] <= n
            assert summary["known_first"] + summary["known_second"] <= 2 * n
            if level in contrasts.LEVELS:
                ref = comparison["levels"][level]
                assert {k: summary[k] for k in ref} == ref
    assert recovered["B"]["matched_groups"] == stats["primary"]["matched"]


def test_first_request_evidence_never_uses_its_suffix(published):
    _, rows, stats = published
    for row, record in zip(rows, stats["episodes"], strict=True):
        expected = recount.one_prefix(row, 1)
        assert expected["eligible"] == record["requests"][0]["complete"]
        for requests in ([row["requests"][0]], [row["requests"][0], None]):
            short = {"requests": requests, "spec": {**row["spec"]}}
            short["spec"]["word"] = row["spec"]["word"][0] + "?"
            assert recount.one_prefix(short, 1) == expected
            if expected["eligible"]:
                assert recount.prefix_inputs(short, 1) == recount.prefix_inputs(row, 1)
        assert recount.one_prefix(row, 2)["eligible"] == record["complete"]
    with pytest.raises(ValueError, match="missing"):
        recount.one_prefix({**rows[0], "requests": rows[0]["requests"][:1]}, 2)


@pytest.mark.parametrize("position", [0, 3, True, 1.0, "1", None])
def test_prefix_position_must_be_an_available_integer(position):
    with pytest.raises(ValueError, match="position"):
        recount.through({"requests": [None, None]}, position)


def test_prefix_only_exposes_previous_results_and_masks_current_truth(published):
    _, rows, _ = published
    for row in rows:
        for k in (1, 2):
            if recount.prefix_visits(row, k) is None:
                continue
            expected = recount.prefix_inputs(row, k)
            copy = deepcopy(row)
            q = copy["requests"][k - 1]
            q["post"]["opens"] = ["hidden"]
            q["post"]["log"][-1]["outcome"] = "hidden"
            q["armed"] = q["issue"] = q["sent"] = "hidden"
            for f in ("B", "V", "effect"):
                q[f]["seq"] = q[f]["key"] = q[f]["times"] = "hidden"
            copy["spec"].update(word="hidden", wave=0, episode=0)
            assert recount.prefix_inputs(copy, k) == expected
            q["pre"]["opens"].append("visible")
            changed = recount.prefix_inputs(copy, k)
            assert {x for x in changed if changed[x] != expected[x]} == {"history"}


@pytest.mark.parametrize(
    "path,replacement,affected",
    [
        (("point", 0), -1, {"jpeg", "rgb", "model", "history"}),
        (("B", "jpeg"), "changed", {"jpeg"}),
        (("V", "rgb"), "changed", {"rgb", "model", "history"}),
        (("B", "grid"), "changed", {"model", "history"}),
        (("V", "cells", 0), -1, {"model", "history"}),
        (("V", "scores", 2), -1.0, {"model", "history"}),
        (("B", "prediction"), "changed", {"model", "history"}),
        (("effect", "logits", 0), float("inf"), {"model", "history"}),
        (("effect", "features", -1), -0.0, {"model", "history"}),
        (("effect", "probabilities", 0), -1.0, {"model", "history"}),
        (("effect", "verdict"), "changed", {"model", "history"}),
        (("post", "clicks", -1, 3), False, {"history"}),
        (("post", "scene", "tick"), 99, {"history"}),
        (("post", "log", -1, "event"), "changed", {"history"}),
    ],
)
def test_prefix_field_separation_after_validation(
    published, path, replacement, affected
):
    _, rows, _ = published
    for row in rows:
        for k in (1, 2):
            if recount.prefix_visits(row, k) is None:
                continue
            copy = deepcopy(row)
            edit(copy["requests"][k - 1], path, replacement)
            expected = recount.prefix_inputs(row, k)
            changed = recount.prefix_inputs(copy, k)
            assert {x for x in changed if changed[x] != expected[x]} == affected


def test_current_position_pairs_use_all_planned_endpoints_once(published):
    _, rows, stats = published
    observed = recount.recount(rows)
    seen = set()
    for goal, k in product("BC", (1, 2)):
        d = observed[goal]["prefix"][str(k)]
        assert d["position"] == k and len(d["pairs"]) == 24
        assert len(d["ineligible"]) == sum(
            r["goal"] == goal and not all(x["complete"] for x in r["requests"][:k])
            for r in stats["episodes"]
        )
        eligible = [p for p in d["pairs"] if p["complete"]]
        assert 2 * len(eligible) == d["paired_items"] == 2 * d["complete_pairs"]
        assert d["grouped_items"] == 4 * d["complete_groups"] <= d["paired_items"]
        for p in d["pairs"]:
            a, b = p["paths"]
            assert a[k - 1] == "A" and b[k - 1] == "I" and a[2 - k] == b[2 - k]
            for w, side in zip(p["paths"], p["sides"], strict=True):
                i = side["episode"]
                assert (i, k) not in seen
                seen.add((i, k))
                label = stats["episodes"][i - 1]
                assert label["goal"] == goal and label["word"] == w
                assert p["seed"] == label["seed"] and p["wave"] == label["wave"]
                q = label["requests"][k - 1]
                assert side["ready"] == q["ready_before"]
                assert side["issued"] == (q["input"] is not None)
                assert side["verdict"] == q["verdict"]
                assert side["eligible"] == (i not in d["ineligible"])
                assert side["validated_visit"] is (
                    q["target_visit"] if side["eligible"] else None
                )
            assert p["complete"] == all(side["eligible"] for side in p["sides"])
            if not p["complete"]:
                assert all(value is None for value in p["same"].values())
                continue
            left, right = (rows[s["episode"] - 1]["requests"][:k] for s in p["sides"])
            assert p["same"]["model"] == p["same"]["rgb"]
            for tag in ("rgb", "jpeg"):
                assert p["same"][tag] == all(
                    x["point"] == y["point"] and x[f][tag] == y[f][tag]
                    for x, y in zip(left, right, strict=True)
                    for f in "BV"
                )
            assert p["same"]["history"] == (
                p["same"]["rgb"]
                and left[-1]["pre"] == right[-1]["pre"]
                and left[-1]["post"]["scene"] == right[-1]["post"]["scene"]
            )
        for key, bounds in d["pair_bounds"].items():
            conflicts = sum(pair["same"][key] for pair in eligible)
            assert bounds["conflicts"] == conflicts
            assert bounds["error_free_upper"] == 2 * (len(eligible) - conflicts)
            assert bounds["forced_upper"] == 2 * len(eligible) - conflicts
            exact = d["exact"][key]
            assert exact["unambiguous"] <= exact["forced_max"] <= d["grouped_items"]
            assert exact["forced_max"] <= bounds["forced_upper"]
            assert exact["unambiguous"] <= bounds["error_free_upper"]
    assert seen == set(product(range(1, 97), (1, 2)))


def test_prefix_class_maxima_from_complete_groups_without_the_pairing(published):
    _, rows, stats = published
    observed = recount.recount(rows)
    for goal, k in product("BC", (1, 2)):
        d = observed[goal]["prefix"][str(k)]
        full = []
        for group in stats["comparisons"]["groups"]:
            ids = group["episodes"]
            if group["goal"] == goal and all(
                req["complete"]
                for ep in ids
                for req in stats["episodes"][ep - 1]["requests"][:k]
            ):
                full.append(ids)
        assert 4 * len(full) == d["grouped_items"]
        # Equal RGB plus a common goal has verified equal predictions and outputs.
        assert d["exact"]["rgb"] == d["exact"]["model"]
        for level in ("rgb", "jpeg", "history"):
            answers = []
            for ids in full:
                classes = {}
                for ep in ids:
                    prefix = rows[ep - 1]["requests"][:k]
                    key = [[q["point"], q["B"]["rgb"], q["V"]["rgb"]] for q in prefix]
                    if level == "history":
                        key += [prefix[-1]["pre"], prefix[-1]["post"]["scene"]]
                    if level == "jpeg":
                        key = [
                            [q["point"], q["B"]["jpeg"], q["V"]["jpeg"]] for q in prefix
                        ]
                    label = stats["episodes"][ep - 1]["requests"][k - 1]
                    classes.setdefault(json.dumps(key, sort_keys=True), []).append(
                        label["target_visit"]
                    )
                answers.extend(classes.values())
            assert d["exact"][level] == {
                "classes": len(answers),
                "forced_max": sum(max(x.count(True), x.count(False)) for x in answers),
                "unambiguous": sum(len(x) for x in answers if len(set(x)) == 1),
            }


def test_omit_second_request_does_not_condition_first_comparison(published):
    _, rows, _ = published
    original = recount.recount(rows)
    changed = deepcopy(rows)
    for row in changed:
        row["requests"][1].update(point=None, issue=None, sent=None, effect=None)
    partial = recount.recount(changed)
    for goal in "BC":
        assert original[goal]["prefix"]["1"] == partial[goal]["prefix"]["1"]
        assert partial[goal]["match_denominator"] == 0
        second = partial[goal]["prefix"]["2"]
        assert second["complete_pairs"] == second["complete_groups"] == 0
        assert len(second["ineligible"]) == 48
        assert all(v is None for p in second["pairs"] for v in p["same"].values())


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize(
    "classes,missing,paired,conflicts,groups,forced,clear",
    [
        ("abcd", (), 2, 0, 1, 4, 4),
        ("aaaa", (), 2, 2, 1, 2, 0),
        ("abba", (), 2, 0, 1, 2, 0),
        ("aabc", (), 2, 1, 1, 3, 2),
        ("aaaa", (1,), 1, 1, 0, 0, 0),
        ("abba", (2,), 1, 0, 0, 0, 0),
        ("aaaa", (0, 3), 0, 0, 0, 0, 0),
    ],
)
def test_pair_bounds_can_be_loose_or_have_a_different_denominator(
    monkeypatch, position, classes, missing, paired, conflicts, groups, forced, clear
):
    """Abstract partitions only. Freeze four observed flags independently of keys."""
    # Put the four flags in (left, right, left, right) comparison order.
    paths = ("AA", "IA", "AI", "II") if position == 1 else ("AA", "AI", "IA", "II")
    batches = {
        ("B", 0, i, False): {path: (i, j) for j, path in enumerate(paths)}
        for i in range(12)
    }

    def endpoint(index, k):
        i, j = index
        assert k == position
        return {
            "episode": 4 * i + j + 1,
            "eligible": j not in missing,
            "validated_visit": None if j in missing else (True, False, True, False)[j],
        }

    def observed(index, k):
        _, j = index
        assert k == position and j not in missing
        return dict.fromkeys(("rgb", "jpeg", "model", "history"), classes[j])

    monkeypatch.setattr(recount, "one_prefix", endpoint)
    monkeypatch.setattr(recount, "prefix_inputs", observed)
    d = recount.position_audit(batches, "B", position)
    assert d["paired_items"] == 24 * paired
    assert d["grouped_items"] == 48 * groups
    assert len(d["ineligible"]) == 12 * len(missing)
    assert len(d["pairs"]) == 24
    for key in ("rgb", "jpeg", "model", "history"):
        assert d["pair_bounds"][key] == {
            "conflicts": 12 * conflicts,
            "forced_upper": 12 * (2 * paired - conflicts),
            "error_free_upper": 24 * (paired - conflicts),
        }
        assert d["exact"][key] == {
            "classes": 12 * groups * len(set(classes)),
            "forced_max": 12 * forced,
            "unambiguous": 12 * clear,
        }


@pytest.mark.parametrize(
    "classes,expected",
    [
        ([[(1, 1), (1, 0), (0, 0), (0, 1)]], (1, 2, 0, 0, 0, 0)),
        ([[(1, 1), (1, 0), (0, 1)], [(0, 0)]], (2, 3, 1, 1, 1, 1)),
        ([[(1, 1), (1, 0)], [(0, 1)], [(0, 0)]], (3, 3, 4, 2, 2, 2)),
        ([[(1, 1)], [(1, 0), (0, 1)], [(0, 0)]], (3, 4, 2, 2, 2, 4)),
        ([[(1, 1)], [(1, 0)], [(0, 1)], [(0, 0)]], (4, 4, 4, 4, 4, 4)),
    ],
)
def test_guessed_sequence_is_distinct_from_uniform_position(classes, expected):
    b = recount.bounds(classes, True)
    assert b["flag_denominator"] == 8
    keys = (
        "sequence_max",
        "count_max",
        "known_first",
        "known_second",
        "known_sequence",
        "known_count",
    )
    assert tuple(b[k] for k in keys) == expected
    missing = recount.bounds(classes[:-1], False)
    assert missing["flag_denominator"] == 0
    assert not any(missing[k] for k in keys[2:])


def test_control_code_and_final_count_cannot_fill_a_missing_prefix(published):
    _, rows, _ = published
    for row in rows:
        if recount.prefix_visits(row) is None:
            continue
        altered = deepcopy(row)
        first, second = altered["requests"]
        first["post"]["log"] = []
        assert second["post"]["log"] == row["requests"][1]["post"]["log"]
        assert recount.prefix_visits(altered) is None
        altered = deepcopy(row)
        altered["requests"][1]["post"]["clicks"][0][3] = 1
        assert recount.prefix_visits(altered) is None
        altered = deepcopy(row)
        altered["spec"]["word"] = "AA" if row["spec"]["word"] != "AA" else "IA"
        assert recount.prefix_visits(altered) is None


def test_reject_missing_repeat_or_frame_identity(published):
    _, rows, _ = published
    with pytest.raises(ValueError, match="duplicate"):
        recount.recount(rows + [rows[0]])
    with pytest.raises(ValueError, match="missing"):
        recount.recount(rows[:-1])
    for row in rows:
        if recount.prefix_visits(row) is not None:
            different = deepcopy(row)
            different["requests"][1]["B"] = different["requests"][0]["V"]
            with pytest.raises(ValueError, match="frame"):
                recount.prefix_visits(different)
            break


def test_each_timing_and_verdict_contingency_total(published):
    _, _, stats = published
    for goal in "BC":
        series = stats["targets"][goal]["all"]
        assert sum(sum(d.values()) for d in series["verdict_pairs"].values()) == 48
        for summary in series["sequences"].values():
            total = Counter()
            for key, n in summary["actual_predicted"].items():
                real, predicted = key.split("/")
                if "?" in key:
                    total["missing"] += n
                elif real == predicted:
                    total["exact"] += n
                elif real.count("1") == predicted.count("1"):
                    total["wrong_order"] += n
                elif real.count("1") > predicted.count("1"):
                    total["under"] += n
                else:
                    total["over"] += n
            assert sum(total.values()) == summary["n"] == 48
            assert all(
                total[k] == summary[k]
                for k in ("exact", "under", "over", "wrong_order", "missing")
            )
    for cell in stats["timing_ms"]["requests"].values():
        for entry in cell.values():
            assert 0 <= entry["under_30_ms"] <= entry["measured"] <= entry["n"]
            values = [entry[k] for k in ("min", "p50", "p95", "max")]
            if entry["measured"]:
                assert values == sorted(values)
            else:
                assert values == [None] * 4


def test_changed_grid_sites_are_projected_by_site_across_all_classes():
    first = bytes(30 * 18 * 30 * 4)
    other = bytearray(first)
    for i, value in ((0, -0.0), (540, 1.0), (29 * 540 + 539, -2.0)):
        pack_into("<f", other, 4 * i, value)
    assert regions.changes(first, other) == (3, {0, 539}, 2.0)
    assert regions.changes(first, first) == (0, set(), 0.0)
    with pytest.raises(ValueError, match="dimensions"):
        regions.changes(first, other[:-1])


@pytest.mark.parametrize(
    "row,expected",
    [
        (0, (True, False)),
        (495, (True, False)),
        (496, (False, True)),
        (575, (False, True)),
    ],
)
def test_read_only_split_preserves_the_exact_row_boundary(monkeypatch, row, expected):
    a = bytes(960 * 576 * 3)
    b = bytearray(a)
    b[(row * 960 + 959) * 3 + 2] = 1
    samples = {"left": a, "right": bytes(b), "grid": bytes(64800)}
    monkeypatch.setattr(regions.local, "read", lambda folder, kind, key: samples[key])
    x, y = ({"rgb": key, "grid": "grid"} for key in ("left", "right"))
    assert regions.delta(x, y) == (*expected, 0, set(), 0.0)
    assert regions.delta(x, x) == (False, False, 0, set(), 0.0)


def test_disagreement_between_visit_evidence_and_assigned_word_stays_explicit(
    published,
):
    _, rows, stats = published
    observed = 0
    for row, entry in zip(rows, stats["episodes"], strict=True):
        if not entry["complete"]:
            continue
        changed = deepcopy(row)
        start = changed["spec"]["word"][0]
        changed["spec"]["word"] = ("A" if start == "I" else "I") + changed["spec"][
            "word"
        ][1]
        first, second = events.label(changed)
        assert first["target_visit"] is entry["requests"][0]["target_visit"]
        assert first["issues"] == ["deviated_from_control"] and not first["complete"]
        assert (
            second["complete"]
            and second["target_visit"] is entry["requests"][1]["target_visit"]
        )
        assert recount.prefix_visits(changed) is None
        observed += 1
    assert observed == stats["overall"]["complete_episodes"]


def test_ambiguous_evidence_never_increments_false_positives(published):
    _, rows, stats = published
    for row, entry in zip(rows, stats["episodes"], strict=True):
        if not entry["complete"]:
            continue
        changed = deepcopy(row)
        changed["requests"][1]["post"]["opens"].append(row["spec"]["goal"])
        bad = events.label(changed)
        detail = metrics.detail(changed, bad)
        assert bad[1]["target_visit"] is None
        assert detail["requests"][1]["category"] == "unknown"
        summary = metrics.summary(detail["requests"][1:])
        assert (
            summary["unknown_visits"] == 1
            and summary["accepted_without_target_visit"] == 0
        )
        assert all(
            c == {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "missing": 1}
            for c in summary["rules"].values()
        )
        assert recount.prefix_visits(changed) is None


@pytest.mark.parametrize(
    "path,value",
    [
        (("manifest", "observer"), "0" * 64),
        (("manifest", "device"), "gpu"),
        (("manifest", "torch_threads"), True),
        (("manifest", "options", "quality"), 91),
        (("manifest", "schedule", 0, "word"), "IA"),
        (("manifest", "other"), "host"),
        (("launch", "cutoff"), "2000-01-01T00:00:00Z"),
        (("launch", "args", 0), "x"),
        (("launch", "guard"), "1" * 64),
        (("exit", "status"), False),
        (("exit", "console"), "not-hex"),
        (("exit", "files", "complete.json"), "0" * 64),
        (("complete", "files", "journal.jsonl"), "0" * 64),
        (("complete", "imports", 0), "../other"),
        (("complete", "cuda_initialized"), 0),
        (("complete", "verified", "reader"), 383),
        (("checks", "verified", "episodes"), 95),
        (("checks", "lifecycle", 1, 3), "unexpected-version"),
        (("outer", "approval"), "0000000000"),
        (("outer", "clearance"), "0000000000"),
        (("outer", "formal_review", "report"), "0000000000"),
        (("outer", "formal_review", "approval"), "0000000000"),
        (("outer", "formal_review", "binding"), "0" * 64),
        (("outer", "formal_review", "reported_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "formal_review", "approved_at"), "2099-01-01T00:00:00+00:00"),
        (("outer", "jobs", 0, "cleared_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "jobs", 2, "cleared_at"), "2099-01-01T00:00:00+00:00"),
        (("outer", "proposal"), "0000000000"),
        (("outer", "jobs", 0, "proposed_at"), "2099-01-01T00:00:00+00:00"),
        (("outer", "jobs", 1, "approved_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "release"), "0000000000"),
        (("outer", "booking"), "bad"),
        (("outer", "jobs", 0, "discussion"), "unconfirmed"),
        (("outer", "jobs", 0, "reviewed_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "jobs", 1, "confirmed_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "jobs", 2, "confirmed_at"), "2000-01-01T00:00:00+00:00"),
        (("outer", "jobs", 2, "reviewed_at"), "2099-01-01T00:00:00+00:00"),
        (("outer", "jobs", 0, "junit"), "a" * 64),
        (("outer", "jobs", 1, "guard"), "d" * 64),
        (("outer", "jobs", 2, "status"), False),
        (("outer", "jobs", 2, "issue"), "0000000000"),
        (("outer", "jobs", 2, "receipt"), "b" * 64),
        (("outer", "tests"), 128),
        (("resources", "checks", 0, "cursor"), 0),
        (("resources", "checks", -1, "at"), 0),
        (("resources", "samples", 0, 1), 1),
        (("resources", "cold_peak_busy_pct"), 15.01),
        (("resources", "cold_min_free_mib"), 20479.0),
        (("resources", "max_check_age_ns"), 3_000_000_001),
        (("resources", "minimum_free_mib"), -0.1),
        (("independent", "files", "rgb"), -1),
        (("independent", "scores"), 384),
        (("independent", "effect"), False),
        (("independent", "score_max"), 0.001),
        (("independent", "logit_max"), 1.01e-4),
        (("independent", "probability_max"), -1e-5),
        (("unreviewed",), True),
    ],
)
def test_structural_verification_independent_of_archive_pin(published, path, value):
    header, rows, _ = published
    altered = deepcopy(header)
    edit(altered, path, value)
    with pytest.raises(ValueError):
        archive.envelope(altered, rows)


@pytest.mark.parametrize("field", ["V", "B", "effect", "post", "issue", "armed", "pre"])
def test_rows_cannot_change_under_public_receipt(published, field):
    header, rows, _ = published
    altered = list(rows)
    altered[0] = deepcopy(rows[0])
    q = altered[0]["requests"][0]
    if field in ("B", "V"):
        q[field]["rgb"] = "f" * 64
    elif field in ("pre", "post"):
        q[field]["scene"]["tick"] += 1
    elif field == "armed":
        q["armed"] = {"open": "silent"} if q["armed"] != {"open": "silent"} else {}
    elif field == "effect":
        if q["effect"]:
            q["effect"]["times"][-1] += 1
        else:
            q["effect"] = {"times": [0, 1]}
    else:
        q["issue"] = 1
    with pytest.raises(ValueError):
        archive.proofs(header, altered)


def test_refuse_unreviewed_or_partial_inputs_before_private_calls(
    published, monkeypatch, tmp_path
):
    header, rows, _ = published
    changed = {**header, "new_field": 0}
    with pytest.raises(ValueError, match="header"):
        archive.decode(archive.encode(changed, rows))
    with pytest.raises(ValueError, match="incomplete"):
        archive.decode(archive.encode(header, rows[:-1]))
    with pytest.raises(ValueError, match="incomplete"):
        archive.decode(archive.encode(header, rows + [rows[-1]]))
    path = tmp_path / "altered.gz"
    path.write_bytes(b"unused")
    with pytest.raises(ValueError, match="unrecognized"):
        recount.read(path)
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path)

    def never():
        raise AssertionError("ran a private computation after a partial write")

    monkeypatch.setattr(archive, "original", never)
    for file in archive.paths():
        file.write_bytes(b"partial")
        with pytest.raises(ValueError, match="partial"):
            archive.study(create=True)
        assert file.read_bytes() == b"partial"
        file.unlink()


def test_offline_html_contains_only_the_checked_data(published):
    _, rows, stats = published
    doc = replay.document(rows, stats).decode()
    assert "default-src 'none'" in doc and "/*VISIT_DATA*/" not in doc
    assert "http:" not in doc and "https:" not in doc
    payload = doc.split('id="evidence">', 1)[1].split("</script>", 1)[0]
    value = json.loads(payload)
    assert value == {
        "archive": archive.RAW,
        "primary": stats["primary"],
        "labels": stats["episodes"],
        "groups": stats["comparisons"]["groups"],
        "repeat": stats["comparisons"]["repeat"],
        "rows": rows,
    }
    altered = deepcopy(rows[0])
    altered["spec"]["word"] = "</script><div>"
    safe = replay.document([altered], stats).decode()
    assert "</script><div>" not in safe
    assert json.loads(safe.split('id="evidence">', 1)[1].split("</script>", 1)[0])[
        "rows"
    ] == [altered]


def test_rgb_replay_preserves_bytes():
    data = bytes(range(256)) * (960 * 576 * 3 // 256)
    key = sha256(data).hexdigest()
    with Image.open(BytesIO(replay.rgb_png(key, data))) as picture:
        assert picture.mode == "RGB" and picture.size == (960, 576)
        assert picture.tobytes() == data
    with pytest.raises(ValueError):
        replay.rgb_png(key, data[:-1])
    with pytest.raises(ValueError):
        replay.rgb_png("0" * 64, data)


@pytest.mark.parametrize(
    "name",
    [
        "../x",
        "images/../other",
        "other.html",
        "images/photo.png",
        "/image",
        r"images\file",
    ],
)
def test_replay_rejects_extra_or_unsafe_paths(tmp_path, name):
    folder = tmp_path / "unused"
    with pytest.raises(ValueError, match="file name"):
        replay.bundle(folder, {"index.html": b"test", name: b"other"}, create=True)
    assert not folder.exists()


def test_exclusive_replay_does_not_rewrite_a_partial_directory(tmp_path):
    folder = tmp_path / "example"
    files = {"index.html": b"offline", "images/" + "a" * 64 + ".png": b"fixture"}
    result = replay.bundle(folder, files, create=True)
    assert replay.bundle(folder, files) == result
    target = folder / "visit01.zip"
    with ZipFile(target) as z:
        assert z.namelist() == list(files)
    with pytest.raises(FileExistsError):
        replay.bundle(folder, files, create=True)
    (folder / "index.html").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        replay.bundle(folder, files)
    assert digest(target) == result["zip"]
    (folder / "extra").touch()
    with pytest.raises(ValueError, match="inventory"):
        replay.bundle(folder, files)
