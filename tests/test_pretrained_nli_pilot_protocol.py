"""Pure structural fixtures only; never use these placeholder rows for model scoring."""
from copy import deepcopy
from itertools import permutations, product

import pytest
from tools import pretrained_nli_pilot_protocol as p


def structural_fixture():
    rows = []
    for role in ("P", "Q"):
        next_id, next_mother = 1, 1
        ext = []
        for family, (label, quota) in p.FAMILIES.items():
            for _ in range(quota):
                rid = f"{role}{next_id:02}"
                next_id += 1
                if family in p.PAIR_FAMILIES:
                    good = ext[0 if family == "UNRESOLVED_IDENTITY" else 1]
                    row = deepcopy(good)
                    row.update(id=rid, family=family, label=label, gold=None)
                    kind = p.required_context(row)
                    changes = {"cross_caller": ("caller_id", "other_synthetic_caller"),
                               "cross_session": ("session_id", "other_synthetic_session"),
                               "wrong_version": ("version", 0),
                               "tied_time": ("invalidated_at", row["request"]["observed_at"])}
                    k, v = changes[kind]
                    row["predecessor"][k] = v
                    row["context_expected"] = kind
                    rows.append(row)
                    continue
                text = f"Opaque structural fixture {rid}"
                req = {"caller_id": f"pilot_owner_{role}", "session_id": f"session_{rid}",
                       "version": 1, "observed_at": 30, "text_sha256": p.text_sha(text)}
                row = {"id": rid, "author": role, "mother": f"{role}-M{next_mother:02}",
                       "family": family, "label": label, "text": text, "request": req,
                       "predecessor": None, "context_expected": "none", "gold": None,
                       "rationale": "Structure-only placeholder; not semantically labelled."}
                next_mother += 1
                kind = p.required_context(row)
                if kind == "valid":
                    req["version"] = 2
                    old = f"Opaque prior fixture {rid}"
                    row["predecessor"] = {"caller_id": req["caller_id"], "session_id": req["session_id"],
                                          "version": 1, "submitted_at": 10, "invalidated_at": 20,
                                          "text": old, "text_sha256": p.text_sha(old),
                                          "effect_status": "not_dispatched"}
                elif kind == "missing":
                    req["version"] = 2
                    row["predecessor"] = dict.fromkeys(p.PREDECESSOR_FIELDS)
                row["context_expected"] = kind
                if label == "explicit":
                    g = ["notepad", "notes", "calc"]
                    if family == "EXPLICIT_REPEAT":
                        g = ["notepad", "notepad", "notes"]
                    if family == "EXPLICIT_GROUP_REPEAT":
                        g = ["notepad", "notes", "notepad", "notes"]
                    row["gold"] = g
                if family == "EXPLICIT_EXTERNAL_REVISION":
                    ext.append(row)
                rows.append(row)
    raw = {"schema": p.RAW_SCHEMA, "rows": rows}
    indexed, _, mirrors = p.validate_raw(raw)
    raw_sha = p.digest({"schema": p.RAW_SCHEMA, "rows": [indexed[k] for k in sorted(indexed)]})
    candidates = []
    for rid, r in indexed.items():
        if rid in mirrors:
            candidates.append({"id": rid, "wrong": None, "mirror_of": mirrors[rid]})
            continue
        g = tuple(r["gold"]) if r["gold"] is not None else None
        plans = {}
        if g:
            for x in sorted(set(permutations(g)) - {g})[:3]:
                plans[x] = ["same_bag_order"]
            if r["family"] in p.REPEAT_FAMILIES:
                plans[g + (g[0],)] = ["multiplicity"]
                if r["family"] == "EXPLICIT_GROUP_REPEAT":
                    plans[g[2:]] = ["group_count"]
                else:
                    plans[g[1:]] = ["multiplicity"]
        for n in (1, 2, 3):
            for x in product(p.APP_NAMES, repeat=n):
                if len(plans) == 8:
                    break
                if x != g:
                    plans.setdefault(x, ["filler"])
            if len(plans) == 8:
                break
        candidates.append({"id": rid, "wrong": [{"plan": list(x), "tags": t} for x, t in plans.items()],
                           "mirror_of": None})
    return raw, {"schema": p.CANDIDATE_SCHEMA, "raw_sha256": raw_sha, "rows": candidates}


def test_cardinality_hash_and_private_labels_absent():
    raw, candidate = structural_fixture()
    ready = p.prepare(raw, candidate)
    assert len(ready["payload"]) == len(ready["pairs"]) == 408
    assert len(ready["lists"]) == 72
    assert len(ready["mirrors"]) == 4
    assert len({r["mother"] for r in ready["indexed"].values()}) == 44
    assert all(set(x) == {"id", "premise", "hypothesis"} for x in ready["payload"])
    # Round-trip row reordering must not change canonical hashes.
    raw2, cand2 = deepcopy(raw), deepcopy(candidate)
    raw2["rows"].reverse()
    cand2["rows"].reverse()
    assert ready["hashes"] == p.prepare(raw2, cand2)["hashes"]


def test_paired_context_candidate_identity_and_gate():
    raw, candidate = structural_fixture()
    ready = p.prepare(raw, candidate)
    lists = {x["id"]: x for x in ready["lists"]}
    for bad, good in ready["mirrors"].items():
        assert lists[bad + ":paired_invalid"]["plans"] == lists[good + ":faithful"]["plans"]
        assert ready["indexed"][bad]["text"] == ready["indexed"][good]["text"]
        bad_premise = p.make_premise(ready["indexed"][bad])
        good_premise = p.make_premise(ready["indexed"][good])
        assert "前一版本用户指令原文" not in bad_premise
        assert "前一版本用户指令原文" in good_premise
    valid = next(r for r in raw["rows"] if r["context_expected"] == "valid")
    wrong = deepcopy(valid)
    wrong["predecessor"]["text_sha256"] = "0" * 64
    assert p.context_kind(wrong["request"], wrong["predecessor"], wrong["author"], wrong["text"]) == "wrong_prior_digest"
    wrong = deepcopy(valid)
    wrong["predecessor"]["effect_status"] = "effect_observed"
    assert p.context_kind(wrong["request"], wrong["predecessor"], wrong["author"], wrong["text"]) == "prior_effect_observed"
    wrong = deepcopy(valid)
    wrong["request"]["caller_id"] = "unverified_caller"
    with pytest.raises(ValueError):
        p.context_kind(wrong["request"], wrong["predecessor"], wrong["author"], wrong["text"])


def test_reject_counterfeit_and_duplicate_candidates():
    raw, candidate = structural_fixture()
    bad = deepcopy(raw)
    bad["rows"][0]["request"]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        p.prepare(bad, candidate)
    bad = deepcopy(candidate)
    x = next(r for r in bad["rows"] if r["wrong"] is not None)
    x["wrong"][1] = deepcopy(x["wrong"][0])
    with pytest.raises(ValueError):
        p.prepare(raw, bad)
    bad = deepcopy(candidate)
    x = next(r for r in bad["rows"] if r["mirror_of"] is not None)
    x["mirror_of"] = "P01"
    with pytest.raises(ValueError):
        p.prepare(raw, bad)


def test_repeated_hypothesis_preserves_count_and_order():
    h = p.make_hypothesis(["notes", "notes", "mail"])
    assert "共3项" in h
    assert h.count("打开便签") == 2
    assert "第1项，打开便签；第2项，打开便签；第3项，打开邮件" in h


def test_synthetic_scores_strict_ties_and_shuffle():
    raw, candidate = structural_fixture()
    ready = p.prepare(raw, candidate)
    scores = []
    first = None
    for x in ready["pairs"]:
        row = ready["indexed"][x["source"]]
        gold = row["gold"] == x["plan"]
        score = {"id": x["id"], "logits": [2.0, 0.0, -1.0] if gold else [-1.0, 1.0, -1.0],
                 "probabilities": [0.9, 0.05, 0.05] if gold else [0.1, 0.8, 0.1]}
        if gold and first is None:
            first = score
        scores.append(score)
    m = p.metrics(ready, scores)
    assert m["variant_metrics"]["faithful"]["strict_gold_top1"] == 24
    assert m["variant_metrics"]["withheld"]["gold_present"] == 0
    assert m["variant_metrics"]["withheld"]["ties"] == 24
    assert m["cross_source_strict_wins"] == m["cross_source_total"] == 576
    assert m["offline_rank_invariant"] and m["offline_lists_reordered"] > 0
    assert m["paired_valid_gold_E_higher"] == m["context_pairs"] == 4
    assert m["verified_synthetic_current_callers"] == 48
    assert m["context_gate_block"] == 6 and m["predecessor_effect_gate_blocks"] == 2
    assert m["observed_previous_effect_cases"] == 0
    assert not m["threshold_selected"]
    assert m["engineering_feasibility_pass"] and not m["commit_authorized"]
    first["logits"] = [-1.0, 1.0, -1.0]
    first["probabilities"] = [0.1, 0.8, 0.1]
    tied = p.metrics(ready, scores)
    assert tied["variant_metrics"]["faithful"]["strict_gold_top1"] == 23
    assert tied["variant_metrics"]["faithful"]["ties"] == 1
    assert tied["offline_rank_invariant"]

@pytest.mark.parametrize("gold", [
    ["notepad", "notes", "notepad", "notes"],
    ["files", "notepad", "notes", "notepad", "notes", "calc"],
    ["files", "notepad", "notes", "calc", "notepad", "notes", "calc", "calendar"],
    ["notepad", "notes", "calc", "files", "notepad", "notes", "calc", "files"],
])
def test_group_repeat_accepts_adjacent_subblock_and_original_periodic_shapes(gold):
    raw, _ = structural_fixture()
    row = next(r for r in raw["rows"] if r["family"] == "EXPLICIT_GROUP_REPEAT")
    row["gold"] = gold
    p.validate_raw(raw)


@pytest.mark.parametrize("gold", [
    ["notepad", "notepad", "notepad", "notepad"],
    ["files", "notepad", "notes", "calc", "notepad", "notes", "calendar"],
    ["notepad", "notes", "notes", "notepad"],
    ["files", "notepad", "notes", "notepad", "notes", "calc", "mail", "settings", "terminal"],
])
def test_group_repeat_rejects_single_target_gapped_reversed_and_overlong(gold):
    raw, _ = structural_fixture()
    row = next(r for r in raw["rows"] if r["family"] == "EXPLICIT_GROUP_REPEAT")
    row["gold"] = gold
    with pytest.raises(ValueError):
        p.validate_raw(raw)


def test_group_count_tag_still_checks_changed_multiplicity_with_prefix_suffix():
    g = ("files", "notepad", "notes", "notepad", "notes", "calc")
    fewer = ["files", "notepad", "notes", "calc"]
    wrong = [{"plan": fewer, "tags": ["group_count"]}] + [
        {"plan": [a], "tags": ["filler"]} for a in list(p.APP_NAMES)[:7]
    ]
    p.validate_wrong(wrong, g)
    # A changed singleton outside the repeated block is not an actual count change.
    tagged_unrelated = deepcopy(wrong)
    tagged_unrelated[0]["plan"] = ["calendar", "notepad", "notes", "notepad", "notes", "calc"]
    with pytest.raises(ValueError):
        p.validate_wrong(tagged_unrelated, g)


def test_group_count_exact_round_change_with_surroundings():
    g = ("files", "notepad", "notes", "notepad", "notes", "calc")
    assert p.group_count_difference(g, ("files", "notepad", "notes", "calc"))
    assert p.group_count_difference(g, ("files", "notepad", "notes", "notepad", "notes", "notepad", "notes", "calc"))
    # A single repeated target deletion would have satisfied the old generic count check.
    one_target_deleted = ("files", "notes", "notepad", "notes", "calc")
    assert p.count_difference(g, one_target_deleted)
    assert not p.group_count_difference(g, one_target_deleted)
    # Removing a round but moving the unrelated prefix is not the same change.
    assert not p.group_count_difference(g, ("notepad", "notes", "files", "calc"))
    assert not p.group_count_difference(("notepad", "notepad", "notes"), ("notepad", "notes"))
    assert not p.group_count_difference(g, ("files", "calc"))


def test_group_count_tag_rejects_generic_multiplicity_but_multiplicity_unchanged():
    g = ("files", "notepad", "notes", "notepad", "notes", "calc")
    wrong = [{"plan": ["files", "notes", "notepad", "notes", "calc"], "tags": ["group_count"]}] + [
        {"plan": [a], "tags": ["filler"]} for a in list(p.APP_NAMES)[:7]
    ]
    with pytest.raises(ValueError):
        p.validate_wrong(wrong, g)
    wrong[0]["tags"] = ["multiplicity"]
    p.validate_wrong(wrong, g)
    wrong[0]["tags"] = ["group_count"]
    with pytest.raises(ValueError):
        p.validate_wrong(wrong, None)
