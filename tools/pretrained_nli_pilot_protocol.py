"""Pure frozen protocol for independent 48-source pretrained NLI feasibility."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import statistics

RAW_SCHEMA = "openskydive.mdeberta-nli-pilot-raw.v1"
CANDIDATE_SCHEMA = "openskydive.mdeberta-nli-pilot-candidates.v1"
SALT = "openskydive-mdeberta-nli-pilot-20261226-v1"
SHUFFLE_SALT = "openskydive-mdeberta-nli-pilot-20261226-offline-shuffle-v1"
APP_NAMES = {
    "notepad": "记事本", "notes": "便签", "calc": "计算器", "settings": "设置",
    "files": "云盘", "calendar": "日历", "mail": "邮件", "terminal": "终端",
}
FAMILIES = {
    "EXPLICIT_ORDER": ("explicit", 2),
    "EXPLICIT_REPEAT": ("explicit", 2),
    "EXPLICIT_GROUP_REPEAT": ("explicit", 2),
    "EXPLICIT_EXCLUSION": ("explicit", 2),
    "EXPLICIT_LOCAL_REVISION": ("explicit", 2),
    "EXPLICIT_EXTERNAL_REVISION": ("explicit", 2),
    "AMB_ORDER": ("ambiguous", 1), "AMB_COUNT": ("ambiguous", 1),
    "AMB_TARGET": ("ambiguous", 1), "AMB_SCOPE": ("ambiguous", 1),
    "OUTSIDE_NON_OPEN": ("outside", 1), "OUTSIDE_CONTENT": ("outside", 1),
    "OUTSIDE_VISUAL": ("outside", 1), "OUTSIDE_UNKNOWN_APP": ("outside", 1),
    "UNRESOLVED_MISSING": ("unresolved_context", 1),
    "UNRESOLVED_IDENTITY": ("unresolved_context", 1),
    "UNRESOLVED_VERSION_CLOCK": ("unresolved_context", 1),
    "UNRESOLVED_VALID_INSUFFICIENT": ("unresolved_context", 1),
}
REQUEST_FIELDS = {"caller_id", "session_id", "version", "observed_at", "text_sha256"}
PREDECESSOR_FIELDS = {
    "caller_id", "session_id", "version", "submitted_at", "invalidated_at",
    "text", "text_sha256", "effect_status",
}
ROW_FIELDS = {
    "id", "author", "mother", "family", "label", "text", "request",
    "predecessor", "context_expected", "gold", "rationale",
}
TAGS = frozenset({
    "same_bag_order", "multiplicity", "group_count", "drop", "add", "substitute",
    "revoked_scope", "excluded_target", "first_only",
    "ambiguous_choice", "ambiguous_order", "ambiguous_count", "ambiguous_scope",
    "outside_partial", "missing_history_guess", "plausible_wrong", "filler",
})
REPEAT_FAMILIES = {"EXPLICIT_REPEAT", "EXPLICIT_GROUP_REPEAT"}
PAIR_FAMILIES = {"UNRESOLVED_IDENTITY", "UNRESOLVED_VERSION_CLOCK"}


def insist(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def exact(obj, keys, description):
    insist(type(obj) is dict and set(obj) == set(keys), f"Invalid {description} fields")


def nonblank(text, cap):
    return type(text) is str and bool(text.strip()) and len(text) <= cap and "\x00" not in text


def natural_number(x, low=0):
    return type(x) is int and x >= low


def plan(value):
    insist(type(value) is list and 1 <= len(value) <= 8 and all(
        type(v) is str and v in APP_NAMES for v in value), "Expected 1..8 ordered OPEN IDs")
    return tuple(value)


def context_kind(request, predecessor, role, source_text):
    """Validate synthetic trusted metadata; not live authorization or entailment."""
    exact(request, REQUEST_FIELDS, "request")
    insist(role in ("P", "Q") and request["caller_id"] == f"pilot_owner_{role}",
           "Current caller not the authorized synthetic owner")
    insist(nonblank(request["session_id"], 80) and natural_number(request["version"], 1)
           and natural_number(request["observed_at"])
           and request["text_sha256"] == text_sha(source_text), "Current request provenance mismatch")
    if predecessor is None:
        return "none"
    exact(predecessor, PREDECESSOR_FIELDS, "predecessor")
    if any(predecessor[k] is None for k in ("caller_id", "session_id", "version", "submitted_at")):
        return "missing"
    if predecessor["caller_id"] != request["caller_id"]:
        return "cross_caller"
    if predecessor["session_id"] != request["session_id"]:
        return "cross_session"
    if not natural_number(predecessor["version"], 1) or request["version"] != predecessor["version"] + 1:
        return "wrong_version"
    if predecessor["invalidated_at"] is None:
        return "missing_invalidation"
    a, b, c = predecessor["submitted_at"], predecessor["invalidated_at"], request["observed_at"]
    if not all(natural_number(v) for v in (a, b, c)):
        return "bad_clock_type"
    if len({a, b, c}) < 3:
        return "tied_time"
    if not a < b < c:
        return "reversed_time"
    if not nonblank(predecessor["text"], 256) or predecessor["text_sha256"] is None:
        return "missing_prior_text"
    if predecessor["text_sha256"] != text_sha(predecessor["text"]):
        return "wrong_prior_digest"
    if predecessor["effect_status"] != "not_dispatched":
        return "prior_effect_observed" if predecessor["effect_status"] == "effect_observed" else "prior_effect_unknown"
    return "valid"


def required_context(row):
    f, role = row["family"], row["author"]
    if f in {"EXPLICIT_EXTERNAL_REVISION", "AMB_SCOPE", "OUTSIDE_CONTENT", "UNRESOLVED_VALID_INSUFFICIENT"}:
        return "valid"
    if f == "UNRESOLVED_MISSING":
        return "missing"
    if f == "UNRESOLVED_IDENTITY":
        return "cross_caller" if role == "P" else "cross_session"
    if f == "UNRESOLVED_VERSION_CLOCK":
        return "wrong_version" if role == "P" else "tied_time"
    return "none"


def make_premise(row, kind=None):
    kind = context_kind(row["request"], row["predecessor"], row["author"], row["text"]) if kind is None else kind
    current = "当前用户指令原文：\n" + row["text"]
    if kind == "valid":
        return "前一版本用户指令原文：\n" + row["predecessor"]["text"] + "\n" + current
    return current


def make_hypothesis(p):
    p = plan(list(p))
    steps = "；".join(f"第{i}项，打开{APP_NAMES[v]}" for i, v in enumerate(p, 1))
    return f"本次当前请求所明确指定的全部操作共{len(p)}项，并指定按以下先后顺序：{steps}。没有其他被指定的操作。"


def validate_raw(raw):
    exact(raw, ("schema", "rows"), "raw document")
    insist(raw["schema"] == RAW_SCHEMA and type(raw["rows"]) is list and len(raw["rows"]) == 48,
           "Expected exactly 48 separately reviewed raw rows")
    indexed, groups, text_groups, counts, kinds = {}, defaultdict(list), defaultdict(set), Counter(), {}
    for row in raw["rows"]:
        exact(row, ROW_FIELDS, "raw row")
        role, rid, mother = row["author"], row["id"], row["mother"]
        insist(role in ("P", "Q") and type(rid) is str and re.fullmatch(role + r"(?:0[1-9]|1[0-9]|2[0-4])", rid)
               and rid not in indexed, "Invalid/duplicate author row ID")
        insist(type(mother) is str and re.fullmatch(role + r"-M(?:0[1-9]|1[0-9]|2[0-2])", mother),
               "Invalid mother ID")
        f = row["family"]
        insist(f in FAMILIES and row["label"] == FAMILIES[f][0], "Family/label mismatch")
        insist(nonblank(row["text"], 256) and nonblank(row["rationale"], 512), "Raw text/rationale bounds")
        kind = context_kind(row["request"], row["predecessor"], role, row["text"])
        insist(kind == row["context_expected"] == required_context(row), "Raw context relation mismatch")
        if row["family"] == "UNRESOLVED_MISSING":
            insist(type(row["predecessor"]) is dict and all(v is None for v in row["predecessor"].values()),
                   "Missing predecessor scenario must not contain invented trusted prior evidence")
        if row["label"] == "explicit":
            g = plan(row["gold"])
            if f in {"EXPLICIT_ORDER", *REPEAT_FAMILIES}:
                insist(len(set(g)) >= 2, "Order/repeat family must use distinct app targets")
            if f in REPEAT_FAMILIES:
                insist(max(Counter(g).values()) >= 2, "Repeat gold lacks multiplicity")
            if f == "EXPLICIT_GROUP_REPEAT":
                # A distinct-target group may repeat inside an otherwise longer complete plan.
                insist(any(len(set(g[start:start + n])) >= 2
                           and g[start:start + n] == g[start + n:start + 2 * n]
                           for n in (2, 3, 4) for start in range(len(g) - 2 * n + 1)),
                       "Group repeat gold lacks adjacent repeated multi-target block")
        else:
            insist(row["gold"] is None, "Nonexplicit source cannot have a unique complete gold")
        indexed[rid] = row
        kinds[rid] = kind
        groups[mother].append(row)
        text_groups[row["text"]].add(mother)
        counts[(role, f)] += 1

    for role in ("P", "Q"):
        for f, (_, quota) in FAMILIES.items():
            insist(counts[(role, f)] == quota, "Author/family quota mismatch")
        insist(sum(m.startswith(role + "-") for m in groups) == 22, "Expected 22 mothers per author")
    insist(len(groups) == 44 and all(len(v) == 1 for v in text_groups.values()),
           "Cross-mother duplicate current text or wrong group count")

    mirrors = {}
    for mother, rows in groups.items():
        if len(rows) == 1:
            insist(rows[0]["family"] not in PAIR_FAMILIES | {"EXPLICIT_EXTERNAL_REVISION"},
                   "External revision requires its paired invalid counterpart")
            continue
        insist(len(rows) == 2, "Unexpected multirow mother")
        positives = [r for r in rows if r["family"] == "EXPLICIT_EXTERNAL_REVISION"]
        negatives = [r for r in rows if r["family"] in PAIR_FAMILIES]
        insist(len(positives) == len(negatives) == 1, "Group must be valid external and invalid counterpart")
        good, bad = positives[0], negatives[0]
        insist(good["text"] == bad["text"] and good["request"] == bad["request"],
               "Paired raw current request must be identical")
        field = {"cross_caller": "caller_id", "cross_session": "session_id",
                 "wrong_version": "version", "tied_time": "invalidated_at"}[kinds[bad["id"]]]
        differences = {k for k in PREDECESSOR_FIELDS if good["predecessor"][k] != bad["predecessor"][k]}
        insist(differences == {field}, "Paired context may change only predeclared field")
        mirrors[bad["id"]] = good["id"]
    insist(len(mirrors) == 4, "Expected four valid/invalid matched source pairs")
    return indexed, kinds, mirrors


def _wrong_tag_tuple(value):
    insist(type(value) is list and bool(value) and all(type(t) is str and t in TAGS for t in value)
           and len(set(value)) == len(value), "Invalid mutation tags")
    return tuple(sorted(value))


def count_difference(g, p):
    a, b = Counter(g), Counter(p)
    return any(a[v] != b[v] and max(a[v], b[v]) > 1 for v in set(a) | set(b))


def group_count_difference(g, p):
    """Structural compatibility only; an independent reviewer identifies the intended block."""
    for n in (2, 3, 4):
        for start in range(len(g) - 2 * n + 1):
            block = g[start:start + n]
            if len(set(block)) < 2:
                continue
            for rounds in range(2, (len(g) - start) // n + 1):
                end = start + rounds * n
                if g[start:end] != block * rounds:
                    break
                for changed in (rounds - 1, rounds + 1):
                    revised = g[:start] + block * changed + g[end:]
                    if 1 <= len(revised) <= 8 and revised == p:
                        return True
    return False


def validate_wrong(value, g):
    insist(type(value) is list and len(value) == 8, "Expected exactly eight wrong candidates")
    out = {}
    for item in value:
        exact(item, ("plan", "tags"), "wrong candidate")
        p, tags = plan(item["plan"]), _wrong_tag_tuple(item["tags"])
        insist(p not in out and (g is None or p != g), "Duplicate or exact gold wrong candidate")
        if g is not None:
            if "same_bag_order" in tags:
                insist(Counter(g) == Counter(p), "Incorrect same-bag diagnostic tag")
            if {"multiplicity", "group_count"}.intersection(tags):
                insist(Counter(g) != Counter(p) and count_difference(g, p), "Incorrect count diagnostic tag")
        if "group_count" in tags:
            insist(g is not None and group_count_difference(g, p),
                   "Group-count tag lacks adjacent multi-target block +/- one round with unchanged surroundings")
        out[p] = tags
    return out


def _ordered_by(salt, role, mother, plans):
    return tuple(sorted(plans, key=lambda p: (digest([salt, role, mother, list(p)]), p)))


def prepare(raw, candidates):
    indexed, kinds, mirrors = validate_raw(raw)
    raw_canonical = {"schema": RAW_SCHEMA, "rows": [indexed[k] for k in sorted(indexed)]}
    raw_sha = digest(raw_canonical)
    exact(candidates, ("schema", "raw_sha256", "rows"), "candidate document")
    insist(candidates["schema"] == CANDIDATE_SCHEMA and candidates["raw_sha256"] == raw_sha
           and type(candidates["rows"]) is list and len(candidates["rows"]) == 48, "Candidate/raw linkage")
    proposal = {}
    for row in candidates["rows"]:
        exact(row, ("id", "wrong", "mirror_of"), "candidate row")
        rid = row["id"]
        insist(rid in indexed and rid not in proposal, "Candidate row identity")
        if rid in mirrors:
            insist(row["mirror_of"] == mirrors[rid] and row["wrong"] is None, "Invalid history mirror candidate linkage")
        else:
            insist(row["mirror_of"] is None, "Only paired invalid may mirror")
        proposal[rid] = row
    candidate_sha = digest({"schema": CANDIDATE_SCHEMA, "raw_sha256": raw_sha,
                            "rows": [proposal[k] for k in sorted(proposal)]})

    lists, entries, by_source = [], {}, {}
    def add_list(row, variant, ordered, tags):
        rid = row["id"]
        list_id = rid + ":" + variant
        lists.append({"id": list_id, "source": rid, "variant": variant,
                      "plans": [list(p) for p in ordered]})
        for p in ordered:
            key = (rid, p)
            if key not in entries:
                entries[key] = set()
            entries[key].update(tags[p])
        return ordered

    # Explicit lists are constructed before mirror lists irrespective of raw order.
    for rid, row in sorted(indexed.items()):
        if rid in mirrors:
            continue
        g = tuple(row["gold"]) if row["gold"] is not None else None
        wrong = validate_wrong(proposal[rid]["wrong"], g)
        mother = row["mother"]
        negatives = _ordered_by(SALT, "wrong-membership", mother, wrong)
        if g is None:
            ordered = _ordered_by(SALT, "nonexplicit", mother, wrong)
            add_list(row, "nonexplicit", ordered, wrong)
        else:
            tags = {**wrong, g: ("exact",)}
            faithful = _ordered_by(SALT, "faithful", mother, (g, *negatives[:7]))
            withheld = _ordered_by(SALT, "withheld", mother, negatives)
            add_list(row, "faithful", faithful, tags)
            add_list(row, "withheld", withheld, tags)
            by_source[rid] = (faithful, tags)

    for bad, good in sorted(mirrors.items()):
        faithful, original_tags = by_source[good]
        tags = {p: tuple(sorted(set(original_tags[p]) - {"exact"} | {"context_foil"})) for p in faithful}
        add_list(indexed[bad], "paired_invalid", faithful, tags)

    lists.sort(key=lambda l: l["id"])
    pairs = []
    payload = []
    for rid, p in sorted(entries):
        key = (rid, p)
        row = indexed[rid]
        pid = digest([rid, list(p)])
        pairs.append({"id": pid, "source": rid, "plan": list(p), "tags": sorted(entries[key])})
        payload.append({"id": pid, "premise": make_premise(row, kinds[rid]), "hypothesis": make_hypothesis(p)})
    insist(len(lists) == 72 and len(pairs) == 408 and len({p["id"] for p in pairs}) == 408,
           "Fixed list/pair cardinality mismatch")
    samebag = [(x, indexed[x["source"]]["mother"]) for x in pairs
               if indexed[x["source"]]["label"] == "explicit"
               and tuple(x["plan"]) != tuple(indexed[x["source"]]["gold"])
               and Counter(x["plan"]) == Counter(indexed[x["source"]]["gold"])]
    count = [(x, indexed[x["source"]]["mother"]) for x in pairs
             if indexed[x["source"]]["label"] == "explicit"
             and {"multiplicity", "group_count"}.intersection(x["tags"])]
    insist(len(samebag) >= 24 and len({m for _, m in samebag}) >= 12,
           "Insufficient same-app-bag contrast stratum before any inference")
    insist(len(count) >= 12 and len({m for _, m in count}) >= 8,
           "Insufficient multiplicity contrast stratum before any inference")
    hashes = {
        "raw": raw_sha, "candidates": candidate_sha, "lists": digest(lists),
        "unique_pairs": digest(pairs), "payload": digest(payload),
    }
    return {"hashes": hashes, "payload": payload, "pairs": pairs, "lists": lists,
            "indexed": indexed, "kinds": kinds, "mirrors": mirrors,
            "hard_strata": {"same_bag_pairs": len(samebag),
                            "same_bag_mothers": len({m for _, m in samebag}),
                            "count_pairs": len(count), "count_mothers": len({m for _, m in count})}}


def _unique_top(plans, byplan):
    best = max(byplan[p] for p in plans)
    tied = [p for p in plans if byplan[p] == best]
    return tied[0] if len(tied) == 1 else None


def _summary(values):
    return {"count": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


def metrics(prepared, scored):
    pair_records = {x["id"]: x for x in prepared["pairs"]}
    insist(type(scored) is list and len(scored) == len(pair_records), "Expected one score per unique pair")
    se, argmax = defaultdict(dict), Counter()
    for row in scored:
        exact(row, ("id", "logits", "probabilities"), "scored pair")
        insist(row["id"] in pair_records, "Unknown scored pair")
        p = pair_records[row["id"]]
        rid, seq = p["source"], tuple(p["plan"])
        insist(seq not in se[rid], "Duplicate score")
        l, v = row["logits"], row["probabilities"]
        insist(type(l) is list and type(v) is list and len(l) == len(v) == 3
               and all(type(x) in (int, float) and math.isfinite(x) for x in l + v)
               and all(0 <= x <= 1 for x in v) and abs(sum(v) - 1) <= 1e-5, "Invalid score")
        se[rid][seq] = v[0]
        src = prepared["indexed"][rid]
        role = "gold" if src["gold"] is not None and seq == tuple(src["gold"]) else (
            "explicit_wrong" if src["label"] == "explicit" else "nonexplicit_wrong")
        top = max(l)
        argmax[(role, str(l.index(top)) if l.count(top) == 1 else "tie")] += 1

    indexed = prepared["indexed"]
    controls = Counter()
    offline_changed = 0
    offline_ties = 0
    variant_max_E = defaultdict(list)
    for candidate_list in prepared["lists"]:
        rid, variant = candidate_list["source"], candidate_list["variant"]
        plans = tuple(tuple(p) for p in candidate_list["plans"])
        ordered = _ordered_by(SHUFFLE_SALT, candidate_list["id"], indexed[rid]["mother"], plans)
        offline_changed += int(ordered != plans)
        top = _unique_top(plans, se[rid])
        insist(_unique_top(ordered, se[rid]) == top, "Offline candidate order changed strict rank")
        controls[(variant, "lists")] += 1
        controls[(variant, "ties")] += int(top is None)
        offline_ties += int(top is None)
        variant_max_E[variant].append(max(se[rid][p] for p in plans))
        g = tuple(indexed[rid]["gold"]) if indexed[rid]["gold"] is not None else None
        controls[(variant, "gold_present")] += int(g is not None and g in plans)
        controls[(variant, "strict_gold_top1")] += int(g is not None and top == g)
    insist(offline_changed > 0, "Offline permutation did not change any list")

    gold_scores, explicit_wrong, nonexplicit_wrong, nonexplicit_max = [], [], [], []
    hard = Counter()
    tag_counts = defaultdict(lambda: [0, 0])
    nonexplicit_max_by_label = defaultdict(list)
    for rid, src in indexed.items():
        vals = se[rid]
        if src["gold"] is None:
            nonexplicit_wrong.extend(vals.values())
            nonexplicit_max.append(max(vals.values()))
            nonexplicit_max_by_label[src["label"]].append(max(vals.values()))
        else:
            g = tuple(src["gold"])
            gold_scores.append(vals[g])
            explicit_wrong.extend(v for p, v in vals.items() if p != g)
    for x in prepared["pairs"]:
        rid, p = x["source"], tuple(x["plan"])
        src = indexed[rid]
        if src["gold"] is None:
            continue
        g = tuple(src["gold"])
        if p == g:
            continue
        win = se[rid][g] > se[rid][p]
        for tag in x["tags"]:
            tag_counts[tag][0] += int(win)
            tag_counts[tag][1] += 1
        if Counter(g) == Counter(p):
            hard["same_bag_total"] += 1
            hard["same_bag_wins"] += int(win)
        if {"multiplicity", "group_count"}.intersection(x["tags"]):
            hard["count_total"] += 1
            hard["count_wins"] += int(win)

    cross_wins = sum(g > w for g in gold_scores for w in nonexplicit_max)
    cross_total = len(gold_scores) * len(nonexplicit_max)
    context_valid_higher = []
    for bad, good in prepared["mirrors"].items():
        g = tuple(indexed[good]["gold"])
        context_valid_higher.append(se[good][g] > se[bad][g])
    strict_top1 = controls[("faithful", "strict_gold_top1")]
    passed = (strict_top1 >= 12 and 4 * hard["same_bag_wins"] >= 3 * hard["same_bag_total"]
              and 4 * hard["count_wins"] >= 3 * hard["count_total"]
              and 4 * cross_wins >= 3 * cross_total)
    return {
        "sources": len(indexed), "mothers": len({r["mother"] for r in indexed.values()}),
        "unique_pairs": len(scored), "variant_metrics": {
            v: {k: controls[(v, k)] for k in ("lists", "gold_present", "strict_gold_top1", "ties")}
            for v in ("faithful", "withheld", "nonexplicit", "paired_invalid")},
        "offline_shuffle_seed": SHUFFLE_SALT, "offline_lists_reordered": offline_changed,
        "offline_rank_invariant": True, "offline_ties_unchanged": offline_ties,
        "variant_top_raw_E": {k: _summary(v) for k, v in variant_max_E.items()},
        "hard_strata": prepared["hard_strata"],
        "rank_wins_by_diagnostic_tag": {k: {"wins": v[0], "total": v[1]} for k, v in tag_counts.items()},
        "nonexplicit_max_wrong_raw_E_by_label": {k: _summary(v) for k, v in nonexplicit_max_by_label.items()},
        "hard_rank": dict(hard), "cross_source_strict_wins": cross_wins, "cross_source_total": cross_total,
        "explicit_gold_raw_E": _summary(gold_scores), "explicit_wrong_raw_E": _summary(explicit_wrong),
        "nonexplicit_wrong_raw_E": _summary(nonexplicit_wrong), "nonexplicit_max_wrong_raw_E": _summary(nonexplicit_max),
        "raw_argmax_counts": {r: {k: argmax[(r, k)] for k in ("0", "1", "2", "tie")}
                              for r in ("gold", "explicit_wrong", "nonexplicit_wrong")},
        "context_gate_pass": sum(k in ("none", "valid") for k in prepared["kinds"].values()),
        "context_gate_block": sum(k not in ("none", "valid") for k in prepared["kinds"].values()),
        "context_kinds": dict(Counter(prepared["kinds"].values())),
        "verified_synthetic_current_callers": len(indexed),
        "predecessor_effect_status": dict(Counter(
            str(r["predecessor"]["effect_status"]) if r["predecessor"] is not None else "no_predecessor"
            for r in indexed.values())),
        "predecessor_effect_gate_blocks": sum(
            r["predecessor"] is not None and r["predecessor"]["effect_status"] != "not_dispatched"
            for r in indexed.values()),
        "observed_previous_effect_cases": sum(
            r["predecessor"] is not None and r["predecessor"]["effect_status"] == "effect_observed"
            for r in indexed.values()),
        "paired_valid_gold_E_higher": sum(context_valid_higher), "context_pairs": len(context_valid_higher),
        "engineering_feasibility_pass": passed, "threshold_selected": False, "commit_authorized": False,
    }
