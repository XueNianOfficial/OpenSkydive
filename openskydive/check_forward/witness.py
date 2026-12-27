"""Second event walk. Start from physical rows, version lifetimes and Decimal journal stamps."""

from collections import Counter, defaultdict
from decimal import Decimal
from random import Random

from . import require

SCALE = 1_000_000


def tick(value):
    value = Decimal(str(value)).scaleb(6)
    require(value.is_finite() and value == value.to_integral_value(), "fractional ns")
    return int(value)


def uniquely(items):
    (value,) = items
    return value


def routes(data, evidence, observed):
    """Merge transitions into a time-ordered sweep; compare with the interval lookup."""
    j = data["journal"]
    events = defaultdict(list)
    for q in data["calls"]:
        events[q["start"]].append(("open", q))
        events[q["exit"]].append(("exit", q))
    for item in j["readings"]:
        if item["reason"] != "cache" and "published_at" in item:
            events[tick(item["published_at"])].append(("real", item))
    closed = tick(j["producer_end"]["closing_at"])
    for item in data["entries"]:
        events[item["entry"]].append(("probe", item))
    current = latest = None
    n = 0
    assigned = {item["entry_seq"]: item for item in j["readings"]}
    for at, batch in sorted(events.items()):
        tie = any(label != "probe" for label, _ in batch)
        for label, e in batch:
            if label != "probe":
                continue
            n += 1
            k = e["entry_seq"]
            start = tick(evidence["captures"][k - 1]["frame_start"])
            category = "idle"
            if at >= closed:
                category = "closed"
            elif tie:
                category = "tie"
            elif current is not None:
                lower = current["minimum"]
                category = "check" if lower else "read"
                if k <= lower or start < current["after"]:
                    category = "early"
                elif (
                    latest
                    and latest["seq"] <= lower
                    and tick(latest["source_start"]) >= current["after"]
                ):
                    category = "risk"
            line = observed["frames"][k - 1]
            require(
                line["category"] == category
                and line["call"] == (current["id"] if current else None)
                and e["prior"] == (latest["seq"] if latest else None)
                and e["result"] == assigned[k]["seq"]
                and e["entry"] == tick(assigned[k]["entry"])
                and e["forced"] is (data["name"][-1] == "F" and e["eligible"]),
                "independent causal marker mismatch",
            )
        for label, e in batch:
            if label == "open":
                require(current is None, "overlapping outer calls")
                current = e
            elif label == "exit":
                require(e is current, "exited a different call")
                current = None
            elif label == "real":
                latest = e
    require(current is None and n == len(j["readings"]), "incomplete sweep")
    return n


def exposures(data, evidence, observed, receipt, numeric):
    """Separate summation for changed captures, signal opportunities and job endpoints."""
    cost = observed["cost"]
    a, b = data["t0"], data["t0"] + 10**10
    captures, draws = evidence["captures"], evidence["draws"]
    models = evidence["models"]
    require(
        cost["capture"] == len([f for f in captures if a <= f["start_ns"] < b])
        and cost["reader"] == len([m for m in models["reader"] if a <= m["start"] < b]),
        "different fixed interval",
    )
    start, stop = receipt["samples"]
    used = sum(100 * (stop[k] - start[k]) for k in ("kernel", "user"))
    life = sum(100 * receipt["final"][k] for k in ("kernel", "user"))
    offsets = [
        abs(s[k] - t) for s, t in ((start, a), (stop, b)) for k in ("before", "after")
    ]
    require(
        used == cost["cpu"]
        and life == cost["lifetime_cpu"]
        and cost["endpoints_ok"] is (max(offsets) <= 5_000_000),
        "different job CPU",
    )
    changes = []
    for k in numeric["draw_changes"]:
        current = draws[k]
        if current["action"] is None:
            continue
        end = a + current["slot"] * 10**9 + 960_000_000
        if k + 1 < len(draws):
            end = min(end, draws[k + 1]["start"])
        changes.append(
            (
                k,
                [
                    f["seq"]
                    for f in captures
                    if current["ack"] <= f["start_ns"] < end and f["end_ns"] < end
                ],
            )
        )
    require(
        changes == [(r["draw"], r["frames"]) for r in observed["draws"]]
        and sum(len(v) == 0 for _, v in changes) == cost["uncovered"],
        "different coverage intervals",
    )
    j = data["journal"]
    signals = {
        o["seq"]: o
        for o in j["readings"]
        if "published_at" in o and o["reason"] != "cache" and o["seq"] == o["source"]
    }
    changed = {
        k
        for k in range(2, len(captures) + 1)
        if captures[k - 2]["rgb"] != captures[k - 1]["rgb"]
    }
    require(sorted(changed) == numeric["changed"], "different bytewise changes")
    gaps = 0
    for q, w in zip(data["calls"], observed["windows"], strict=True):
        candidates, eligible = [], []
        for f in captures[q["minimum"] :]:
            if tick(f["frame_end"]) > q["exit"]:
                break
            if tick(f["frame_start"]) < q["after"]:
                continue
            seq = f["seq"]
            candidates.append(seq)
            if seq not in signals:
                continue
            o = signals[seq]
            at = tick(o["published_at"])
            generations = [
                g for g in j["generations"] if tick(g["end"]) <= max(at, q["start"])
            ]
            floor = tick(generations[-1]["boundary"]) if generations else 0
            if (
                at <= q["exit"]
                and at < tick(j["producer_end"]["closing_at"])
                and len(generations) == o["generation"] == o["signal_generation"]
                and tick(f["frame_start"]) >= floor
            ):
                eligible.append(seq)
        different, visible = (
            changed.intersection(candidates),
            changed.intersection(eligible),
        )
        gaps += int(q["purpose"] == "verify" and bool(different) and not visible)
        first_after = next(
            (s for s in candidates if tick(captures[s - 1]["frame_end"]) >= q["start"]),
            None,
        )
        require(
            w["call"] == q["id"]
            and w["changes"] == sorted(different)
            and w["published_changes"] == sorted(visible)
            and w["first"] == min(candidates, default=None)
            and w["first_real"] == min(eligible, default=None)
            and w["first_after"] == first_after
            and w["gap"] is (bool(different) and not visible),
            "different qualified changes or first endpoints",
        )
    require(gaps == cost["unpublished"], "different check gap count")


def page_events(data):
    """Use the final event log and list increments as a second index into the dispatch record."""
    groups = defaultdict(list)
    state = data["page"][-1]["state"]
    appends = []
    edits = Counter()
    for event in data["page"]:
        k, name = event["action"], event["kind"]
        if k is None:
            continue
        groups[k].append(event)
        if name == "append":
            appends.append(k)
            pos = event["ordinal"]
            require(
                pos == len(appends) - 1
                and all(
                    state["log"][pos][field] == val
                    for field, val in event["record"].items()
                ),
                "wrong final event",
            )
        if name == "increment":
            item = event["effect"]
            require(
                event["index"] == edits[item]
                and event["value"] == state[item][edits[item]],
                "different physical effect assignment",
            )
            edits[item] += 1
    require(
        len(appends) == len(state["log"]) == len(set(appends)) == len(data["trusted"])
        and edits["saves"] == len(state["saves"])
        and edits["opens"] == len(state["opens"]),
        "incomplete physical assignment",
    )
    return groups, state["log"]


def verify_rows(data, evidence, rows, observations):
    j = data["journal"]
    origin = j["origin_ns"]
    events = defaultdict(lambda: defaultdict(list))
    for item in data["events"]:
        events[item["request"]][item["kind"]].append(item)
    actual = [d for d in data["deliveries"] if d["item"]["kind"] == "request"]
    groups, log = page_events(data)
    require(len(rows) == len(actual) == 20, "incomplete request table")
    for i, row in enumerate(rows):
        t = row["times"]
        version = 4 + i + i // 2
        request = j["requests"][version - 1]
        entry = actual[i]
        start = entry["inserted"]
        close = data["t0"] + (1000 * (i // 2) + 960) * SCALE
        expiry = origin + tick(request["invalidated_at"])
        last = min(expiry, close, actual[i + 1]["inserted"] if not i % 2 else close)
        expected = {
            "arrival": start,
            "d": entry["item"]["due"],
            "wake": entry["wake"],
            "notify": entry["notified"],
            "until": last,
            "invalidated": expiry,
            "close": close,
            "planned_until": actual[i + 1]["item"]["due"] if i % 2 == 0 else close,
            "submit": origin + tick(request["submitted_at"]),
            "registered": origin + tick(request["registered_at"]),
            "receive": uniquely(events[i]["received"])["at"],
            "register_end": uniquely(events[i]["registered"])["at"],
        }
        for name, phase in (
            ("work", "acquire"),
            ("release", "release"),
            ("handled", "handled"),
            ("settle_start", "settle_start"),
            ("settle_end", "settle_end"),
        ):
            if events[i][phase]:
                expected[name] = uniquely(events[i][phase])["at"]
        calls = [c for c in data["calls"] if c["version"] == version]
        if calls:
            initial = calls[0]
            expected["read_entry"] = origin + initial["start"]
            if (
                initial["disposition"] == "available"
                and initial["classified"] < last - 1
            ):
                expected["read"] = origin + initial["exit"]
            w = observations["windows"][initial["id"]]
            if w["first"] is not None:
                expected["first_capture"] = evidence["captures"][w["first"] - 1][
                    "end_ns"
                ]
            if w["first_real"] is not None:
                source = uniquely(
                    o for o in j["readings"] if o["seq"] == w["first_real"]
                )
                expected["first_signal"] = origin + tick(source["published_at"])
        commands = [
            c
            for c in j["commands"]
            if c["version"] == version and c["purpose"] != "receipt"
        ]
        if commands:
            expected["proposal"] = origin + tick(commands[0]["end"])
        actions = [
            (k, a) for k, a in enumerate(j["actions"]) if a["version"] == version
        ]
        require(
            row["version"] == version
            and row["actions"] == [k for k, _ in actions]
            and row["calls"] == [q["id"] for q in calls]
            and row["command_prefix"] == [c["event"] for c in commands]
            and row["proposals"] == [c["proposal"] for c in commands],
            "different version owner",
        )
        applications = []
        valid = bool(actions) and not any(
            events[i][status] for status in ("withdrawn", "timeout", "unresolved")
        )
        keys, opens, saves = [], [], []
        for (k, a), effect in zip(actions, row["effects"], strict=True):
            before = uniquely(e for e in groups[k] if e["kind"] == "before_input")
            require(
                before["state"]["scene"] == effect["before"],
                "different initial action state",
            )
            for phase in ("issue", "sent"):
                expected.setdefault(phase, origin + tick(a[phase]))
                if a["kind"] == "open":
                    expected.setdefault("open_" + phase, origin + tick(a[phase]))
            for e in groups[k]:
                if e["kind"] == "applied":
                    applications.append(e["at"])
                    expected.setdefault("first_apply", e["at"])
                    expected["apply"] = e["at"]
                elif e["kind"] == "increment":
                    (opens if e["effect"] == "opens" else saves).append(e["value"])
                    expected.setdefault("mutation", e["at"])
                elif e["kind"] == "append":
                    ordinal = e["ordinal"]
                    original = log[ordinal]
                    keys.append(original["event"])
                    taken = uniquely(x for x in groups[k] if x["kind"] == "take")
                    browser = data["trusted"][ordinal]
                    require(
                        effect["delivery"]["ordinal"] == ordinal
                        and effect["delivery"]["interval"][-1] == taken["end"],
                        "different queue event",
                    )
                    valid = (
                        valid
                        and original["outcome"] == "applied"
                        and browser["trusted"] is True
                        and taken["end"] + 1 < last
                        and a["input"] == taken["value"]
                    )
            valid = (
                valid
                and not a.get("input_blocked")
                and a["goal"] == row["target"]
                and len(a["checks"]) > 0
                and a["checks"][-1]["verdict"] == "accept"
            )
            if a["checks"] and a["checks"][-1]["verdict"] == "accept":
                at = origin + tick(a["checks"][-1]["at"])
                expected.setdefault("first_accept_raw", at)
                if a["kind"] != "page":
                    expected["accept_raw"] = at
                    if at < last - 1:
                        expected["accept"] = at
        txs = [
            tx
            for tx in j["transactions"]
            if tx["version"] == version and tx["delivery"]
        ]
        if txs:
            delivery = uniquely(txs)["delivery"]
            expected["consumer_end"] = origin + tick(delivery["end"])
            if delivery["result"] == "committed":
                expected["commit"] = uniquely(
                    e for e in events[i]["guard"] if e["point"] == "commit"
                )["permission"]["finished"]
        endpoint = None
        if valid and row["operation"] == "save":
            a = actions[0][1]
            correct = (
                len(actions) == 1
                and keys == ["save"]
                and not opens
                and "commit" in expected
                and saves == [[row["target"], f"项目进度{i // 2:02d}完成"]]
                and [g[1] for g in a["guards"]] == [True, True]
                and a["checks"][-1]["mismatch"] < 0.5
                and len(commands) == 2
            )
            if correct:
                endpoint = max(
                    *applications, expected["consumer_end"], expected["accept_raw"]
                )
        elif valid and row["code"] != "O":
            initial = uniquely(
                e for e in groups[actions[0][0]] if e["kind"] == "before_input"
            )
            page = initial["state"]["scene"]["page"]
            scene = data["deliveries"][4 * (i // 2)]["item"]["value"]
            require(scene["slot"] == i // 2, "different fixture")
            apps = Random(initial["state"]["scene"]["seed"]).sample("ABCDEFGHIJKL", 12)
            route = (
                [row["target"]]
                if row["target"] in apps[6 * page : 6 * page + 6]
                else [">", row["target"]]
            )
            if (
                keys == route
                and opens == [row["target"]]
                and not saves
                and row["proposals"] == [ord(row["target"]) - 65]
            ):
                endpoint = max(
                    *applications, expected["handled"], expected["accept_raw"]
                )
        expected_y = (
            endpoint is not None
            and start <= endpoint < last - 1
            and not row["harm"]
            and not row.get("group_veto", False)
        )
        require(
            expected_y == bool(row["Y"])
            and (endpoint if expected_y else None) == t.get("completion"),
            "physical completion mismatch",
        )
        for field in (
            "arrival",
            "d",
            "wake",
            "notify",
            "until",
            "invalidated",
            "close",
            "planned_until",
            "submit",
            "registered",
            "receive",
            "register_end",
            "work",
            "release",
            "handled",
            "settle_start",
            "settle_end",
            "read_entry",
            "read",
            "first_capture",
            "first_signal",
            "proposal",
            "issue",
            "sent",
            "open_issue",
            "open_sent",
            "first_apply",
            "apply",
            "mutation",
            "first_accept_raw",
            "accept_raw",
            "accept",
            "commit",
            "consumer_end",
        ):
            require(
                t.get(field) == expected.get(field), "different raw clock: " + field
            )
    return len(rows)


def check(data, evidence, receipt, rows, observations, numeric):
    exposures(data, evidence, observations, receipt, numeric)
    return {
        "probes": routes(data, evidence, observations),
        "requests": verify_rows(data, evidence, rows, observations),
        "checks": observations["cost"]["checks"],
        "method": "decimal_event_sweep",
    }
