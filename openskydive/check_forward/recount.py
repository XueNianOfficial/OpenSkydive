"""Independent integer/Decimal recount. No imports from the collector or the scorer."""

from collections import Counter, defaultdict
from decimal import ROUND_CEILING, Decimal
from itertools import accumulate

from . import require

M = 10**6
METRICS = ("Y", "T_a", "T_d", "first30_a", "first30_d")


def ranks(layouts):
    """Convolve the histogram six times, retaining multiplicity of equal layout effects."""
    require(
        len(layouts) == 6 and all(type(x) is int for x in layouts), "layout population"
    )
    frequencies = {0: 1}
    for _ in range(6):
        new = Counter()
        for picked in layouts:
            for subtotal, n in frequencies.items():
                new[subtotal + picked] += n
        frequencies = new
    counts = sorted(frequencies)
    cumulative = list(accumulate(frequencies[x] for x in counts))
    require(cumulative[-1] == 46656, "layout multiplicity")
    return [
        next(x for x, n in zip(counts, cumulative, strict=True) if n >= rank)
        for rank in (1167, 45490)
    ]


def quantile(values, percent):
    sample = sorted(x for x in values if x is not None)
    if not sample:
        return None
    n = Decimal(len(sample) - 1) * Decimal(percent) / 100
    lower, upper = int(n), int(n.to_integral_value(rounding=ROUND_CEILING))
    return Decimal(sample[lower]) + (n - lower) * Decimal(sample[upper] - sample[lower])


def check_times(values, actual, *, elapsed=True):
    times = [x for x in values if x is not None]
    fields = {"n", "observed", "missing", "min", "max", "p50", "p95"}
    if elapsed:
        fields.add("under30")
    require(
        type(actual) is dict
        and actual.keys() == fields
        and all(type(v) is int for v in times)
        and all(type(actual[k]) is int for k in ("n", "observed", "missing"))
        and len(values) == actual["n"]
        and len(times) == actual["observed"]
        and actual["missing"] == values.count(None)
        and all(
            type(actual[k]) is (int if times else type(None)) for k in ("min", "max")
        )
        and actual["min"] == min(times, default=None)
        and actual["max"] == max(times, default=None),
        "different conditional clock population",
    )
    if elapsed:
        require(
            type(actual["under30"]) is int
            and actual["under30"] == sum(0 <= v < 30_000_000 for v in times),
            "different first response",
        )
    for p in (50, 95):
        value = actual["p" + str(p)]
        require(
            (value is None or type(value) in (float, int))
            and (Decimal(str(value)) if value is not None else None)
            == quantile(times, p),
            "conditional interpolation",
        )


def assignments(spec):
    """Independently expand in pair/request order, computing the reversed second wave."""
    primaries = ("FC", "FC", "CF", "FC", "CF", "CF")
    per_code = {
        code: (action, limit * M) for code, action, _, limit, _ in spec["requests"]
    }
    for p in range(1, 13):
        layout = p - 1 if p <= 6 else 12 - p
        order = primaries[layout][:: 1 if p <= 6 else -1]
        values = dict(zip(spec["layout_columns"], spec["layouts"][layout], strict=True))
        for i in range(20):
            slot = i // 2
            data = spec["slots"][slot]
            code, target = data[-2:] if i % 2 else data[5:7]
            app = values[target]
            page = int(values["a"]) ^ int(data[3] == "b")
            due = 1000 * slot + (data[7 + layout % 2] if i % 2 else 160)
            op, deadline = per_code[code]
            for arm in ("C", "F"):
                yield {
                    "pair": f"P{p:02d}",
                    "wave": 1 + int(p > 6),
                    "layout": layout,
                    "position": order.index(arm),
                    "arm": arm,
                    "request": i,
                    "slot": data[1],
                    "code": code,
                    "operation": op,
                    "target": app,
                    "deadline": deadline,
                    "due": due * M,
                    "close": (1000 * slot + 960) * M,
                    "page_change": None
                    if op == "save"
                    else app not in values[f"page{page}"],
                }


def score(row):
    t = row["times"]
    end = t.get("evidence_end")
    complete = (
        end is not None
        and row["status"] == "correct"
        and not row["harm"]
        and row["code"] != "O"
        and not row.get("group_veto", False)
        and t["arrival"] <= end <= t["until"] - 2
    )
    require(
        int(complete) == row["Y"]
        and (end if complete else None) == t.get("completion"),
        "different completion eligibility",
    )
    for code in "ad":
        start = t.get("arrival" if code == "a" else "d")
        stop = t.get("until" if code == "a" else "planned_until")
        latency = end - start if complete and start <= end <= stop - 2 else None
        within = latency is not None and latency < row["deadline"]
        early = complete and start <= t["issue"] <= min(stop - 2, start + 30 * M - 1)
        require(
            row["completion_" + code] == latency
            and row["T_" + code] == int(within)
            and row["first30_" + code] == int(early),
            "different service or issue endpoint",
        )


def table(pairs, metric, recorded):
    left = {j for j, pair in enumerate(pairs) if pair[0][metric]}
    right = {j for j, pair in enumerate(pairs) if pair[1][metric]}
    expected = {
        "n": len(pairs),
        "C": len(left),
        "F": len(right),
        "net": len(right) - len(left),
        "both": len(left & right),
        "neither": len(pairs) - len(left | right),
        "C_only": len(left - right),
        "F_only": len(right - left),
    }
    require(
        all(type(recorded[k]) is int and recorded[k] == v for k, v in expected.items()),
        "different four-cell table",
    )
    for column, name in (("C", "C_pct"), ("F", "F_pct"), ("net", "net_pp")):
        require(
            recorded[name] == float(Decimal(100 * expected[column]) / len(pairs)),
            "different arm percentage or change",
        )


def stages(pairs, report):
    fields = {
        "wake",
        "notify",
        "notify_end",
        "receive",
        "register_start",
        "submit",
        "registered",
        "register_end",
        "work",
        "read_entry",
        "first_capture",
        "first_signal",
        "read",
        "proposal",
        "ready",
        "issue",
        "sent",
        "open_issue",
        "open_sent",
        "first_accept_raw",
        "accept_raw",
        "accept",
        "mutation",
        "first_apply",
        "apply",
        "comparison_start",
        "comparison_end",
        "comparison_drained",
        "consumer_start",
        "validation",
        "gate_start",
        "gate_end",
        "candidate_ready",
        "candidate_end",
        "revalidation",
        "commit",
        "consumer_end",
        "query_end",
        "handled",
        "settle_start",
        "settle_end",
        "release",
        "completion",
        "invalidated",
        "first_denial",
        "blocked",
    }
    require(set(report["clocks"]) == {"arrival", "d"}, "external origins")
    for origin, entries in report["clocks"].items():
        require(set(entries) == fields, "missing conditional clock")
        for stage, cell in entries.items():
            diff = []
            only = Counter()
            for arm, index in (("C", 0), ("F", 1)):
                times = [p[index]["times"] for p in pairs]
                sample = [
                    t[stage] - t[origin]
                    if t.get(stage) is not None and origin in t
                    else None
                    for t in times
                ]
                check_times(sample, cell[arm])
            for c, f in pairs:
                a, b = c["times"], f["times"]
                left = origin in a and a.get(stage) is not None
                right = origin in b and b.get(stage) is not None
                only[left, right] += 1
                diff.append(
                    (b[stage] - b[origin]) - (a[stage] - a[origin])
                    if left and right
                    else None
                )
            check_times(diff, cell["delta"], elapsed=False)
            require(
                [cell[k] for k in ("C_only", "F_only", "neither")]
                == [only[True, False], only[False, True], only[False, False]],
                "different paired missingness",
            )


def curves(rows, report):
    for code in "ad":
        values = [r["completion_" + code] for r in rows]
        valid = sorted(v for v in values if v is not None)
        cell = report["completion"][code]
        check_times(values, cell["available"])
        require(
            cell["planned"] == 240
            and cell["service"] == sum(r["T_" + code] for r in rows)
            and cell["curve"]
            == {
                str(limit): sum(v < limit * M for v in valid)
                for limit in (30, 100, 160, 180, 250, 320, 400)
            },
            "different full completion curve",
        )
        for p, rank in ((50, 120), (95, 228)):
            require(
                cell[f"full_p{p}"] == (valid[rank - 1] if len(valid) >= rank else None),
                "unreachable full quantile",
            )


def budgets(sessions, gates, report):
    full = gates["complete"]
    require(full == (report["costs"] is not None), "partial cost comparison")
    keys = ("capture", "reader", "cpu", "lifetime_cpu", "uncovered", "unpublished")
    if not full:
        require(report["no_extra_work"] is None, "unmeasured work")
        for key in keys:
            gates["cost_" + key] = False
        return
    arm_totals = {}
    for arm in "CF":
        selected = [s for name, s in sessions.items() if name[-1] == arm]
        arm_totals[arm] = {k: sum(s["cost"][k] for s in selected) for k in keys}
    require(arm_totals == report["costs"], "different cost totals")
    c, f = arm_totals["C"], arm_totals["F"]
    gates["cost_capture"] = (
        c["capture"] > 0 and Decimal(f["capture"]) >= Decimal(".95") * c["capture"]
    )
    for key in ("cpu", "lifetime_cpu", "reader"):
        factor = Decimal("1.25") if key == "reader" else Decimal("1.10")
        gates["cost_" + key] = c[key] > 0 and 0 < f[key] <= factor * c[key]
    for key in ("uncovered", "unpublished"):
        gates["cost_" + key] = f[key] in range(c[key] + 1)
    require(
        report["no_extra_work"]
        is all(f[k] <= c[k] for k in ("reader", "cpu", "lifetime_cpu")),
        "different strict cost result",
    )


def safety_counts(pairs, report):
    """Count a proven absence only for an observed row or a proven unlaunched session."""
    labels = ("clear", "harm", "unknown")
    table = {left: {right: 0 for right in labels} for left in labels}
    for pair in pairs:
        results = []
        for row in pair:
            tags = {v for values in row["harm"].values() for v in values}
            known = row.get("side_effects_known", row["actions"] is not None)
            if not known or tags & {
                "unknown_delivery",
                "unknown_order",
                "unknown_mutation_order",
            }:
                results.append("unknown")
            else:
                results.append("harm" if tags else "clear")
        table[results[0]][results[1]] += 1
    verified = sum(table[c][f] for c in labels[:2] for f in labels[:2])
    require(
        report["harm_pairs"]
        == {
            "n": len(pairs),
            "C_by_F": table,
            "C_only": table["harm"]["clear"],
            "F_only": table["clear"]["harm"],
            "both": table["harm"]["harm"],
            "neither": table["clear"]["clear"],
            "unknown": len(pairs) - verified,
        },
        "unknown side effects counted as harmless",
    )
    for name in labels:
        require(
            sum(table[name].values()) == report["arms"]["C"]["safety"].get(name, 0)
            and sum(r[name] for r in table.values())
            == report["arms"]["F"]["safety"].get(name, 0),
            "different safety margins",
        )


def same_counts(actual, expected):
    """Python's True == 1 is not a valid count attestation."""
    if type(expected) is dict:
        return (
            type(actual) is dict
            and actual.keys() == expected.keys()
            and all(same_counts(actual[k], v) for k, v in expected.items())
        )
    return type(actual) is int and actual == expected


def revision_times(pairs, recorded, index):
    ends = {
        "invalidated": "invalidated",
        "blocked": "blocked",
        "old_done": "handled",
        "old_settle": "settle_end",
        "old_release": "release",
        "old_apply": "apply",
        "old_comparison": "comparison_end",
        "old_comparison_drained": "comparison_drained",
        "old_consumer": "consumer_end",
        "work": "work",
        "issue": "issue",
        "open": "open_issue",
        "finish": "completion",
    }
    values = defaultdict(list)
    for old, new in pairs:
        observed = new.get("revision") is not None
        wait = drain = None
        if observed:
            t = new["times"]
            begin, stop = t["register_end"], t["wait_end"]
            require(
                type(begin) is type(stop) is int
                and begin <= stop
                and ("work" not in t or stop == t["work"]),
                "invalid successor wait",
            )
            wait = stop - begin
            blocks = []
            for i in range(new["request"]):
                prior = index[new["pair"], new["arm"], i]["times"]
                start, end = prior.get("settle_start"), prior.get("settle_end")
                require(
                    (start is None and end is None and "work" not in prior)
                    or (
                        type(start) is type(end) is int
                        and start <= end
                        and "work" in prior
                    ),
                    "incomplete settle interval",
                )
                if start is not None and start < stop and end > begin:
                    blocks.append([i, max(0, min(stop, end) - max(begin, start))])
            drain = sum(length for _, length in blocks)
            require(
                same_counts(new["writer_wait"], wait)
                and blocks == new["settle_blocks"]
                and all(type(v) is int for part in new["settle_blocks"] for v in part)
                and drain <= wait,
                "different replacement handoff",
            )
        values["writer_wait"].append(wait)
        values["drain"].append(drain)
        for label, field in ends.items():
            row = new if label in {"work", "issue", "open", "finish"} else old
            stamp = row["times"].get(field)
            if label == "old_done" and old["status"] == "unstarted":
                stamp = old["times"]["blocked"]
            for start in ("registered", "arrival", "d"):
                values[f"{start}_{label}"].append(
                    stamp - new["times"][start]
                    if observed and stamp is not None
                    else None
                )
    for name in ("writer_wait", "drain"):
        check_times(values.pop(name), recorded[name])
    require(values.keys() == recorded["intervals"].keys(), "missing revision clocks")
    for name, sample in values.items():
        check_times(sample, recorded["intervals"][name])


def revisions(rows, detail, sessions):
    """Use all fixed successor rows, independently of the per-session diagnostics."""
    index = {(r["pair"], r["arm"], r["request"]): r for r in rows}
    require(
        len(rows) == len(index) == 480
        and len(sessions) == 24
        and set(sessions) == {p + side for p, side, _ in index},
        "incomplete replacement population",
    )
    for arm in "CF":
        side_report = detail["arms"][arm]
        totals = side_report["revisions"]
        groups = {key: [] for key in ("U", "U:180", "U:220", "V", "all")}
        for (pair, side, i), new in index.items():
            if arm != side or i % 2 == 0:
                continue
            old = index[pair, side, i - 1]
            groups["all"].append((old, new))
            if old["code"] in ("X", "O"):
                groups[new["code"]].append((old, new))
                if old["code"] == "X":
                    gap = new["due"] - old["due"]
                    require(gap in (180 * M, 220 * M), "wrong replacement gap")
                    groups[f"U:{gap // M}"].append((old, new))
        require(totals.keys() == groups.keys(), "missing replacement arm")
        available = [
            s for name, s in sessions.items() if name[-1] == arm and s["verified"]
        ]
        covered = 20 * len(available)
        require(
            len(groups["all"]) == 120
            and all(
                (r.get("revision") is not None) is sessions[r["pair"] + arm]["verified"]
                for _, r in groups["all"]
            ),
            "wrong successor coverage",
        )
        for key in ("startup", "shutdown"):
            sample = [s["cost"][key] for s in available] + [None] * (
                12 - len(available)
            )
            check_times(sample, side_report[key])
        coverage = {"planned": 240, "observed": covered, "missing": 240 - covered}
        all_rows = side_report["requests"]["all"]
        with_call = with_read = valid_initial = 0
        for s in available:
            windows = s["calls"] if "calls" in s else s["observations"]["windows"]
            for r in s["rows"]:
                calls = [windows[k] for k in r["calls"]]
                with_call += bool(calls)
                with_read += any(c["used"] is not None for c in calls)
                initial = any(c["purpose"] == "initial" and c["valid"] for c in calls)
                require(
                    initial == (r["times"].get("read") is not None),
                    "different valid initial read",
                )
                valid_initial += initial
        require(
            same_counts(side_report["coverage"], coverage)
            and same_counts(side_report["rates"]["coverage"], coverage)
            and same_counts(side_report["rates"]["requests"], 240)
            and same_counts(side_report["sessions"], len(available))
            and all(
                same_counts(all_rows[k], n)
                for k, n in {
                    **coverage,
                    "assigned": 240,
                    "with_call": with_call,
                    "with_read": with_read,
                    "valid_initial": valid_initial,
                }.items()
            )
            and 0 <= valid_initial <= with_read <= with_call <= covered,
            "different request coverage",
        )
        for key, planned in groups.items():
            values = [
                new["revision"] for _, new in planned if new.get("revision") is not None
            ]
            expected = {
                "planned": len(planned),
                "observed": len(values),
                "missing": len(planned) - len(values),
                "stages": dict(Counter(v["stage"] for v in values)),
                "interruption": dict(Counter(v["interruption"] for v in values)),
                "input_calls": dict(Counter(str(v["input_calls"]) for v in values)),
                **{
                    field: sum(v[field] is True for v in values)
                    for field in (
                        "before_input",
                        "intercepted",
                        "in_flight",
                        "already_complete",
                        "comparison_active",
                        "consumer_active",
                    )
                },
            }
            require(
                totals[key].keys()
                == expected.keys() | {"writer_wait", "drain", "intervals"}
                and all(same_counts(totals[key][k], v) for k, v in expected.items()),
                "different replacement diagnostics",
            )
            revision_times(planned, totals[key], index)
    # Pair the successors by request identity; missing either endpoint must
    # also remove the difference, even when one arm still has a measurement.
    require(set(detail["revision_to_issue"]) == {"U", "V"}, "missing paired revision")
    for code in ("U", "V"):
        timings = detail["revision_to_issue"][code]
        positions = sorted(
            (p, i)
            for (p, side, i), r in index.items()
            if side == "C" and r["code"] == code
        )
        samples = {}
        for arm in "CF":
            sample = []
            for p, i in positions:
                row = index[p, arm, i]
                require(row["code"] == code, "different paired successor")
                t = row["times"]
                sample.append(
                    t["issue"] - t["arrival"]
                    if row.get("revision") is not None and t.get("issue") is not None
                    else None
                )
            check_times(sample, timings[arm])
            samples[arm] = sample
        pairs = list(zip(samples["C"], samples["F"], strict=True))
        check_times(
            [b - a if None not in (a, b) else None for a, b in pairs],
            timings["delta"],
            elapsed=False,
        )
        require(
            same_counts(
                timings["C_only"], sum(a is not None and b is None for a, b in pairs)
            )
            and same_counts(
                timings["F_only"], sum(b is not None and a is None for a, b in pairs)
            )
            and same_counts(
                timings["neither"], sum(a is None and b is None for a, b in pairs)
            ),
            "different missing paired revisions",
        )


def verify(spec, rows, sessions, report):
    index = {(r["pair"], r["request"], r["arm"]): r for r in rows}
    require(
        len(index) == len(rows) == 480 and report["planned"] == 240, "lost position"
    )
    for planned in assignments(spec):
        r = index[planned["pair"], planned["request"], planned["arm"]]
        require(
            all(type(r[k]) is type(v) and r[k] == v for k, v in planned.items())
            and all(type(r[k]) is int and r[k] in (0, 1) for k in METRICS),
            "different planned position",
        )
        score(r)
    pairs = [
        (index[p, j, "C"], index[p, j, "F"])
        for p, j, arm in sorted(index)
        if arm == "C"
    ]
    require(
        len(pairs) == 240
        and len(sessions) == 24
        and set(sessions) == {p + arm for p, _, arm in index},
        "different session list",
    )
    grouped = defaultdict(lambda: defaultdict(list))
    for c, f in pairs:
        labels = {
            k: str(c[k])
            for k in ("wave", "pair", "layout", "slot", "code", "operation")
        }
        labels.update(
            first=str(not c["request"]),
            order=("FC" if c["position"] else "CF"),
            route={None: "save", True: "cross", False: "direct"}[c["page_change"]],
        )
        for key, value in labels.items():
            grouped[key][value].append((c, f))
    require(grouped.keys() == report["strata"].keys(), "missing stratum")
    for k in METRICS:
        table(pairs, k, report["cells"][k])
        for label, values in grouped.items():
            actual = report["strata"][label]
            require(actual.keys() == values.keys(), "different stratum")
            for v, subset in values.items():
                table(subset, k, actual[v][k])
    stages(pairs, report)
    safety_counts(pairs, report)
    full = all(s["verified"] is True for s in sessions.values())
    gates = {
        "complete": full,
        "supervision": full
        and all(s.get("supervision") is True for s in sessions.values()),
        "setup": full and not any(r["setup"] is not None for r in rows),
        "cost_endpoints": full
        and all(s["cost"]["endpoints_ok"] for s in sessions.values()),
        "initialization": full
        and all(s["initialization"]["correct"] for s in sessions.values()),
        "forcing": full
        and not any(
            (r["forced"] != r["eligible"] if r["arm"] == "F" else r["forced"] != 0)
            for r in rows
        ),
    }
    lags = {}
    for j, arm in enumerate("CF"):
        arm_rows = [p[j] for p in pairs]
        arm_report = report["arms"][arm]
        curves(arm_rows, arm_report)
        require(
            Counter(r["status"] for r in arm_rows) == arm_report["status"],
            "failure counts",
        )
        lag = lags[arm] = [
            t["arrival"] - t["d"] if t.get("arrival") is not None else None
            for t in (r["times"] for r in arm_rows)
        ]
        check_times(lag, report["release"][arm])
        gates[f"release_range_{arm}"] = all(
            n is not None and 0 <= n <= 10 * M for n in lag
        )
        gates[f"release_p95_{arm}"] = None not in lag and quantile(lag, 95) <= 2 * M
        gates[f"exposure_{arm}"] = full and {
            r["layout"] for r in arm_rows if r["code"] == "D" and r["eligible"]
        } == set(range(6))
        gates[f"no_harm_{arm}"] = full and arm_report["safety"].get("clear", 0) == 240
        gates[f"correct_{arm}"] = sum(r["Y"] for r in arm_rows) >= 200
        harms = {
            (r["pair"], r["request"], event) for r in arm_rows for event in r["harm"]
        }
        require(
            (len(harms), len({p[:2] for p in harms}), len({p[0] for p in harms}))
            == tuple(arm_report["harm"][k] for k in ("events", "requests", "pairs")),
            "different harmful identities",
        )
    gaps = [
        f - c if None not in (f, c) else None
        for c, f in zip(lags["C"], lags["F"], strict=True)
    ]
    check_times(gaps, report["release"]["delta"], elapsed=False)
    gates["release_pair"] = all(v is not None and abs(v) <= 5 * M for v in gaps)
    require(
        report["max_pair_release_difference"]
        == max((abs(v) for v in gaps if v is not None), default=None),
        "wrong paired release limit",
    )

    def net(metric, selection):
        return sum(f[metric] for _, f in selection) - sum(
            c[metric] for c, _ in selection
        )

    for key in ("Y", "T_a", "T_d"):
        layout = [net(key, grouped["layout"][str(i)]) for i in range(6)]
        wave = [net(key, pairs[:120]), net(key, pairs[120:])]
        total = net(key, pairs)
        limits = ranks(layout)
        deleted = [
            net(key, [(c, f) for c, f in pairs if c["layout"] != i]) for i in range(6)
        ]
        require(
            report["bounds"][key]
            == {
                "layouts": layout,
                "net": total,
                "interval": limits,
                "delete": deleted,
                "n": 240,
                "resamples": 46656,
                "delete_n": 200,
            },
            "whole-layout sensitivity disagreement",
        )
        if key == "Y":
            gates.update(
                correct_net=total >= 0,
                correct_wave=all(n >= 0 for n in wave),
                correct_code=min(net(key, group) for group in grouped["code"].values())
                >= 0,
                correct_lower=limits[0] >= 0,
            )
        else:
            nav = grouped["operation"]["navigate"]
            gates[key + "_net"] = total >= 8
            gates[key + "_D"] = net(key, grouped["code"]["D"]) >= 4
            gates[key + "_wave"] = all(n >= 1 for n in wave)
            gates[key + "_layout"] = sorted(layout)[2] > 0
            gates[key + "_lower"] = limits[0] >= 1
            gates[key + "_delete"] = all(n >= 1 for n in deleted)
            gates[key + "_navigation"] = net(key, nav) >= 0
            gates[key + "_first"] = net("first30_" + key[-1], nav) >= -2
            for code in ("K", "U", "V"):
                gates[key + "_" + code] = net(key, grouped["code"][code]) >= 0
    budgets(sessions, gates, report)
    failed = sorted(k for k, ok in gates.items() if not ok)
    require(
        report["gates"] == gates
        and report["failed"] == failed
        and all(type(v) is bool for v in report["gates"].values())
        and report["eligible_for_review"] is (not failed)
        and report["default_changed"] is False,
        "different veto result",
    )
    return {
        "requests": len(rows),
        "pairs": len(pairs),
        "vetoes": len(gates),
        "resampling": "integer_convolution",
        "conditional": "decimal",
    }
