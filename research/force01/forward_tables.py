"""Bilingual Markdown tables from a checked projection and its descriptive results.

All strings returned in memory. This module has no archive, model, or browser access.
"""

from collections import Counter
from decimal import Decimal
from itertools import pairwise

EMPTY = "—"
METRICS = ("Y", "T_a", "T_d", "first30_a", "first30_d")
SAVE_GROUPS = ("save", "D", "K", "X")
PAGES = {
    "TABLES": "全量结果 / Outcomes",
    "TIMES": "时间与改令 / Timing and revisions",
    "CASES": "逐项对照 / Paired requests",
    "FORWARDS": "额外前向 / Forced forwards",
    "WORK": "负载与复核 / Work and verification",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cell(v):
    if v is None:
        return EMPTY
    if type(v) is bool:
        return "1" if v else "0"
    require(type(v) in (str, int), "unsafe report cell type")
    text = str(v)
    require(text and not any(c in text for c in "|\r\n`<>[]\\"), "unsafe report cell")
    return text


def table(header, rows):
    cols = header.split("|")
    content = ["|" + header + "|", "|" + "---|" * len(cols)]
    for row in rows:
        values = [cell(v) for v in row]
        require(len(values) == len(cols), "different number of columns in " + header)
        content.append("|" + "|".join(values) + "|")
    return (
        "\n".join(content) if len(content) > 2 else "无可列事件。 / No events to list."
    )


def ms(ns):
    if ns is None:
        return EMPTY
    x = Decimal(str(ns)) / 1_000_000
    require(x.is_finite(), "invalid duration")
    return "0" if not x else format(x.normalize(), "f")


def joined(seq):
    return " / ".join(cell(x) for x in seq)


def counts(mapping):
    return (
        "; ".join(f"{cell(k)}: {cell(v)}" for k, v in sorted(mapping.items())) or EMPTY
    )


def quantiles(record):
    return joined((record["observed"], ms(record["p50"]), ms(record["p95"])))


def scales(rows):
    return table(
        "组 / Group|指标 / Measure|C n / P50 / P95|F n / P50 / P95|F−C n / P50 / P95|C only / F only / ∅",
        (
            (
                group,
                metric,
                quantiles(r["C"]),
                quantiles(r["F"]),
                quantiles(r["delta"]),
                joined((r["C_only"], r["F_only"], r["neither"])),
            )
            for group, metric, r in rows
        ),
    )


def deadline_counts(groups):
    for label in (
        "all",
        "navigate",
        "save",
        "D",
        "K",
        "X",
        "R",
        "U",
        "A",
        "B",
        "O",
        "V",
    ):
        group = groups[label]
        n = group["positions"]
        for stage in group["timings"]["a"]:
            if label not in SAVE_GROUPS and stage not in (
                "work",
                "issue",
                "sent",
                "open_issue",
                "open_sent",
                "accept_raw",
                "accept",
                "completion",
            ):
                continue
            counts_by_arm = []
            for arm in "CF":
                a, d = (group["timings"][clock][stage][arm] for clock in ("a", "d"))
                require(
                    all(
                        0 <= v["authorized_under30"] <= v["in_budget"] <= v["observed"]
                        and v["observed"] + v["missing"] == n
                        for v in (a, d)
                    ),
                    "invalid stage count",
                )
                counts_by_arm.extend(
                    joined(
                        (
                            v["observed"],
                            v["missing"],
                            v["in_budget"],
                            v["authorized_under30"],
                        )
                    )
                    for v in (a, d)
                )
            yield label, n, stage, *counts_by_arm


def status(row):
    return joined(row[k] for k in METRICS[:3])


def page(section, *parts):
    links = " · ".join(
        f"[{caption}](CHECK_FORWARD_{name}.md)"
        for name, caption in PAGES.items()
        if name != section
    )
    return (
        "\n\n".join(
            (
                "# Relay · `force01` · " + PAGES[section],
                links,
                (
                    "C 沿用缓存决定，F 在核验仍有权限且同帧本会复用过旧来源时多算一次 Reader。"
                    "各臂分母固定 240。Δ 为 F 减 C。— 表示缺测或不适用。时间单位 ms。\n\n"
                    "C keeps the cache decision. F runs Reader on the same frame when a still-authorized check would reuse an old source. "
                    "Each arm retains 240 positions. Δ is F minus C. A dash denotes missing or inapplicable data. Times are in ms."
                ),
                *parts,
            )
        )
        + "\n"
    )


def paired_cells(by):
    rows = []
    for group, values in by:
        for metric in METRICS:
            item = values[metric]
            yes, c, f, no = (item[k] for k in ("both", "C_only", "F_only", "neither"))
            n = item["n"]
            require(
                n == yes + c + f + no
                and yes + c == item["C"]
                and yes + f == item["F"]
                and f - c == item["net"],
                "unbalanced cells",
            )
            rows.append(
                (
                    group,
                    metric,
                    n,
                    item["C"],
                    item["F"],
                    yes,
                    c,
                    f,
                    no,
                    item["net"],
                    f"{item['net_pp']:.3f}" if n else None,
                )
            )
    return table(
        "组 / Group|指标 / Score|n|C|F|Both|C only|F only|Neither|Δ|Δ pp", rows
    )


def main_tables(bundle):
    report = bundle["report"]
    expected = report["failed"]
    require(
        sorted(k for k, v in report["gates"].items() if not v) == expected
        and report["eligible_for_review"] is (not expected)
        and report["default_changed"] is False,
        "review flags",
    )
    matrix = report["harm_pairs"]["C_by_F"]
    require(
        sum(sum(r.values()) for r in matrix.values()) == 240, "incomplete safety matrix"
    )
    breakdown = report["strata"]
    keys = (
        "pair",
        "layout",
        "wave",
        "order",
        "operation",
        "route",
        "code",
        "slot",
        "first",
    )
    require(set(keys) == set(breakdown), "unlisted frozen stratum")
    bounds = report["bounds"]
    limits = (30, 100, 160, 180, 250, 320, 400)
    curves = []
    for arm in "CF":
        for clock in ("a", "d"):
            result = report["arms"][arm]["completion"][clock]
            curves.append(
                (
                    arm,
                    clock,
                    result["planned"],
                    *(result["curve"][str(k)] for k in limits),
                    result["service"],
                    ms(result["full_p50"]),
                    ms(result["full_p95"]),
                    quantiles(result["available"]),
                )
            )
    resources = []
    for key in ("capture", "reader", "cpu", "lifetime_cpu", "uncovered", "unpublished"):
        costs = report["costs"]
        c, f = (costs[arm][key] if costs else None for arm in "CF")
        fmt = ms if "cpu" in key else cell
        resources.append(
            (
                key,
                fmt(c),
                fmt(f),
                fmt(f - c if c is not None and f is not None else None),
                f"{100 * f / c:.3f}%" if c else None,
                report["gates"]["cost_" + key],
            )
        )
    arms = report["arms"]
    verified = report["detail"]["arms"]
    return page(
        "TABLES",
        "## 1 · 原判分 / Original scoring",
        "`Y` 是完整正确完成。`T_a`、`T_d` 另要求从实际入队或计划时刻起满足各自时限和权限。"
        "`first30` 要求最终正确且首派发严格低于 30 ms，首派发可为翻页。取消不给完成分。\n\n"
        "`Y` requires correct completion. `T_a` and `T_d` also require service and authority deadlines from actual enqueue and scheduled release. "
        "`first30` requires eventual correctness and first dispatch strictly under 30 ms, possibly a page flip. Withdrawals earn no completion.",
        paired_cells([("all", report["cells"])]),
        "曲线各列为严格小于列头时长的正确完成数。全量 P50 / P95 分别需要第 120 / 228 项。最后一列仅含可测完成。\n\n"
        "Each curve counts correct completions strictly below its column threshold. Population P50 and P95 require ranks 120 and 228. "
        "The last column is conditional on an observable completion.",
        table(
            "Arm|Clock|n|30|100|160|180|250|320|400|Service|Full P50|Full P95|Measured n / P50 / P95",
            curves,
        ),
        "## 2 · 证据与伤害 / Coverage and harm",
        table(
            "Arm|Verified sessions|Verified rows|Missing rows|Wrong proposals|Harm events|Affected rows|Affected pairs|Unknown safety",
            (
                (
                    a,
                    verified[a]["sessions"],
                    verified[a]["coverage"]["observed"],
                    verified[a]["coverage"]["missing"],
                    arms[a]["wrong_proposals"],
                    arms[a]["harm"]["events"],
                    arms[a]["harm"]["requests"],
                    arms[a]["harm"]["pairs"],
                    arms[a]["safety"].get("unknown", 0),
                )
                for a in "CF"
            ),
        ),
        table(
            "C by F|F clear|F harm|F unknown",
            (
                (c, *(matrix[c][f] for f in ("clear", "harm", "unknown")))
                for c in ("clear", "harm", "unknown")
            ),
        ),
        table(
            "Arm|Status|n",
            ((a, k, v) for a in "CF" for k, v in sorted(arms[a]["status"].items())),
        ),
        "同一事件的多个标签只计一次。没有证据支持的安全状态单列为 unknown。\n\n"
        "Multiple findings on one event count once. Unresolved safety remains unknown.",
        table(
            "Arm|Pair|Request|Event|Findings",
            (
                (a, p, i, e, ", ".join(labels))
                for a in "CF"
                for p, i, e, labels in arms[a]["harm"]["identities"]
            ),
        ),
        "## 3 · 成本与否决 / Costs and vetoes",
        "CPU 列按整棵会话进程树计。`uncovered` 是无完整截图覆盖的变化区间，`unpublished` 是有变图但无有效变图发布的核验。"
        "没有完整审核时总成本留空。1 表示通过，0 表示未通过。即使通过，也仅进入进一步评审。\n\n"
        "CPU covers the session process tree. `uncovered` counts changed draw intervals with no full capture. "
        "`unpublished` counts checks with changed captures and no eligible publication of such a change. "
        "Total costs require a complete audit. 1 means pass, 0 means fail. Passing qualifies the arm for further review only.",
        table("Measure|C|F|Δ|F/C|Pass", resources),
        table(
            "Gate|Pass",
            [
                *sorted(report["gates"].items()),
                ("no_extra_work (separate)", report["no_extra_work"]),
                ("eligible_for_review", report["eligible_for_review"]),
            ],
        ),
        "## 4 · 布局敏感性 / Layout sensitivity",
        "按布局 0–5 合并两轮。区间列以 240 为分母，取 46,656 次有序重采样的第 1,167 和 45,490 项。"
        "逐个删除布局时分母为 200。表内都是请求个数。\n\n"
        "Combine both waves for each layout 0–5. Interval endpoints use ranks 1,167 and 45,490 out of 46,656 ordered resamples "
        "with denominator 240. Leave-one-layout-out counts have denominator 200. All entries are requests.",
        table(
            "Score|Δ 0–5|Total Δ|Low / high|Δ excluding 0–5",
            (
                (
                    k,
                    joined(bounds[k]["layouts"]),
                    bounds[k]["net"],
                    joined(bounds[k]["interval"]),
                    joined(bounds[k]["delete"]),
                )
                for k in METRICS[:3]
            ),
        ),
        "## 5 · 所有预排分组 / All planned strata",
        "各类分组可以重叠。`first` 指会话第一个请求，`order` 是两臂执行顺序，`route` 取预定页码。\n\n"
        "Strata overlap. `first` identifies the session's first request, `order` the arm sequence, and `route` the planned page relation.",
        paired_cells(
            (key + ":" + name, values)
            for key in keys
            for name, values in sorted(breakdown[key].items())
        ),
    )


def clocks(report, groups):
    arms = report["detail"]["arms"]

    def successive():
        for group in ("all", "U", "U:180", "U:220", "V"):
            for arm in "CF":
                r = arms[arm]["revisions"][group]
                require(len(r["intervals"]) == 39, "missing revision interval")
                for k, v in sorted(
                    {
                        **r["intervals"],
                        "writer_wait": r["writer_wait"],
                        "drain": r["drain"],
                    }.items()
                ):
                    yield (
                        group,
                        arm,
                        k,
                        v["observed"],
                        v["missing"],
                        ms(v["p50"]),
                        ms(v["p95"]),
                    )

    return page(
        "TIMES",
        "## 1 · 全量位置的可测时钟 / Observed clocks on all positions",
        "每组从原始纳秒逐项相减，再对可测值线性插值。`n / P50 / P95` 中 n 为可测数。右列按仅 C、仅 F、双缺列出。"
        "负值保留。`issue` 是派发开始，`sent` 是返回，`open_issue` 专指打开。`accept_raw` 为末动作记载的接受，`accept` 还要求当时有效。\n\n"
        "Subtract original nanosecond stamps per position before linearly interpolating the observed values. "
        "In `n / P50 / P95`, n counts observed values. The last column gives C only, F only and both missing. Keep negative values. "
        "`issue` is dispatch entry, `sent` its return and `open_issue` the opening action. `accept_raw` is a recorded final acceptance; `accept` also requires authority.",
        scales([("release", "enqueue_lag", report["release"])]),
        table(
            "Release|C max|F max|Max absolute difference",
            [
                (
                    "enqueue_lag",
                    ms(report["release"]["C"]["max"]),
                    ms(report["release"]["F"]["max"]),
                    ms(report["max_pair_release_difference"]),
                )
            ],
        ),
        scales(
            (clock, name, data)
            for clock in ("arrival", "d")
            for name, data in sorted(report["clocks"][clock].items())
        ),
        "## 2 · 保存、比较与提交 / Save, comparison and commit",
        "只计通过会话审核的端点。a / d 分别起于实际入队和计划时刻。交付区间两端是主机调用边界。"
        "各列可重叠，不能相加得到总耗时。\n\n"
        "Use endpoints from verified sessions. a / d start at actual enqueue and scheduled release. "
        "Delivery bounds come from host calls. Overlapping intervals cannot be added to recover total latency.",
        scales(
            (name + ":" + clock, stage, data)
            for name in SAVE_GROUPS
            for clock in ("a", "d")
            for stage, data in groups[name]["timings"][clock].items()
        ),
        scales(
            (name, stage, data)
            for name in SAVE_GROUPS
            for stage, data in groups[name]["save_intervals"].items()
        ),
        "## 3 · 改令 / Revisions",
        "U 和 V 指接替旧命令的请求。U:180 / U:220 按预排间隔细分。`all` 包含每槽第二条指令。"
        "失效、停止、排空和替换动作分列；旧事件可能早于新请求。\n\n"
        "U and V are replacement requests. U:180 and U:220 use the scheduled gap. `all` covers every second request in a slot. "
        "Invalidation, stopping, draining and the replacement action are separate. An old event can precede the new request.",
        table(
            "Group|Arm|Planned|Observed|Missing|In flight|Intercepted X/O|Interruption",
            (
                (
                    k,
                    a,
                    r["planned"],
                    r["observed"],
                    r["missing"],
                    r["in_flight"],
                    r["intercepted"],
                    counts(r["interruption"]),
                )
                for k in ("all", "U", "U:180", "U:220", "V")
                for a in "CF"
                for r in [arms[a]["revisions"][k]]
            ),
        ),
        scales(
            (k, "arrival_issue", v)
            for k, v in sorted(report["detail"]["revision_to_issue"].items())
        ),
        table("Group|Arm|Interval|n|Missing|P50|P95", successive()),
        "## 4 · 等待、拒读与单次动作 / Waits, rejections and individual actions",
        "下表单位是事件，动作 P50 / P95 两臂独立统计。`raw_read` 可包括在途清理，`observe` 要求有效读取。\n\n"
        "Units below are events. Action quantiles are computed separately for each arm. `raw_read` can include cleanup. `observe` requires a valid read.",
        table(
            "Arm|Group|Interval|n|Missing|P50|P95",
            (
                (a, label, k, r["observed"], r["missing"], ms(r["p50"]), ms(r["p95"]))
                for a in "CF"
                for label, items in [
                    ("waits", arms[a]["waits"]),
                    ("rejections", arms[a]["rejections"]),
                    *sorted(arms[a]["actions"].items()),
                ]
                for k, r in sorted(items.items())
            ),
        ),
        "## 5 · 截止前出现的阶段 / Stages reached before deadlines",
        "各格依次是可测、缺测、在权限与服务时限内、且严格低于 30 ms 的数量。a 为实际入队，d 为计划发令。"
        "本节记录阶段本身。即使 `issue` 很早，任务仍可能失败。只有 `completion` 要求正确完成。"
        "全量结果页的 `first30` 还要求最终正确，分开判定。\n\n"
        "Cells list observed, missing, within the authority and service deadlines, and the subset strictly under 30 ms. "
        "a starts at actual enqueue and d at scheduled release. Each row measures its own stage. "
        "An early `issue` can precede failure. Only `completion` requires correct completion here. "
        "The main `first30` score additionally requires eventual correctness.",
        table("Group|Planned|Stage|C a|C d|F a|F d", deadline_counts(groups)),
    )


def stage_ms(arm, name):
    value = arm["stages"]["a"].get(name)
    return ms(value[0]) if value is not None else EMPTY


def outcomes(rows):
    result = []
    for p in rows:
        for a in "CF":
            r = p[a]
            action = " → ".join(r["route"]) or "∅" if r["verified"] else EMPTY
            metric = r["save"]
            terminal = metric.get("accepted_from") if metric else None
            result.append(
                (
                    p["request"],
                    p["slot"],
                    p["code"],
                    p["target"],
                    a,
                    r["status"],
                    status(r),
                    action,
                    r["eligible"],
                    len(r["forced"]) if r["verified"] else None,
                    r["rejected"],
                    stage_ms(r, "issue"),
                    stage_ms(r, "open_issue"),
                    stage_ms(r, "accept_raw"),
                    terminal,
                    stage_ms(r, "commit"),
                    stage_ms(r, "completion"),
                    counts({k: ",".join(v) for k, v in r["harm"].items()}),
                )
            )
    return table(
        "ID|Slot|Code|Target|Arm|Status|Y / T_a / T_d|Actions|Eligible|Forced|Reject|Issue|Open|Accept raw|Save source|Commit|Completion|Harm",
        result,
    )


def cases(result):
    pairs = result["pairs"]
    sessions = result["session_pairs"]
    blocks = []
    for i in range(1, 13):
        name = f"P{i:02d}"
        s = sessions[name]
        subset = [p for p in pairs if p["pair"] == name]
        require([p["request"] for p in subset] == list(range(20)), "wrong table order")
        order = "CF" if s["C"]["position"] == 0 else "FC"
        blocks.extend(
            [
                f"## {name} · {order} · Layout {s['layout']} · Wave {s['wave']}",
                outcomes(subset),
            ]
        )
    return page(
        "CASES",
        "480 个位置全部保留。时间从实际入队算起。ID 从 0 编号，仅在本会话内有效。`∅` 表示核实无动作。"
        "只有经审核的会话才显示动作、前向和阶段耗时。未核实的会话仍按原表列出状态、已归属的伤害与分数。"
        "没有伤害标签本身不足以确定无害，见全量安全表。\n\n"
        "All 480 positions are retained. Times start at actual enqueue. IDs start at zero and are local to each session. "
        "`∅` indicates a verified absence of actions. Actions, forwards and stage times require verified sessions. "
        "Other sessions retain their original status, attributed findings and scores. An empty findings cell alone cannot establish safety; see the full safety matrix.",
        "同一检查接受时若直接读到它触发的来源，保存来源记为 `same_forced`。`other_forced` 为另一次调用触发的来源，`ordinary` 为普通真实前向。"
        "该列不保证读取时仍有权或记忆已提交。\n\n"
        "The accepted save check can consume a source it forced itself (`same_forced`), one forced by another call (`other_forced`), "
        "or an ordinary forward (`ordinary`). This column alone establishes neither live authority nor commit.",
        *blocks,
    )


def signals(pairs):
    for p in pairs:
        for f in p["F"]["forced"] or ():
            after = f["transition"]
            decision = f["recorded"] or ("drain" if f["effect"] is not None else None)
            yield (
                p["pair"],
                p["request"],
                p["code"],
                joined(f[k] for k in ("action", "check", "call")),
                joined((f["prior"], f["seq"])),
                joined((f["prior_phase"], f["phase"])),
                joined(
                    (f["same_rgb"], f["same_grid"], f["same_scores"], f["same_cells"])
                ),
                ms(f["reader_end"] - f["reader_start"]),
                f["use"],
                joined((f["read"], f["delivered_frame"])),
                joined((f["read_valid"], f["read_strict"])),
                joined(
                    (
                        after["same_input"],
                        after["same_logits"],
                        after["same_probabilities"],
                    )
                )
                if after
                else None,
                joined((f["original"], decision)),
                joined(
                    (
                        f["same_call_live_final"],
                        f["same_call_save_commit"],
                        f["same_call_scored"],
                    )
                ),
            )


def totals_by_pair(sessions, pairs):
    for name, row in sorted(sessions.items()):
        c, f = row["C"], row["F"]
        tasks = [
            f"{p['request']}:{p['code']}×{len(p['F']['forced'])}"
            for p in pairs
            if p["pair"] == name and p["F"]["forced"]
        ]
        yield (
            name,
            row["layout"],
            row["wave"],
            "CF" if c["position"] == 0 else "FC",
            joined((c["verified"], f["verified"])),
            joined((c["eligible"], f["eligible"])),
            joined((f["forced_in_window"], f["forced"])),
            (", ".join(tasks) or "∅") if f["verified"] else None,
            joined((c["reader"], f["reader"], row["net_reader"])),
            joined((c["reader_all"], f["reader_all"], row["net_reader_all"])),
            status(row["net"]),
        )


def save_steps(pairs):
    for p in pairs:
        if p["operation"] != "save":
            continue
        for arm in "CF":
            r = p[arm]
            path = r["save"]
            stage = r["stages"]["a"]
            yield (
                p["pair"],
                p["request"],
                p["code"],
                arm,
                joined(
                    path.get(k, False)
                    for k in ("trusted_delivery", "legal_delivery", "full_write")
                )
                if path
                else None,
                joined(
                    k in stage
                    for k in ("saved_capture", "saved_source_read", "saved_state_read")
                )
                if path
                else None,
                joined(
                    k in stage
                    for k in ("effect_accept", "comparison_end", "receipt_pass")
                )
                if path
                else None,
                joined(k in stage for k in ("accept_raw", "accept")) if path else None,
                joined(bool(path.get(k)) for k in ("gate", "candidate", "committed"))
                if path
                else None,
                joined((r["acceptance"]["a"], r["acceptance"]["d"])),
                status(r),
            )


def phase_rows(groups):
    for label in ("all", *SAVE_GROUPS, "navigate"):
        f = groups[label]["F"]
        phases = f["phases"]
        require(
            phases["all"]["forced"] == f["forced"]
            and phases["all"]["matched_wait"] == f["matched_previous"]
            and phases["all"]["same_input"] == f["matched_equal_input"]
            and phases["all"]["committed"]
            == f["forced_events"]["same_call_save_commit"],
            "inconsistent capture phases",
        )
        if not f["verified"]:
            continue
        for name, row in phases.items():
            delivery = row["delivery"]
            yield (
                label,
                f["verified"],
                name,
                row["forced"],
                joined(delivery[k] for k in ("unpublished", "unread", "later")),
                joined(
                    (delivery["same_valid"], delivery["same_invalid"], row["strict"])
                ),
                joined(row["raw"][k] for k in ("accept", "wait", "retry")),
                joined(
                    row["recorded"][k] for k in ("accept", "wait", "retry", "drain")
                ),
                joined((row["matched_wait"], row["same_input"], row["wait_again"])),
                joined((row["live_final"], row["committed"])),
            )


def attribution(result):
    sessions = result["session_pairs"]
    pairs = result["pairs"]
    groups = result["groups"]
    all_f = groups["all"]["F"]
    links = list(signals(pairs))
    require(
        len(links)
        == all_f["forced"]
        == sum(s["F"]["forced"] or 0 for s in sessions.values()),
        "lost a forced evaluation in the table",
    )
    require(
        len({(p[0], p[4].split(" / ")[-1]) for p in links}) == len(links),
        "repeated force identity",
    )
    names = ("all", "save", "navigate", "D", "K", "X", "R", "U", "A", "B", "O", "V")
    observed = (
        "same_call_accept",
        "same_call_live_final",
        "same_call_save_commit",
        "same_call_scored",
        "same_call_timely_a",
        "same_call_timely_d",
    )
    flags = (
        "Y",
        "T_a",
        "T_d",
        "trusted_delivery",
        "legal_delivery",
        "full_write",
        "saved_state_read",
        "effect_accept",
        "comparison_end",
        "receipt_pass",
        "accept_raw",
        "accept",
        "candidate",
        "committed",
    )
    return page(
        "FORWARDS",
        "## 1 · 归属与净变化 / Attribution and net change",
        "每行是一对会话。任务写为 `请求号:请求码×次数`。∅ 表示经核实未触发。Reader 按模型进入时刻统计，"
        "窗内为固定十秒，全部含初始化和收尾。Δ 为实际计数差，前向归属取标记调用。不能把一次强制解释为一次净增加。\n\n"
        "Each row is a session pair. Tasks use `request ID:code×calls`; ∅ denotes verified zero exposure. "
        "Reader counts use model entry time in the fixed ten seconds and over the full session including initialization and shutdown. "
        "Δ measures the observed difference. Ownership follows the marked call. A forced call need not add one to the net count.",
        table(
            "Pair|Layout|Wave|Order|Checked C / F|Eligible C / F|Forced window / all|F tasks|Window C / F / Δ|Session C / F / Δ|Δ Y / T_a / T_d",
            totals_by_pair(sessions, pairs),
        ),
        "各组分列审核覆盖、触发任务和实际强制。其余列只追踪原调用用到的结果。首列接受包括翻页，最终有效接受排除翻页。"
        "已提交仅指保存。F 有触发的配对可能原本就更难，条件计数不能识别单次强制的因果效应。\n\n"
        "The next table shows coverage, affected requests and forced forwards. Outcome columns follow the marked call only. "
        "Acceptance includes page flips; live final acceptance excludes them. A commit concerns saves only. "
        "Exposed pairs may have been harder to begin with. These conditional counts cannot identify a single intervention's causal effect.",
        table(
            "Group|Planned|Audited F|F tasks|Forced F|Accept|Live final|Commit|Y|T_a|T_d",
            (
                (
                    k,
                    groups[k]["positions"],
                    v["verified"],
                    v["forced_requests"] if v["verified"] else None,
                    v["forced"] if v["verified"] else None,
                    *(
                        v["forced_events"][x] if v["verified"] else None
                        for x in observed
                    ),
                )
                for k in names
                for v in [groups[k]["F"]]
            ),
        ),
        table(
            "Group|Arm|Verified|Eligible|Forced|Rejections|Save reads|Valid|Strict|Effects|Receipt overrides",
            (
                (
                    k,
                    a,
                    v["verified"],
                    *(
                        v[x] if v["verified"] else None
                        for x in (
                            "eligible",
                            "forced",
                            "request_rejections",
                            "save_calls",
                            "valid",
                            "strict",
                            "effects",
                            "receipt_override",
                        )
                    ),
                )
                for k in SAVE_GROUPS
                for a in "CF"
                for v in [groups[k][a]]
            ),
        ),
        "## 2 · 前后两次观察 / Consecutive observations",
        "从入口回看同请求已经发生的接受和提交。相同输入只在上次 `wait` 用了原来源、且这次强制被指定调用用于 Effect 时比较。"
        "数值相同要求 FP32 字节相同。模型输入和原始输出逐项比较，不补造被跳过的计算。\n\n"
        "Look back from entry for prior acceptance and commit on the same request. Compare Effect inputs only when the preceding `wait` used the prior source "
        "and the specified call used the forced result. Numeric equality requires identical FP32 bytes. Compare actual inputs and outputs only.",
        table(
            "Group|Forced|After wait|After any accept|After final accept|After commit|Wait matches|Same input|Also same output|Unpublished",
            (
                (
                    k,
                    v["forced"],
                    v["after_wait"],
                    v["after_any_accept"],
                    v["after_accept"],
                    v["after_commit"],
                    v["matched_previous"],
                    v["matched_equal_input"],
                    v["matched_equal_output_given_equal_input"],
                    v["forced_unpublished"],
                )
                for k in ("all", *SAVE_GROUPS)
                for v in [groups[k]["F"]]
                if v["verified"]
            ),
        ),
        "下表按强制帧的真实截图区间分组，只列有已核实请求的组。`all` 包含其下各阶段。未发布、"
        "已发布未读、后续调用读、同调用有效读和同调用无效读合计为强制数。严格读是有效读的子集。"
        "A / W / R 分别表示接受、等待、重试。逻辑只跟随原标记调用。`Matched` 要求前次等待和实际旧来源吻合；"
        "`Same input` 和 `Wait again` 分别以该子集为分母，允许重叠。\n\n"
        "Group by the forced source's capture phase. Omit groups without verified requests. `all` includes all phases. "
        "Unpublished, published unread, later use, same-call valid and same-call invalid sum to the number forced. "
        "Strict reads are a subset of valid reads. A / W / R denote accept, wait and retry for the marked call. "
        "`Matched` requires the preceding wait to have consumed the prior source. `Same input` and `Wait again` are overlapping subsets of matches.",
        table(
            "Group|Audited F|Phase|Forced|Unpublished / unread / later|Valid / invalid / strict|Effect A / W / R|Recorded A / W / R / drain|Matched / same input / wait again|Live final / commit",
            phase_rows(groups),
        ),
        "每段按实际端点独立计。入口至发布覆盖所有得到发布的强制帧；后续各段仅取原调用。"
        "排空保留已返回的模型输出，缺末次判定。缺测数以本组本阶段的强制数为分母。\n\n"
        "Each interval uses its own observed endpoints. Entry to publication includes all published forced frames. Later intervals follow only the marked call. "
        "A drained comparison retains the model output and lacks a recorded decision. Missing counts use the forced total for that group and phase.",
        table(
            "Group|Phase|Interval|Observed|Missing|P50|P95",
            (
                (
                    label,
                    name,
                    key,
                    d["observed"],
                    d["missing"],
                    ms(d["p50"]),
                    ms(d["p95"]),
                )
                for label in ("all", *SAVE_GROUPS, "navigate")
                for name, row in groups[label]["F"]["phases"].items()
                if row["forced"]
                for key, d in row["intervals"].items()
            ),
        ),
        table(
            "Group|Comparison|n / P50 / P95",
            (
                (k, key, quantiles(groups[k]["F"][key]))
                for k in ("all", *SAVE_GROUPS)
                if groups[k]["F"]["verified"]
                for key in (
                    "forced_reader_duration",
                    "forced_entry_to_start",
                    "matched_wait_to_raw",
                    "matched_wait_to_valid",
                )
            ),
        ),
        table(
            "Group|Measure|Counts",
            (
                (k, key, counts(groups[k]["F"][key]))
                for k in ("all", *SAVE_GROUPS)
                if groups[k]["F"]["verified"]
                for key in (
                    "forced_same",
                    "forced_use",
                    "forced_effect",
                    "transition",
                    "forced_events",
                )
            ),
        ),
        "## 3 · 保存与后继请求 / Saves and successors",
        "表内分别列出模型输入匹配、各阶段结局和两臂成对差异。每项每个请求只计一次。"
        "按 F 是否触发分组；任一臂缺少完整会话审核时标为 unknown。未观察到的模型阶段不补成失败或相同。"
        "原判分仍覆盖全部位置。\n\n"
        "Input matches, stage outcomes and paired changes each count a request at most once per measure. "
        "Group by F exposure. A missing session audit in either arm makes the exposure unknown. "
        "Missing model stages are neither failures nor matches. The original scores still cover all positions.",
        table(
            "Group|Input|Pairs",
            (
                (k, key, counts(value))
                for k in SAVE_GROUPS
                for key, value in sorted(groups[k]["matching"].items())
            ),
        ),
        table(
            "Group|Arm|Evidence|Counts",
            (
                (k, a, key, counts(value))
                for k in SAVE_GROUPS
                for a in "CF"
                for v in [groups[k][a]]
                for key, value in [
                    *(
                        (x, v[x])
                        for x in (
                            "save_events",
                            "accepted_from",
                            "accepted_phase",
                            "save_consumers",
                            "check_counts",
                        )
                    ),
                    ("acceptance a", v["acceptance"]["a"]),
                    ("acceptance d", v["acceptance"]["d"]),
                ]
                if v["verified"] or key.startswith("acceptance ")
            ),
        ),
        table(
            "Group|F exposure|Measure|n|Both|C only|F only|Neither|Unknown",
            (
                (
                    k,
                    exposure,
                    key,
                    change["positions"],
                    v["both"],
                    v["C_only"],
                    v["F_only"],
                    v["neither"],
                    v["unobserved_or_not_applicable"],
                )
                for k in SAVE_GROUPS
                for exposure, change in groups[k]["transitions"].items()
                for key in flags
                for v in [change[key]]
            ),
        ),
        "每个保存一行。1 表示已观察到该事件，0 表示核实没有发生，— 表示整次会话未核实。"
        "`Write` 只查目标和全文，`Pass` 只查 Receipt 不匹配概率低于 0.5。`State` 表示真实来源在本次保存绘制覆盖内、"
        "读取有效、写入正确且 Reader 只识别出目标前台和已保存状态。`Gate` 只表示运行过，`Candidate` 还要求门控通过。\n\n"
        "One row per save. 1 means observed, 0 verified absent, and a dash indicates a missing session audit. "
        "`Write` checks target and text. `Pass` checks only Receipt mismatch below 0.5. "
        "`State` requires a valid read sourced within the saved draw interval, a correct write and a unique target foreground and saved state in Reader. "
        "`Gate` records invocation; `Candidate` also requires the gate to have passed.",
        table(
            "Pair|ID|Code|Arm|Trusted / legal / write|Capture / read / state|Effect accept / Receipt return / pass|Accepted / live|Gate / candidate / commit|Path a / d|Y / T_a / T_d",
            save_steps(pairs),
        ),
        "接替请求按前项的 F 触发状态分组。耗时差仅在成对可测时计算。X180 和 X220 是 X 的子组。\n\n"
        "Successors are grouped by preceding F exposure. Compute differences only for jointly observed times. X180 and X220 are subsets of X.",
        table(
            "Successor|Prior exposure|n|Δ Y / T_a / T_d|Δ first30 a / d",
            (
                (
                    k,
                    exposure,
                    g["positions"],
                    status(g["net"]),
                    joined((g["net"]["first30_a"], g["net"]["first30_d"])),
                )
                for k in groups
                if "_to_" in k
                for exposure, g in groups[k]["by_prior_exposure"].items()
            ),
        ),
        scales(
            (k + ":" + exposure + ":" + clock, stage, r)
            for k in groups
            if "_to_" in k
            for exposure, g in groups[k]["by_prior_exposure"].items()
            for clock, stages in g["timing"].items()
            for stage, r in stages.items()
        ),
        "## 4 · 每次强制 / Every forced forward",
        "前后帧号和阶段均按真实来源。R/G/S/C 为 RGB、网格、分数、格位相同。I/L/P 为与上次等待相比，"
        "Effect 输入、logits、概率相同。1 为是，0 为否。接收者一栏列出实际调用号和送达帧号。"
        "原始判定和记录的检查属于实际消费方，`drain` 表示比较超时后排空。末列只计原标记调用得到的最终有效接受、保存提交和正确完成。\n\n"
        "The prior and current sequence and phase use real sources. R/G/S/C indicate equal RGB, grid, scores and cells. "
        "I/L/P compare Effect input, logits and probabilities with the preceding wait. 1 means yes, 0 no. "
        "Recipient gives the actual call and delivered frame. Raw and recorded decisions belong to the actual consumer. "
        "`drain` denotes comparison timeout cleanup. The last column tracks live final acceptance, save commit and correctness through the marked call only.",
        table(
            "Pair|ID|Code|Action / check / call|Prior / seq|Phases|R / G / S / C|Reader ms|Use|Recipient|Valid / strict|I / L / P|Raw / recorded|Live / commit / Y",
            links,
        ),
    )


def segment_rows(result):
    for name, row in sorted(result["session_pairs"].items()):
        c, f = row["C"], row["F"]
        tasks = [p for p in result["pairs"] if p["pair"] == name]
        require(
            [p["request"] for p in tasks] == list(range(20)), "different segment count"
        )
        cutoffs = [0, *(p["due"] for p in tasks), 10_000_000_000]
        for i, (start, end) in enumerate(pairwise(cutoffs)):
            require(start < end, "reversed segment")
            left = c["reader_segments"][i] if c["verified"] else None
            right = f["reader_segments"][i] if f["verified"] else None
            extra = f["forced_segments"][i] if f["verified"] else None
            net = ordinary = None
            if c["verified"] and f["verified"]:
                net = row["net_segments"][i]
                ordinary = row["net_ordinary"][i]
                require(
                    0 <= extra <= right and right - left == net == extra + ordinary,
                    "unbalanced Reader segment",
                )
            if i:
                item = tasks[i - 1]
                marker = f"{item['request']}:{item['code']}"
            else:
                marker = "T0"
            yield (
                name,
                i,
                marker,
                ms(start),
                ms(end),
                left,
                right,
                extra,
                ordinary,
                net,
            )


def work_tables(sessions, result):
    models = ("reader", "effect", "receipt", "gate", "delta")
    verified = [s for s in sessions if s["verified"]]
    cpu, activity, replay, gaps = [], [], [], []
    for s in verified:
        name = s["name"]
        c, w = s["cost"], s["work"]
        counts, errors = s["offline"]["counts"], s["offline"]["errors"]
        start, stop = c["endpoint_errors"]
        require(
            c["endpoints_ok"] is all(abs(x) <= 5_000_000 for x in start + stop)
            and sum(c["cpu_parts"]) == c["cpu"]
            and sum(c["lifetime_parts"]) == c["lifetime_cpu"]
            and c["lifetime"] == c["startup"] + c["shutdown"] + 10_000_000_000,
            "inconsistent process-tree accounting",
        )
        cpu.append(
            (
                name,
                ms(c["startup"]),
                ms(c["shutdown"]),
                ms(c["lifetime"]),
                ms(c["cpu"]),
                ms(c["lifetime_cpu"]),
                joined(ms(t) for t in start),
                joined(ms(t) for t in stop),
                c["endpoints_ok"],
            )
        )
        require(
            w["capture"]["all"] == counts.get("captures", 0) == len(s["frames"])
            and counts.get("paints", 0) == len(s["draws"])
            and c["capture"] == w["capture"]["count"]
            and c["reader"] == w["reader"]["count"]
            and all(w[k]["all"] == counts.get(k, 0) for k in models),
            "offline replay coverage differs",
        )
        for k in ("capture", *models):
            m = w[k]
            require(
                sum(m["segments"]) == m["count"]
                and m["count"]
                + sum(m.get(key, 0) for key in ("pre", "post", "unreturned"))
                == m["all"],
                "missing work outside the window",
            )
            activity.append(
                (
                    name,
                    k,
                    m["count"],
                    m["all"],
                    m.get("pre", 0),
                    m.get("post", 0),
                    m.get("cross_in", 0),
                    m.get("cross_out", 0),
                    ms(m.get("sum")),
                    ms(m.get("union")),
                )
            )
        all_calls = w["all_model_intervals"]
        require(
            all_calls["sum"] == sum(w[k]["sum"] for k in models)
            and 0 <= all_calls["union"] <= all_calls["sum"],
            "inconsistent model intervals",
        )
        activity.append(
            (
                name,
                "all models",
                sum(w[k]["count"] for k in models),
                sum(w[k]["all"] for k in models),
                None,
                None,
                None,
                None,
                ms(all_calls["sum"]),
                ms(all_calls["union"]),
            )
        )
        gaps.append(
            (
                name,
                c["paint_changes"],
                c["uncovered"],
                c["checks"],
                c["changed_checks"],
                c["unpublished"],
                c["published_not_used"],
                c["cleanup"],
                c["effective"],
                c["strict"],
            )
        )
        replay.append(
            (
                name,
                *(counts.get(k, 0) for k in ("captures", "paints", "gates", *models)),
                *(
                    repr(errors[k]) if k in errors else None
                    for k in (
                        "pooled",
                        "effect_logits",
                        "effect_probability",
                        "mismatch",
                    )
                ),
            )
        )
    segments = list(segment_rows(result))
    require(len(segments) == 252, "missing work segments")
    return page(
        "WORK",
        "## 1 · 会话覆盖 / Session coverage",
        "先列所有会话的审核阶段。其余逐会话测量只列已核实的部分。可重建的早期会话有时缺少整批监督，"
        "这会否决整批推荐。未知会话的前向次数和用时保持缺测。\n\n"
        "Every session is listed with its audit stage. Per-session measurements below use verified sessions only. "
        "An early reconstructable session can lack full series supervision, which vetoes the overall recommendation. "
        "Unavailable sessions keep missing counts and times.",
        table(
            "Session|Stage|Verified|Supervised",
            (
                (s["name"], s["stage"], s["verified"], s["supervision"])
                for s in sessions
            ),
        ),
        "## 2 · 进程树与截图 / Process tree and captures",
        "CPU 为整棵会话进程树累计用户和内核时间。两个偏差区间是取样前后减去各自目标时刻。"
        "四个偏差绝对值均需不超过 5 ms。初始化和收尾按进程创建、固定边界及最终记账时刻计算。\n\n"
        "CPU sums user and kernel time over the session process tree. Each error pair subtracts the intended boundary from the times immediately before and after sampling. "
        "All four absolute deviations must be at most 5 ms. Startup and shutdown use creation, fixed boundaries and final accounting.",
        table(
            "Session|Startup|Shutdown|Lifetime|CPU window|CPU total|Start errors|Stop errors|Pass",
            cpu,
        ),
        "变化绘制按有动作归属的画面计，覆盖要求整张截图落在确认至下一次绘制或关槽之间。核验按调用计。"
        "`No signal` 表示有变化截图但缺少合格发布；`Unused` 表示已有合格发布却没有用它。\n\n"
        "Changed draws are action-owned. Coverage requires a full capture after acknowledgement and before the next draw or slot close. "
        "Checks count calls. `No signal` means there was a changed capture without a qualifying publication. `Unused` means qualifying changes were published but none was used.",
        table(
            "Session|Changed draws|Uncovered|Checks|With changes|No signal|Unused|Cleanup|Valid|Strict",
            gaps,
        ),
        "## 3 · 在线工作 / Online work",
        "固定窗从 T0 起 10 秒，按调用开始计数。`Pre` / `Post` 在窗外开始，`In` / `Out` 跨越左端或右端。"
        "时长为完整生命周期内实际模型区间的累加及并集。模型可以并行，二者均不能视为省下的时间。\n\n"
        "The fixed window spans ten seconds from T0. Count calls at entry. `Pre` and `Post` begin outside the window; `In` and `Out` cross its left or right boundary. "
        "Durations sum and merge actual model intervals over the whole session. Concurrent work can overlap. Neither measure estimates time saved.",
        table("Session|Work|Window|All|Pre|Post|In|Out|Sum|Union", activity),
        "## 4 · 原机离线核验 / Offline verification on the original host",
        "下表仅列复核调用。`Pixels` 是像素门控，`Gate` 是记忆提交门控。末四列为独立数值计算的最大绝对差，"
        "分别对应 Reader 汇聚、Effect logits、Effect 概率与 Receipt 不匹配概率。没有相应模型调用时留空。\n\n"
        "The following counts are offline checks. `Pixels` is the pixel reuse gate and `Gate` the memory gate. "
        "The last four columns are maximum absolute differences for Reader pooling, Effect logits and probabilities, and Receipt mismatch probability in the independent calculation. "
        "Missing comparisons remain blank.",
        table(
            "Session|Captures|Draws|Pixels|Reader|Effect|Receipt|Gate|Delta|Pool error|Logit error|Probability error|Mismatch error",
            replay,
        ),
        "## 5 · Reader 分段 / Reader segments",
        "左闭右开。`Start` 是该段起点对应的计划发令，任务归属见额外前向页。"
        "每段 Δ 都等于 F 强制数加普通前向净变化。若只有一臂核实，保留已知量并留空差值。\n\n"
        "Intervals include the left edge and exclude the right. `Start` is the scheduled release at the left edge. See Forced forwards for actual ownership. "
        "Every segment Δ equals forced F plus the net change in ordinary forwards. A one-sided audit retains the available counts and omits differences.",
        table("Pair|Segment|Start|From|Until|C|F|Forced F|Ordinary Δ|Δ", segments),
        table(
            "Pair|Forced outside|Window ordinary Δ|Session ordinary Δ|Session Δ",
            (
                (
                    name,
                    r["F"]["forced_outside"],
                    sum(r["net_ordinary"]) if r["net_ordinary"] is not None else None,
                    r["net_ordinary_all"],
                    r["net_reader_all"],
                )
                for name, r in sorted(result["session_pairs"].items())
            ),
        ),
    )


def render(bundle, result):
    """Invoke on the same validated objects as the arithmetic. Return Markdown only."""
    report = bundle["report"]
    require(
        bundle["source"] == "owned_headless_relay_cpu"
        and bundle["study"] == "force01"
        and bundle["format"] == "openskydive.check_forward.public.v1"
        and not bundle.get("artificial_fixture")
        and not any(s.get("artificial_fixture") for s in bundle["sessions"])
        and result["scope"] == "descriptive_only"
        and result["unit"] == bundle["unit"] == "ns"
        and len(bundle["sessions"]) == 24
        and len(result["session_pairs"]) == 12
        and len(result["pairs"]) == report["planned"] == 240,
        "different study source",
    )
    docs = {
        "TABLES": main_tables(bundle),
        "TIMES": clocks(report, result["groups"]),
        "CASES": cases(result),
        "FORWARDS": attribution(result),
        "WORK": work_tables(bundle["sessions"], result),
    }
    for name, text in docs.items():
        require(
            text.startswith("# Relay") and text.endswith("\n") and "\r" not in text,
            "invalid document",
        )
        for chapter in PAGES:
            require(
                text.count(f"](CHECK_FORWARD_{chapter}.md)") == int(chapter != name),
                "broken cross-reference",
            )
    tasks = Counter((p["pair"], p["request"]) for p in result["pairs"])
    require(
        len(tasks) == 240 and set(tasks.values()) == {1},
        "duplicate request in appendix",
    )
    return {f"CHECK_FORWARD_{k}.md": v for k, v in docs.items()}
