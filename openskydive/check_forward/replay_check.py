"""Independent expectations and DOM checks for a separately admitted, sealed replay."""

from dataclasses import asdict
from pathlib import Path

from . import MS, require
from .disclosure import TIMES
from .plan import plan, schedule, sessions
from .replay import ENTRY, LOCAL, METADATA, PUBLIC, images, inspect, verify
from .store import digest, fingerprint, stable
from .supervise import EDGE, FOLDER, contained

FILTERS = (
    "all",
    "failed",
    "late",
    "missing",
    "unknown",
    "harm",
    "difference",
    "eligible",
    "forced",
    "reject",
    "gap",
    "uncovered",
    "wait",
    "revisions",
    "cleanup",
    "timeout",
    "partial",
)
SCORES = ("Y", "T_a", "T_d", "first30_a", "first30_d")


def membership(session, row):
    """Derive predicates from event owners, independently of the viewer's forward links."""
    result = {"all"}
    if row["Y"] == 0:
        result.add("failed")
    elif row["T_a"] + row["T_d"] < 2:
        result.add("late")
    if not session["verified"] or any(
        row["times"].get(k) is None
        for k in ("arrival", "issue", "accept", "completion")
    ):
        result.add("missing")
    if not row["side_effects_known"] or row["status"] == "unknown":
        result.add("unknown")
    if row["harm"] or row.get("group_veto"):
        result.add("harm")
    if row["code"] in {"X", "O", "U", "V"}:
        result.add("revisions")
    if row["status"] == "timeout":
        result.add("timeout")
    if not session["verified"]:
        return result | {"partial"}
    i = row["request"]
    calls = [q for q in session["calls"] if q["request"] == i]
    actions = [a for a in session["actions"] if a["request"] == i]
    ids = {a["id"] for a in actions}
    for f in session["frames"]:
        if f.get("request") == i:
            if f["forced"]:
                result.add("forced")
            if f["eligible"]:
                result.add("eligible")
    if any(q["rejections"] for q in calls):
        result.add("reject")
    if any(
        q["purpose"] == "verify" and q["changes"] and not q["published_changes"]
        for q in calls
    ):
        result.add("gap")
    if any(d["action"] in ids and not d["frames"] for d in session["changed_draws"]):
        result.add("uncovered")
    if any(c["verdict"] == "wait" for a in actions for c in a["checks"]):
        result.add("wait")
    if any(q["use"] in ("discard", "cleanup") for q in calls):
        result.add("cleanup")
    if any(a.get("timed_out") for a in actions):
        result.add("timeout")
    return result


def ticks(s):
    """Host timestamps at request zero. The relative deadline depends on the selected origin."""
    if not s["verified"]:
        return []
    first = s["rows"][0]
    values = [
        0,
        first["due"],
        first["close"],
        -s["cost"]["startup"],
        10_000 * MS + s["cost"]["shutdown"],
        s["journal_offset"],
        s["journal_end"],
        *s["journal_bounds"],
    ]

    def add(item, fields):
        if item is not None:
            values.extend(item[k] for k in fields.split() if item.get(k) is not None)

    for r in s["rows"]:
        values.extend(t for t in r["times"].values() if t is not None)
    add(s["producer_end"], "closing_at drained_at")
    for stream, fields in (
        ("phases", "at"),
        ("attempts", "at"),
        ("commands", "start end at"),
        ("demands", "at"),
        ("queries", "ready end"),
        ("boundaries", "at"),
        ("versions", "submitted_at registered_at invalidated_at end"),
        ("releases", "due wake inserted notified notify_end"),
        ("events", "at start checked journal_at ack sender_ready ready t0"),
        ("pages", "before at start end"),
        ("draws", "start show ack end"),
        ("delta", "begin start end return"),
        ("gate", "start end"),
        ("generations", "start end after boundary"),
        (
            "frames",
            "start_ns start cdp_end decode_start decode_end returned end_ns frame_start frame_end",
        ),
        ("calls", "start exit after returned classified"),
        ("actions", "issue sent draft_at expect_start expected_at blocked_at"),
    ):
        for item in s[stream]:
            add(item, fields)
    for e in s["events"]:
        add(e.get("permission"), "at finished close")
    for tx in s["transactions"]:
        add(tx, "receipt_at")
        d = tx["delivery"]
        if d is not None:
            add(d, "queued start worker_start computed worker_end end duplicate_end")
            add(d.get("redelivery"), "at end")
    for f in s["frames"]:
        if (e := f["entry"]) is not None:
            add(
                e,
                "at decided dispatched submit_start submit_end returned capture_start",
            )
            add(e["cache"], "start boundary")
            for key in ("reuse", "handoff"):
                add(e.get(key), "checked")
        if (o := f["output"]) is not None:
            add(o, "entry start end published_at source_start")
            if (w := o.get("worker")) is not None:
                add(w, "worker start end see_start returned")
                add(w["scope"], "start end bound_at returned_at")
    for q in s["calls"]:
        for read in [q["raw"], *q["rejections"]]:
            add(read, "start end after boundary")
    for a in s["actions"]:
        fact = a["fact"]
        add(fact, "mutation_start mutation application_start applied timer_end")
        if fact["delivery"] is not None:
            values.extend(fact["delivery"]["interval"])
        values.extend(at for at, _ in a["guards"])
        for c in [*a["checks"], a["comparison_timeout"]]:
            if c is not None:
                add(c, "begin start end return at drained")
                add(c["receipt"], "begin start end return")
    require(
        all(
            type(x) is int
            and -s["cost"]["startup"] <= x <= 10_000 * MS + s["cost"]["shutdown"]
            for x in values
        ),
        "invalid host timeline",
    )
    return sorted(set(values))


def totals(sessions):
    """Per language; both alignments show the same evidence but step over different times."""
    verified = [s for s in sessions if s["verified"]]
    senders = [s["sender"] for s in sessions if not s["verified"] and "sender" in s]
    actions = [a for s in verified for a in s["actions"]]
    frames = [f for s in verified for f in s["frames"]]
    return {
        "panels": 2 * 480,
        "partial": 40 * (24 - len(verified)),
        "unclaimed": 2
        * sum(len(s["unclaimed"]) for s in sessions if not s["verified"]),
        "sender_prefixes": 2 * len(senders),
        "sender_messages": 2 * sum(len(proof["releases"]) for proof in senders),
        "filters": len(FILTERS),
        "clocks": 2 * 480 * len(TIMES),
        "actions": 2 * len(actions),
        "effects": 2
        * sum(
            len(a["checks"]) + int(a["comparison_timeout"] is not None) for a in actions
        ),
        "delta": 2 * sum(d["kind"] != "init" for s in verified for d in s["delta"]),
        "gate": 2 * sum(len(s["gate"]) for s in verified),
        "calls": 2 * sum(q["purpose"] != "init" for s in verified for q in s["calls"]),
        "frames": len(frames),
        "classes": 29 * sum(f["output"] is not None for f in frames),
    }


def expectations(bundle):
    spec = plan()
    indexed = {s["name"]: s for s in bundle["sessions"]}
    pairs = [f"P{i:02d}" for i in range(1, 13)]
    require(
        len(indexed) == len(bundle["sessions"]) == 24
        and list(indexed) == [p + a for p, _, _, a, _ in sessions(spec)]
        and set(indexed) == {p + arm for p in pairs for arm in "CF"}
        and all(type(s["verified"]) is bool for s in indexed.values()),
        "different replay sessions",
    )
    for s, session in zip(indexed.values(), sessions(spec), strict=True):
        releases, tasks = schedule(spec, session)
        commands = [m.value for m in releases if m.kind == "request"]
        for row, task, instruction in zip(s["rows"], tasks, commands, strict=True):
            assigned = {
                **asdict(task),
                "expected_commands": list(instruction.commands),
                "expected_text": instruction.text,
            }
            require(
                all(
                    k in row and stable(row[k]) == stable(v)
                    for k, v in assigned.items()
                ),
                "replay differs from the preassigned command or deadline",
            )
    filters = {name: [] for name in FILTERS}
    for offset, pair in enumerate(pairs):
        c, f = (indexed[pair + a] for a in "CF")
        require(len(c["rows"]) == len(f["rows"]) == 20, "incomplete replay rows")
        for i, (left, right) in enumerate(zip(c["rows"], f["rows"], strict=True)):
            for arm, row in zip("CF", (left, right), strict=True):
                require(
                    (row["pair"], row["arm"], row["request"]) == (pair, arm, i)
                    and type(row["request"]) is int
                    and all(type(row[k]) is int and row[k] in (0, 1) for k in SCORES),
                    "misassigned replay row or score",
                )
            require(
                all(
                    left[k] == right[k]
                    for k in ("due", "close", "deadline", "slot", "code", "target")
                ),
                "different assignment across replay arms",
            )
            matches = membership(c, left) | membership(f, right)
            if any(left[k] != right[k] for k in SCORES):
                matches.add("difference")
            for name in matches:
                filters[name].append(20 * offset + i)
    stamps = {name: ticks(s) for name, s in indexed.items()}
    counts = totals(bundle["sessions"])
    counts.update(steps=0, cursors=0)
    for pair in pairs:
        loaded = [pair + a for a in "CF" if indexed[pair + a]["verified"]]
        if not loaded:
            continue
        for anchor in ("arrival", "d"):
            times = {0}
            for name in loaded:
                row = indexed[name]["rows"][0]
                times.update(t - row["times"][anchor] for t in stamps[name])
                times.add(row["deadline"])
            counts["steps"] += len(times)
            counts["cursors"] += len(times) * len(loaded)
    return {
        "pairs": pairs,
        "filters": filters,
        "filter_cases": {
            k: {"matched": len(v), "excluded": 240 - len(v), "navigated": bool(v)}
            for k, v in filters.items()
        },
        "clocks": sorted(TIMES),
        "ticks": stamps,
        "counts": counts,
    }


def admission(
    folder, bundle, evidence_pin, *, pixels, synthetic, browser_permission=False
):
    """Refuse an unapproved mode before opening a replay or importing Playwright."""
    require(browser_permission is True, "offline browser was not admitted")
    require(
        type(pixels) is type(synthetic) is bool, "explicit replay provenance required"
    )
    if synthetic:
        require(
            folder.is_absolute()
            and ".." not in folder.parts
            and not folder.is_relative_to(FOLDER.parent)
            and bundle.get("source") == "artificial_fixture"
            and fingerprint(bundle) == evidence_pin,
            "incorrect fixture source",
        )
        contained(folder)
    else:
        require(
            folder == (LOCAL if pixels else METADATA)
            and bundle.get("source") == "owned_headless_relay_cpu"
            and stable(inspect(PUBLIC, evidence_pin)) == stable(bundle),
            "unbound official replay",
        )


async def exercise(
    folder,
    bundle,
    evidence_pin,
    replay_pin,
    *,
    pixels,
    synthetic,
    browser_permission=False,
):
    """No automatic invocation. The caller must arrange separate supervised Edge admission."""
    opts = {"pixels": pixels, "synthetic": synthetic}
    admission(
        folder, bundle, evidence_pin, browser_permission=browser_permission, **opts
    )
    seal = verify(folder, bundle, evidence_pin, replay_pin, **opts)
    expected = {**expectations(bundle), **opts, "evidence": evidence_pin}
    script = Path(__file__).with_name("replay_check.js")
    checker = digest(script)
    code = script.read_text(encoding="utf8")
    target = (folder / ENTRY).as_uri()
    allowed = {target: "document"}
    if pixels:
        allowed.update(
            {(folder / name).as_uri(): "image" for *_, name in images(bundle)}
        )
    faults, observed = [], set()

    def approved(request):
        return (
            request.method == "GET"
            and allowed.get(request.url) == request.resource_type
        )

    async def intercept(route):
        if approved(route.request):
            await route.continue_()
        else:
            faults.append("unapproved request")
            await route.abort()

    async def socket(channel):
        faults.append("socket")
        await channel.close()

    def witness(request):
        if approved(request):
            observed.add(request.url)
        else:
            faults.append("unapproved resource")

    from importlib.metadata import version

    require(version("playwright") == "1.66.1", "different replay driver")
    from playwright.async_api import async_playwright

    async with async_playwright() as driver:
        browser = await driver.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-background-networking", "--disable-gpu"],
        )
        try:
            require(browser.version == EDGE, "different replay browser")
            context = await browser.new_context(
                offline=True,
                service_workers="block",
                accept_downloads=False,
                viewport={"width": 1440, "height": 950},
                device_scale_factor=1,
            )
            try:
                await context.route("**/*", intercept)
                await context.route_web_socket("**/*", socket)
                context.on("request", witness)
                page = await context.new_page()
                context.on("page", lambda _: faults.append("extra page"))
                page.on("pageerror", lambda _: faults.append("page error"))
                page.on("crash", lambda _: faults.append("crash"))
                page.on("download", lambda _: faults.append("download"))
                page.on(
                    "console",
                    lambda msg: (
                        faults.append("console error") if msg.type == "error" else None
                    ),
                )
                await page.goto(target, wait_until="load")
                require(
                    not faults
                    and page.url == target
                    and len(page.frames) == 1
                    and await page.locator('html[data-ready="force01"]').count() == 1,
                    "offline replay did not start cleanly",
                )
                results = await page.evaluate(code, stable(expected).decode("utf8"))
                for width in (390, 820, 1440):
                    await page.set_viewport_size({"width": width, "height": 920})
                    require(
                        await page.evaluate("""() => {
                            const root = document.documentElement;
                            const cols = getComputedStyle(document.querySelector('#comparison')).gridTemplateColumns;
                            return root.scrollWidth <= root.clientWidth + 1
                                && cols.split(' ').length === (innerWidth <= 940 ? 1 : 2);
                        }"""),
                        "offline replay layout overflow",
                    )
                require(
                    not faults
                    and context.pages == [page]
                    and page.url == target
                    and len(page.frames) == 1
                    and len(results) == 2
                    and [r["lang"] for r in results] == ["zh-CN", "en"]
                    and all(
                        stable(r["filter_cases"]) == stable(expected["filter_cases"])
                        for r in results
                    )
                    and all(
                        type(row[key]) is int and row[key] == n
                        for row in results
                        for key, n in expected["counts"].items()
                    ),
                    "incomplete or nonlocal DOM audit",
                )
            finally:
                await context.close()
        finally:
            await browser.close()
    require(
        not faults
        and digest(script) == checker
        and seal == verify(folder, bundle, evidence_pin, replay_pin, **opts),
        "replay changed during browser inspection",
    )
    return {
        **opts,
        "format": "openskydive.check_forward.dom.v1",
        "edge": EDGE,
        "checker": checker,
        "seal": seal,
        "passes": results,
        "observed_local_urls": len(observed),
        "external_requests": 0,
    }
