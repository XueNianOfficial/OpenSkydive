"""The only action adapter is the project's network-blocked, headless Relay page."""

from copy import deepcopy
from dataclasses import asdict

from ..paired.evidence import require
from ..relay import HEIGHT, WIDTH
from ..relay.environment import desktop
from . import journal, plan, vision

INSTALL = """() => {
    if (window.visitClicks !== undefined) throw Error("listener already installed");
    const received = [];
    document.addEventListener("click", e => {
        received.push([e.clientX, e.clientY, e.button, e.isTrusted]);
    }, {capture: true, passive: true});
    window.visitClicks = clear => {
        if (clear) received.length = 0;
        return received.map(row => row.slice());
    };
    return [innerWidth, innerHeight, devicePixelRatio];
}"""
READ = "() => window.visitClicks(false)"
CLEAR = "() => window.visitClicks(true)"
PAINT = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))"


async def settle(page, now):
    start = now()
    returned = await page.evaluate(PAINT)
    end = now()
    require(returned is True, "missing page pacing callback")
    return [start, end]


async def snapshot(desk):
    """A copy for the evidence stream only. Never route these values to the policy."""
    return {
        "clicks": await desk.page.evaluate(READ),
        "log": deepcopy(desk.log),
        "opens": list(desk.opens),
        "saves": deepcopy(desk.saves),
        "notes": dict(desk.notes),
        "scene": asdict(desk.scene),
        "faults": dict(desk.faults),
    }


def forbidden(*args):
    raise ValueError("save path disabled")


async def request(desk, cdp, observer, spec, index):
    now, store = observer.now, observer.store
    key = [spec["episode"], index]
    goal = spec["goal"]
    snapshot_start = now()
    pre = await snapshot(desk)
    store.event("before", key, snapshot_start, pre)
    query = now()
    b, before = await observer.acquire(cdp, key, "B", goal)
    point = vision.allowed(b["prediction"])
    armed = None
    if point is not None:
        # Desktop.dispatch pops one matching fault. Never carry a skipped request's
        # letter over, even when both requests have the same target.
        desk.faults = plan.fault(spec["word"][index - 1])
        armed = dict(desk.faults)
    store.event("choice", key, query, point, armed)
    issue = sent = waited = effect = None
    if point is not None:
        issue = now()
        try:
            await desk.dispatch("open", tuple(point), forbidden, forbidden)
        except BaseException:
            store.event("dispatch_failed", key, issue, now())
            raise
        sent = now()
        store.event("dispatch", key, issue, sent)
        waited = await settle(desk.page, now)
        store.event("paced", key, waited)
    v, after = await observer.acquire(cdp, key, "V", goal)
    if point is not None:
        effect = observer.judge_open(key, before, after, goal)
    post = await snapshot(desk)
    end = now()
    store.event("after", key, waited, post, end)
    return {
        "index": index,
        "snapshot_start": snapshot_start,
        "pre": pre,
        "query_start": query,
        "B": b,
        "point": point,
        "armed": armed,
        "issue": issue,
        "sent": sent,
        "settle": waited,
        "V": v,
        "effect": effect,
        "post": post,
        "end": end,
    }


async def episode(desk, cdp, observer, spec):
    now, store = observer.now, observer.store
    require(await desk.page.evaluate(CLEAR) == [], "uncleared click listener")
    start = now()
    store.event("reset", spec, start)
    await desk.reset(spec["seed"], flipped=spec["flipped"])
    reset_return = now()
    waited = await settle(desk.page, now)
    store.event("ready", spec["episode"], reset_return, waited)
    requests = [await request(desk, cdp, observer, spec, i) for i in (1, 2)]
    end = now()
    store.event("finished", spec["episode"], end)
    return {
        "spec": spec,
        "start": start,
        "reset_return": reset_return,
        "settle": waited,
        "requests": requests,
        "end": end,
    }


async def collect(observer, monitor, stream, lifecycle):
    now = observer.now
    schedule = plan.order()
    for wave in (1, 2):
        monitor.check("launch", wave)
        journal.emit(lifecycle, ["launch", wave, now()])
        async with desktop(show=False) as (desk, cdp):
            page = desk.page
            require(
                page.url == "about:blank"
                and len(page.context.pages) == 1
                and await page.evaluate(INSTALL) == [WIDTH, HEIGHT, 1],
                "unexpected isolated document",
            )
            version = page.context.browser.version
            journal.emit(lifecycle, ["opened", wave, now(), version])
            for spec in schedule:
                if spec["wave"] == wave:
                    monitor.check("episode", spec["episode"])
                    row = await episode(desk, cdp, observer, spec)
                    journal.emit(stream, row)
            require(
                page.url == "about:blank" and len(page.context.pages) == 1,
                "unexpected page change",
            )
            journal.emit(lifecycle, ["closing", wave, now()])
        journal.emit(lifecycle, ["closed", wave, now()])
        monitor.check("closed", wave)
