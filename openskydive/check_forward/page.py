"""Passive evidence from Relay's own network-blocked page. No actor-facing truth."""

from copy import deepcopy
from dataclasses import asdict, replace

from ..relay import HEIGHT, WIDTH
from ..relay.environment import Desktop
from . import require
from .ledger import Expired

INSTALL = """() => {
    if (window.forceEvents !== undefined) throw Error("duplicate listener");
    const rows = [];
    const watch = e => {
        if (e.type === "keydown" && e.key !== "Enter") return;
        const row = {ordinal:rows.length, at:performance.now(), type:e.type,
                     trusted:e.isTrusted, field:e.target===field,
                     focused:document.activeElement===field};
        if (e.type === "click") Object.assign(row, {x:e.clientX,y:e.clientY,button:e.button});
        else row.value = field.value;
        rows.push(Object.freeze(row));
    };
    for (const name of ["click","keydown"])
        document.addEventListener(name,watch,{capture:true,passive:true});
    window.forceEvents = () => rows.slice();
    return [innerWidth,innerHeight,devicePixelRatio];
}"""


class Log(list):
    """Observe the append, before Desktop can mutate the pending record."""

    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def append(self, item):
        super().append(item)
        desk = self.observer
        desk.owners.append(desk.active)
        desk.track("append", ordinal=len(self) - 1, record=item.copy())


class Effects(list):
    """The real list mutation may precede paint and application return."""

    def __init__(self, desk, kind):
        super().__init__()
        self.desk, self.kind = desk, kind

    def append(self, item):
        before = self.desk.clock()
        super().append(item)
        self.desk.track(
            "increment",
            effect=self.kind,
            index=len(self) - 1,
            value=item,
            before=before,
        )


class Page:
    """Forward the original calls unchanged, checking authority before each input."""

    def __init__(self, page, desk):
        self._page = page
        self.desk = desk
        self.keyboard = self.mouse = self

    async def _input(self, kind, value, method, *args):
        desk = self.desk
        require(desk.active is not None, "input outside dispatch")
        desk.ledger.demand("invoke", action=desk.active, input=kind)
        row = desk.track("input", input=kind, value=value)
        row["start"] = desk.clock()
        try:
            return await method(*args)
        except BaseException as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            row["end"] = desk.clock()

    async def press(self, key):
        require(key in ("Control+a", "Enter"), "unplanned key")
        return await self._input(key, None, self._page.keyboard.press, key)

    async def insert_text(self, value):
        require(type(value) is str and 1 <= len(value) <= 16, "unplanned text")
        return await self._input(
            "insert", value, self._page.keyboard.insert_text, value
        )

    async def click(self, x, y):
        require(0 <= x < WIDTH and 0 <= y < HEIGHT, "out-of-page click")
        return await self._input("click", [x, y], self._page.mouse.click, x, y)

    async def evaluate(self, expression, *args):
        if expression == "url=>window.show(url)":
            draw = self.desk.draws[-1]
            draw.update(data=args[0], show=self.desk.clock())
            result = await self._page.evaluate(expression, *args)
            draw["ack"] = self.desk.clock()
            return result
        kind = {
            "window.take()": "take",
            "field.value": "draft",
            "window.reset()": "reset",
        }
        row = self.desk.track(kind[expression])
        result = await self._page.evaluate(expression, *args)
        row.update(end=self.desk.clock(), value=result)
        return result


class RecordedDesk(Desktop):
    """Use Desktop.dispatch/apply as written, including its own sleep and timer."""

    def __init__(self, page, journal, ledger):
        super().__init__(Page(page, self))
        self.journal, self.ledger = journal, ledger
        self.clock = ledger.now
        self.slot = -4
        self.active = None
        self.drawing = False
        self.draws, self.records, self.owners = [], [], []
        self.received = None

    def track(self, kind, **values):
        row = {
            "id": len(self.records),
            "at": self.clock(),
            "kind": kind,
            "slot": self.slot,
            "action": self.active,
            **values,
        }
        self.records.append(row)
        return row

    def snapshot(self):
        return {
            "scene": asdict(self.scene),
            "faults": self.faults.copy(),
            "notes": self.notes.copy(),
            "log": deepcopy(list(self.log)),
            "saves": [list(pair) for pair in self.saves],
            "opens": self.opens.copy(),
        }

    async def install(self, seed, flipped):
        require(
            await self.page._page.evaluate(INSTALL) == [WIDTH, HEIGHT, 1],
            "wrong viewport",
        )
        await super().reset(seed, flipped)
        require(not self.log, "nonempty initial log")
        self.log = Log(self)
        self.opens, self.saves = Effects(self, "opens"), Effects(self, "saves")
        self.track("initial", state=self.snapshot())

    async def seal(self):
        require(self.timer is None and not self.drawing, "unfinished page operation")
        self.received = await self.page._page.evaluate("() => window.forceEvents()")
        self.track("final", state=self.snapshot())

    async def arrange(self, foreground, page, tick, fault, *, slot):
        require(
            self.timer is None and self.active is None and not self.drawing,
            "busy setup",
        )
        require(fault in (None, "delay") and slot > self.slot, "invalid fixture")
        self.slot = slot
        self.track("before_setup", state=self.snapshot())
        self.scene = replace(
            self.scene, window=foreground, page=page, status="ready", note="", tick=tick
        )
        self.faults = {"save": fault} if fault else {}
        await self.draw()
        self.track("after_setup", state=self.snapshot())

    async def draw(self):
        require(not self.drawing, "overlapping paint")
        self.drawing = True
        draw = {
            "id": len(self.draws),
            "start": self.clock(),
            "slot": self.slot,
            "action": self.active,
            "scene": asdict(self.scene),
        }
        self.draws.append(draw)
        self.track("draw", draw=draw["id"], state=self.snapshot())
        try:
            await super().draw()
            draw["end"] = self.clock()
        except BaseException as exc:
            draw["error"] = type(exc).__name__
            raise
        finally:
            self.drawing = False

    async def dispatch(self, action, value, valid, preview):
        require(self.active is None, "overlapping input")
        self.active = len(self.journal.actions) - 1
        self.track("before_input", state=self.snapshot())
        try:
            self.ledger.demand("input", action=self.active)
            await super().dispatch(action, value, valid, preview)
            if self.timer is not None:
                original, slot = self.active, self.slot

                def finished(task):
                    self.track(
                        "timer_end",
                        action=original,
                        slot=slot,
                        cancelled=task.cancelled(),
                        error=None
                        if task.cancelled() or task.exception() is None
                        else type(task.exception()).__name__,
                    )

                self.timer.add_done_callback(finished)
        except Expired:
            self.journal.actions[self.active].update(
                input_blocked=True, blocked_at=self.journal.at()
            )
        finally:
            self.track(
                "after_input", state=self.snapshot(), pending=self.timer is not None
            )
            self.active = None

    async def apply(self, key, event, record):
        ordinal = next(i for i, row in enumerate(self.log) if row is record)
        prior, self.active = self.active, self.owners[ordinal]
        require(prior in (None, self.active), "crossed effects")
        self.track(
            "before_apply", ordinal=ordinal, key=key, value=event, state=self.snapshot()
        )
        try:
            await super().apply(key, event, record)
            self.track("applied", ordinal=ordinal, state=self.snapshot())
        finally:
            self.active = prior

    async def settle(self):
        await super().settle()
        if hasattr(self, "scene"):
            self.track("drained", state=self.snapshot())
