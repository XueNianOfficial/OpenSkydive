"""Read pinned assignments. Only the released instruction crosses into the writer."""

import hashlib
import json
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from . import MS, require

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "PLAN.json": "619f4a44e53d5451b4a990814d374a62f14452ea795682b055aae8803abf2f78",
    "PROTOCOL.md": "2e1707f35861bd75684ecabb0a39b03176a9067329d3ea3385766fc278d54d7c",
    "PROTOCOL.en.md": "09d1dd339cfbc804974b69df4be72eb1ee3eee77f63fcfadffed38ea35649198",
    "SCORE.md": "9df116c24b5a675ac5faf13a959e4418ca0d8f290bb2301c80d0aab5923b5527",
    "SCORE.en.md": "4f1c166a7b0b8814e11bb5ddd383acecf41e5ef46698b04ce30175c81a1820c7",
    "LEDGER.md": "abf08b80498092526743c9f1e55b7d2eb6a85318b1364ed3a8c8866d0026b760",
    "LEDGER.en.md": "7e1515d49284125b4e22d6ed773d07f33b8d622b88b9caf4e9578a3c41089354",
    "BOUNDARIES.md": "e480b28f782ec91bfef9620da37f937870b85fe841889d269c55c402a5af341e",
    "BOUNDARIES.en.md": "4a20367d9616b28df8603b22273585fe82a574f920d5dbb54d6dfb23219cd1fd",
}


def plan():
    files = {}
    for name, pin in PINS.items():
        data = (ROOT / "research" / ("CHECK_FORWARD_" + name)).read_bytes()
        require(hashlib.sha256(data).hexdigest() == pin, "changed " + name)
        files[name] = data
    return json.loads(files["PLAN.json"])


@dataclass(frozen=True, slots=True)
class Instruction:
    request: int
    commands: tuple[int, ...]
    text: str | None
    close: int


@dataclass(frozen=True, slots=True)
class Fixture:
    slot: int
    foreground: str
    page: int
    tick: int
    fault: str | None
    ready_before: int


@dataclass(frozen=True, slots=True)
class Release:
    due: int
    slot: int
    kind: str
    value: Instruction | Fixture | None


@dataclass(frozen=True, slots=True)
class Assignment:
    pair: str
    wave: int
    layout: int
    arm: str
    position: int
    request: int
    slot: str
    code: str
    operation: str
    target: str
    page_change: bool | None
    due: int
    close: int
    deadline: int


def sessions(spec):
    for pair, wave, layout, order in spec["pairs"]:
        for position, arm in enumerate(order):
            yield pair, wave, layout, arm, position


def layout_at(spec, index):
    require(type(index) is int and 0 <= index < 6, "invalid layout")
    return dict(zip(spec["layout_columns"], spec["layouts"][index], strict=True))


def schedule(spec, session):
    """Return immutable, relative releases and a separate offline scoring table."""
    require(session in sessions(spec), "unassigned session")
    pair, wave, index, arm, position = session
    layout = layout_at(spec, index)
    pages = {"a": layout["a"], "b": 1 - layout["a"]}
    codes = {
        key: (op, tuple(cmd), limit) for key, op, cmd, limit, _ in spec["requests"]
    }
    agenda, assignments = [], []
    for row in spec["slots"]:
        k, name, scene, side, fault, first, goal, even, odd, second, other = row
        base = k * spec["slot_ms"] * MS
        close = base + spec["slot_close_ms"] * MS
        page = pages[side]
        fixture = Fixture(
            k,
            layout[scene],
            page,
            spec["tick_at_slot_zero"] + k,
            fault,
            base + spec["first_ms"] * MS,
        )
        agenda.append(Release(base, k, "setup", fixture))
        arrivals = (
            (first, goal, spec["first_ms"]),
            (second, other, (even, odd)[index % 2]),
        )
        for code, alias, offset in arrivals:
            op, commands, limit = codes[code]
            target = layout[alias]
            nav = op == "navigate"
            text = None if nav else f"项目进度{k:02d}完成"
            request = len(assignments)
            due = base + offset * MS
            msg = Instruction(request, commands, text, close)
            agenda.append(Release(due, k, "request", msg))
            assignments.append(
                Assignment(
                    pair,
                    wave,
                    index,
                    arm,
                    position,
                    request,
                    name,
                    code,
                    op,
                    target,
                    target not in layout[f"page{page}"] if nav else None,
                    due,
                    close,
                    limit * MS,
                )
            )
        agenda.append(Release(close, k, "close", None))
    agenda.append(Release(spec["duration_ms"] * MS, len(spec["slots"]), "end", None))
    require(len(assignments) == 20, "wrong request count")
    require(all(a.due < b.due for a, b in pairwise(agenda)), "release order")
    return tuple(agenda), tuple(assignments)


def population(spec):
    return tuple(
        row for session in sessions(spec) for row in schedule(spec, session)[1]
    )


def anchored(agenda, t0):
    """Shift the whole table once, including slot boundaries. Never rebase a late item."""
    for item in agenda:
        value = item.value
        if isinstance(value, Fixture):
            value = replace(value, ready_before=t0 + value.ready_before)
        elif isinstance(value, Instruction):
            value = replace(value, close=t0 + value.close)
        yield replace(item, due=t0 + item.due, value=value)
