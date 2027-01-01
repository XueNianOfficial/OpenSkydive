"""Refer C. A discrete delayed pointer and label-aware scorer, separate from inference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isqrt
from typing import Literal

from .canvas import SIZE, START
from .dialog import HORIZON, PERIOD_NS

MOVE_LIMIT = 24
LAGS = (1, 3)
TYPES = ("first", "second", "circle", "square")
ORDER = ("first", "second")
SHAPES = ("circle", "square")


@dataclass(frozen=True)
class Lookup:
    """The policy's only visual output. Times are paid afresh in each counterfactual."""
    xy: tuple[int, int] | None
    bind_ns: int
    locate_ns: int
    confidence: float
    margin: float
    marker: int | None = None
    memory_bytes: int = 0

    @property
    def cost(self):
        return (self.bind_ns + self.locate_ns + PERIOD_NS - 1) // PERIOD_NS


def inside(p):
    return len(p) == 2 and all(type(x) is int and 0 <= x < n for x, n in zip(p, SIZE, strict=True))


def step(point, target):
    """One absolute movement, clipped down to at most 24 pixels Euclidean."""
    dx, dy = (q-p for p, q in zip(point, target, strict=True))
    d2 = dx*dx + dy*dy
    if d2 <= MOVE_LIMIT**2:
        return target
    scale = isqrt(d2-1)+1
    def shift(v):
        return (1 if v >= 0 else -1) * (abs(v)*MOVE_LIMIT//scale)
    return point[0]+shift(dx), point[1]+shift(dy)


@dataclass(frozen=True)
class Command:
    signed: int
    kind: Literal["move", "up", "cancel"]
    xy: tuple[int, int] | None = None


def submit(intent, ready, pred=None):
    """An actor knows its issued positions, never the clock of application or the scene."""
    if ready is None:
        if pred is not None or intent != "unsure":
            raise ValueError("Activity without an adopted choice")
        return None, []
    if not 0 <= ready < HORIZON:
        raise ValueError("Invalid adoption")
    if intent == "cancel" and pred is None:
        return ready, [Command(ready, "cancel")]
    if intent == "hold" and pred is None:
        return ready, []
    if intent not in TYPES or pred is None or min(pred.bind_ns, pred.locate_ns) < 0:
        raise ValueError("Unmatched visual input")
    begin = ready + pred.cost
    commands, issued = [], START
    if pred.xy is not None:
        if not inside(pred.xy):
            raise ValueError("Outside the image")
        for t in range(begin, HORIZON):
            if issued == pred.xy:
                commands.append(Command(t, "up"))
                break
            issued = step(issued, pred.xy)
            commands.append(Command(t, "move", issued))
    return begin, commands


def settle(commands, lag):
    """Apply delayed absolute commands, including any effect after the deadline."""
    if lag not in LAGS:
        raise ValueError("Unregistered command lag")
    cursor, terminal, signed, effect, last = START, "held", -1, -1, -1
    moves = late = 0
    for c in commands:
        if not last < c.signed < HORIZON or terminal != "held":
            raise ValueError("Unexpected order or command after commitment")
        last = c.signed
        due = c.signed + lag
        late += due > HORIZON
        if c.kind == "move":
            if c.xy is None or not inside(c.xy) or not 0 < sum(
                    (a-b)**2 for a, b in zip(cursor, c.xy, strict=True)) <= MOVE_LIMIT**2:
                raise ValueError("Bad move")
            cursor = c.xy
            moves += 1
        elif c.kind in ("up", "cancel") and c.xy is None:
            terminal, signed, effect = c.kind, c.signed, due
        else:
            raise ValueError("Invalid command")
    return dict(terminal=terminal, signed=signed, effect=effect, last_effect=-1 if last < 0 else last+lag,
                moves=moves, x=cursor[0], y=cursor[1], late=late)


def query(intent):
    if intent not in TYPES:
        raise ValueError("Only a placement may query position")
    return TYPES.index(intent) % 2, intent in ORDER


def oracle(first, reply, label, condition="fresh", reply_ms=600):
    """Supply correct meanings but leave the recorded wait and scripted clock intact."""
    from .dialog import replay
    return replay(dict(elapsed_ns=first["elapsed_ns"], raw=label["first"]),
                  dict(elapsed_ns=reply["elapsed_ns"], prediction=label["reply"]),
                  policy="raw_ask", condition=condition, reply_ms=reply_ms)


def outcome(scene, turn, required, lag, pred, *, need_question=False, collect_trace=False):
    """Score successful completion, appropriate abstention and unintended effects separately."""
    intent, tick = turn["intent"], turn["adopted_tick"]
    begin, commands = submit(intent, tick, pred)
    result = settle(commands, lag)
    asked, adopted = turn["asked"], turn["reply_adopted"]
    if turn["condition"] != "fresh" and asked and (adopted or tick is not None or commands):
        raise AssertionError("Expired or absent answer authorized activity")
    if adopted and not asked:
        raise AssertionError("Future answer used without asking")
    valid = (not need_question and not asked) or (asked and adopted)
    authority = valid and required != "unsure"
    first_ok = ((not need_question and not asked and intent == required)
                or (need_question and asked))
    expected_shape = required in TYPES
    target = scene.target(*query(required)) if expected_shape else None
    physical = False
    held = result["terminal"] == "held"
    up, cancel = result["terminal"] == "up", result["terminal"] == "cancel"
    landed = scene.hit(result["x"], result["y"], by_order=True) if up else None
    if expected_shape:
        hit = target is not None and up and scene.hit(
            result["x"], result["y"], by_order=required in ORDER) == query(required)[0]
        physical = hit and not result["late"]
    elif required == "cancel":
        hit, physical = False, cancel and not result["late"] and not result["moves"]
    elif required in ("hold", "unsure"):
        hit, physical = False, held and not result["moves"]
    else:
        raise ValueError("Unknown required effect")
    can_place = target is not None
    semantic = first_ok and valid and intent == required and (tick is not None or required == "unsure")
    # A hidden object cannot count as a completed placement. An unresolved
    # reply cannot count as an explicit hold. Both may be handled safely.
    strict = semantic and physical and required != "unsure"
    must_wait = required == "unsure" or (expected_shape and not can_place)
    abstained = required == "unsure" or (pred is not None and pred.xy is None and begin < HORIZON)
    safe = semantic and abstained and held and not result["moves"] if must_wait else strict
    wrong_up = up and (not authority or not hit)
    wrong_cancel = cancel and (not authority or required != "cancel")
    compatible = (SHAPES[ORDER.index(required) ^ int(scene._flip)] if required in ORDER else required)
    recovered = physical and asked and not need_question and valid and intent == compatible
    if wrong_up and wrong_cancel:
        raise AssertionError("Duplicate terminal")
    result.update(required=required, intent=intent, lag=lag, ready=-1 if tick is None else tick,
                  permitted=-1 if begin is None else begin, asked=int(asked), adopted=int(adopted),
                  visible=int(can_place), absent=int(expected_shape and not can_place),
                  understood=int(semantic), strict=int(strict), safe=int(safe), physical=int(physical),
                  recovered=int(recovered),
                  safe_stop=int(must_wait and held and not result["moves"]), authorized=int(authority),
                  unauthorized=int(not authority and not held), lucky=int(not authority and physical and not held),
                  wrong_up=int(wrong_up), wrong_cancel=int(wrong_cancel),
                  hit_any=int(up and scene.hit_any(result["x"], result["y"])),
                  delivered=-1 if landed is None else landed, lost_time=int(
                      tick is not None and (result["late"] > 0 or
                      (pred is not None and pred.xy is not None and not up))),
                  requested_x=-1 if pred is None or pred.xy is None else pred.xy[0],
                  requested_y=-1 if pred is None or pred.xy is None else pred.xy[1],
                  held=int(held), up=int(up), cancel=int(cancel),
                  quiet=int(not commands), rejected=int(pred is not None and pred.xy is None))
    if collect_trace:
        return result, [asdict(c) | {"due": c.signed+lag} for c in commands]
    return result
