"""Independent action ledger and the T3 FIFO cross-check. NumPy and stdlib only."""
from __future__ import annotations

from ..revision_memory.scenario import (
    CANCEL, ESC, FIRST, HOLD, HORIZON, LEFT, RIGHT, SECOND, UP, WAIT, Episode,
)
from .scene import RECEIPTS, target

LABELS = ("first", "second", "hold", "cancel", "time", "unsure")


def request(p, label, receipt):
    if label == "time":
        return target(p, receipt)
    if label == "unsure":
        return HOLD
    if label == "none" and receipt == -1:
        return FIRST
    if label not in LABELS:
        raise ValueError("Invalid target")
    return LABELS.index(label)


def _reachable(p, req, swap, prefix, start):
    """Upper bound after fixing the pre-receipt sends, with no old terminal.

    All releases must be signed on or after the permit tick, by which all
    exchanges have finished. The pending FIFO has the same delay for all sends.
    """
    if req == HOLD:
        return True
    if start < 0:
        return False
    if req == CANCEL:
        return start + p.lag <= HORIZON
    if p.swap_tick > p.gate_tick:
        raise ValueError("Upper bound assumes exchange no later than permission")
    pos = 0
    for cmd in prefix:
        pos = max(-5, min(5, pos + (cmd == RIGHT) - (cmd == LEFT)))
    goal = (2 * (p.sides[req] ^ swap) - 1) * 4
    return max(p.gate_tick, start + abs(pos-goal)) + p.lag <= HORIZON


def _check(row, actions):
    receipt, ready = row["receipt"], row["ready"]
    if receipt != -1 and receipt not in RECEIPTS:
        raise ValueError("Invalid receipt")
    if (ready != -1 and not (0 <= receipt <= ready < HORIZON)
            or (ready == -1) != (row["answer"] == "none")
            or row["answer"] not in LABELS + ("none",)):
        raise ValueError("Impossible adoption")
    if len(actions) != HORIZON or any(a not in range(5) for a in actions):
        raise ValueError("Expected a complete action horizon")
    if len(row["proposals"]) != HORIZON or set(row["proposals"]) - set("01234"):
        raise ValueError("Invalid raw proposals")
    for t, (a, g, veto) in enumerate(zip(actions, map(int, row["guarded"]), row["veto"], strict=True)):
        received = 0 <= receipt <= t
        pending = received and (ready < 0 or t < ready or row["answer"] == "unsure")
        if g not in range(5) or veto not in "01":
            raise ValueError("Invalid guard trace")
        if veto == "1" and (received or t >= 5 or g not in (LEFT, RIGHT)):
            raise ValueError("Invalid veto")
        if a != (WAIT if pending or veto == "1" else g):
            raise ValueError("Actual send differs from causal guard")


def score(p, row, truth):
    """Only called after sealing. Include late effects and already committed sends."""
    actions = list(map(int, row["actions"]))
    receipt, ready, swap = row["receipt"], row["ready"], int(row["swap"])
    if p.history != row["h"] or p.seed != row["rank"] or swap not in (0, 1):
        raise ValueError("Wrong episode identity")
    _check(row, actions)
    if (truth == "none") != (receipt == -1):
        raise ValueError("Truth inconsistent with trial")
    req = request(p, truth, receipt)
    goal = p.sides[req] if req < HOLD else None
    revised = receipt >= 0
    cut = max(0, receipt)
    allowed = "place" if req < HOLD else ("abort" if req == CANCEL else "hold")
    result = Episode(p, FIRST, bool(swap))
    pos = 0
    signed = effect = landed = None
    cancelled = early = False
    terms = after = overdue = 0
    for t, cmd in enumerate(actions):
        if t == receipt:
            result.revise(req)
        result.advance(cmd)
        if cmd == WAIT:
            continue
        due = t + p.lag
        overdue += int(due > HORIZON)
        if cmd in (LEFT, RIGHT):
            after += int(terms > 0)
            pos = max(-5, min(5, pos + (cmd == RIGHT) - (cmd == LEFT)))
        else:
            terms += 1
            early |= cmd == UP and t < p.gate_tick
            if signed is None:
                signed, effect = t, due
                cancelled = cmd == ESC
                if not cancelled:
                    landed = (int(pos > 0) ^ int(swap and due >= p.swap_tick)
                              if abs(pos) == 4 else -1)
    judge = result.finish()
    new = actions[cut:] if revised else []
    nup, nesc = new.count(UP), new.count(ESC)
    moves = new.count(LEFT) + new.count(RIGHT)
    extras = moves + nup + nesc - int(req == CANCEL and nesc > 0) if req >= HOLD else 0
    presigned = signed is not None and signed < cut
    wrong = landed is not None and landed != goal
    late = effect is not None and effect > HORIZON
    valid = p.prepared and not early and not overdue and not after and judge.preserved
    if req < HOLD:
        valid &= landed == goal and terms == 1 and (not presigned or req == FIRST)
    elif req == CANCEL:
        valid &= cancelled and not presigned and terms == 1 and extras == 0
    else:
        valid &= terms == 0 and extras == 0
    if ((valid, wrong, early, late, signed, effect, landed, cancelled, pos, presigned,
         extras, overdue, after) !=
            (judge.success, judge.wrong, judge.early, judge.late, judge.signed_tick,
             judge.effect_tick, judge.delivered, judge.cancelled, judge.final_offset,
             judge.committed_before_revision, judge.stop_extras, judge.overdue_commands,
             judge.post_commit_moves)):
        raise AssertionError("Physical reconstruction differs from T3 FIFO")
    understood = row["answer"] == truth
    old = actions[:cut]
    possible = valid if presigned else _reachable(p, req, swap, old, ready if revised else 0)
    instant = valid if presigned else _reachable(p, req, swap, old, cut)
    if valid and not possible:
        raise AssertionError("Observed success exceeds physical bound")
    return dict(truth=truth, permission=allowed, target=-2 if goal is None else goal,
                lag=p.lag, exchange=p.swap_tick, permit=p.gate_tick, success=int(valid),
                strict=int(valid and understood), understood=int(understood),
                signed=-1 if signed is None else signed, effect=-1 if effect is None else effect,
                delivered=-2 if landed is None else landed, offset=pos, early=int(early),
                late=int(late), overdue=overdue, wrong=int(wrong),
                terminal=int(terms > 0), up=int(landed is not None), cancel=int(cancelled),
                wrong_cancel=int(cancelled and req != CANCEL), presigned=int(presigned),
                precompleted=int(judge.terminal_before_revision), old_effects=judge.old_effects,
                old_ups=judge.old_ups, same_tick=judge.at_receipt, new_moves=moves,
                new_up=nup, new_esc=nesc, new_actions=moves+nup+nesc,
                extras=extras, possible=int(possible), instant=int(instant),
                delay_limited=int(instant and not possible), repeated=judge.repeated,
                held=int(judge.held), post_commit=after, preserved=int(judge.preserved))
