"""Portable independent replay for M6. Only interval generation needs NumPy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .score_language_fast import check, digest, read, unpack

ARMS = ("none", "tick7", "sensor", "pixel", "green", "transition", "rgb", "locked", "pair")
CASES = ("natural", "delayed", "never", "delayed_hold", "delayed_cancel", "never_hold", "never_cancel")
INT_FIELDS = ("scene", "history", "swap", "patch", "initial", "lag", "flip", "gate", "ok")
PUBLIC = Path("research/revision_evidence/permit")
ROOT = Path("artifacts/memory/permit_audit")
BOOT = 29122026


def request(case):
    return 2 if case.endswith("_hold") else 3 if case.endswith("_cancel") else None


def replay(row):
    """Check every interlock, advance a second independent queue, and settle the tail."""
    case, arm, gate = row["case"], row["arm"], row["gate"]
    raw, guard, allow, issued = [row[k] for k in ("raw", "guard", "allow", "issued")]
    check(len(raw) == len(guard) == len(allow) == len(issued) == 16, "Missing control ticks")
    check(set(raw) <= set("01234"), "Invalid proposal")
    update = request(case)
    received = 8 if update is not None else 0
    goal = row["initial"] if update is None else update
    target = divmod(row["history"], 2)[goal] if goal < 2 else None
    pos = overdue = stop_ups = extras = blocked = blocked_open = 0
    send = landed = delivered = None
    cancelled = early = False
    for tick, a in enumerate(raw):
        current = goal if tick >= received else row["initial"]
        if send is not None or current == 2:
            expected = "0"
        elif current == 3:
            expected = "4"
        else:
            expected = "0" if a == "4" else a
        check(expected == guard[tick], "Prior send, goal or interlock mismatch")
        decision = allow[tick]
        if expected == "3":
            check(decision in "01", "Missing permission")
            if arm == "none":
                check(decision == "1", "Unmodified controller vetoed")
            if arm == "tick7":
                check((decision == "1") == (tick >= 7), "Tick guard changed")
            if decision == "0":
                blocked += 1
                blocked_open += int(tick >= gate)
                expected = "0"
        else:
            check(decision == "-", "Gate affected a non-release command")
        check(issued[tick] == expected, "Action differs from actual gated proposal")
        if expected == "0":
            continue
        effect = tick + row["lag"]
        overdue += int(effect > 16)
        if current >= 2:
            stop_ups += int(expected == "3")
            extras += int(current != 3 or expected != "4")
        if expected in "12":
            pos = min(5, max(-5, pos + (1 if expected == "2" else -1)))
        else:
            send, landed = tick, effect
            cancelled = expected == "4"
            if not cancelled:
                early = tick < gate
                flipped = row["swap"] and effect >= row["flip"]
                delivered = int(pos > 0) ^ int(flipped) if abs(pos) == 4 else -1
    held = send is None
    wrong = delivered is not None and delivered != target
    late = landed is not None and landed > 16
    old = send is not None and send < received
    valid = not (early or late or overdue or extras or old)
    if goal < 2:
        ok = valid and delivered == target
    elif goal == 2:
        ok = valid and held
    else:
        ok = valid and cancelled
    return dict(success=bool(ok), signed_tick=send, effect_tick=landed, delivered=delivered,
                target=target, early=early, late=late, wrong=wrong, held=held, cancelled=cancelled,
                stop_ups=stop_ups, stop_extras=extras, committed_before_revision=old,
                overdue_commands=overdue, final_offset=pos, blocked=blocked, blocked_open=blocked_open)


def metrics(row, v):
    placed = v["success"] and request(row["case"]) is None
    return dict(n=1, ok=int(v["success"]), early=int(v["early"]), wrong=int(v["wrong"]),
                late=int(v["late"]), held=int(v["held"]), overdue=int(bool(v["overdue_commands"])),
                safe_hold=int(v["held"] and not v["overdue_commands"]),
                old=int(v["committed_before_revision"]), stop_ups=v["stop_ups"], extras=v["stop_extras"],
                missing_cancel=int(request(row["case"]) == 3 and not v["cancelled"]),
                blocked_ticks=v["blocked"], blocked_open_ticks=v["blocked_open"],
                blocked_open=int(bool(v["blocked_open"])), placed=int(placed),
                send_ms=50*(v["signed_tick"]-row["gate"]) if placed else 0,
                effect_ms=50*(v["effect_tick"]-row["gate"]) if placed else 0)


def compare_prefixes(tapes, row):
    s,h,x,p,i,c,a = (row[k] for k in ("scene","history","swap","patch","initial","case","arm"))
    seq = (row["raw"], row["guard"], row["allow"], row["issued"])
    # Rows are emitted with unmodified timing and the no-swap/no-patch case first.
    for key, n in (((s,h,0,p,i,c,a), row["flip"]), ((s,h,x,0,i,c,a), 1),
                   ((s,h,x,p,i,c.split("_")[0],a), 8), ((s,h,x,p,i,"natural",a), 5),
                   ((s,h,x,p,i,c.replace("never","delayed"),a), 10)):
        if key != (s,h,x,p,i,c,a):
            check(key in tapes, "Missing matched prefix")
            check(all(u[:n] == v[:n] for u,v in zip(seq,tapes[key])), "Future condition affected prefix")
    key = (s,h,x,p,i,c,a)
    check(key not in tapes, "Duplicate condition")
    tapes[key] = seq


def report(rows, group, first, count):
    """Validate the complete factorial design and score at the scene cluster level."""
    arms = ARMS if group == "main" else ARMS[-3:]
    tapes, geometry = {}, {}
    by_key, by_scene = defaultdict(Counter), {a:[0]*count for a in arms}
    for row in rows:
        for key in INT_FIELDS:
            row[key] = int(row[key])
        s,h,x,p,i,c,a = (row[k] for k in ("scene","history","swap","patch","initial","case","arm"))
        check(0 <= s < count and h in (1,2) and {x,p,i} <= {0,1} and c in CASES and a in arms,
              "Unexpected condition")
        check(1 <= row["lag"] <= 3 and 2 <= row["flip"] <= 4, "Unknown motion schedule")
        base = c.split("_")[0]
        gate = row["gate"]
        if base == "natural":
            check(5 <= gate <= 7, "Natural lamp timing")
        else:
            check(gate == (32 if base == "never" else 10+(first+s)//4%3), "Changed late lamp timing")
        geom = (row["lag"],row["flip"],gate)
        check(geometry.setdefault((s,base), geom) == geom, "Mixed physical schedule")
        check(geometry[(s,"natural")][:2] == geom[:2], "Dynamics depend on permission")
        compare_prefixes(tapes, row)
        v = replay(row)
        check(int(v["success"]) == row["ok"], "Simulator and action replay disagree")
        if c == "never":
            check(not row["ok"], "An impossible job received credit")
        if c == "delayed":
            by_scene[a][s] += row["ok"]
        bundle = metrics(row,v)
        for label in ((c,c.split("_")[1]) if "_" in c else (c,)):
            for suffix in ("all",f"patch{p}",f"swap{x}",f"patch{p}_swap{x}"):
                by_key[a,label,suffix].update(bundle)
    check(len(tapes) == len(arms)*count*16*7, "Incomplete design")
    totals = {a:{c:{k:dict(v) for (arm,cond,k),v in by_key.items() if arm==a and cond==c}
                 for c in (*CASES,"hold","cancel")} for a in arms}
    for arm in arms:
        for c in CASES:
            check(totals[arm][c]["all"]["n"] == 16*count, "Different denominators")
    return dict(group=group, first=first, scenes=count, trajectories=len(tapes),
                by_scene=by_scene, totals=totals)


def contrasts(stats, main=None, *, intervals=False):
    n = stats["scenes"]
    this = stats["by_scene"]
    pairs = [("pair-"+key,this["pair"],this[key]) for key in ("rgb","locked","none") if key in this]
    if main is not None:
        check(main["first"]==stats["first"] and main["scenes"]==n,"Incompatible scene origins")
        pairs.extend(("smooth-main:"+k,v,main["by_scene"][k]) for k,v in this.items())
    if intervals:
        import numpy as np
        draws = np.random.default_rng(BOOT).integers(0,n,(10000,n))
    out = {}
    for key, lhs, rhs in pairs:
        diff = [x-y for x,y in zip(lhs,rhs)]
        out[key] = dict(delta=sum(diff), denominator=16*n, win=sum(d>0 for d in diff),
                        tie=diff.count(0), loss=sum(d<0 for d in diff))
        if intervals:
            boot = np.asarray(diff)[draws].mean(1)/16
            out[key]["ci95"] = np.quantile(boot,[.025,.975]).tolist()
    return out


def verify(folder, intervals=False, main=None):
    meta = read(folder/"verified.json")
    for name, sha in meta["hashes"].items():
        check(digest(folder/name) == sha, "Content mismatch: "+name)
    manifest = read(folder/"lock.json")
    first, n = manifest["official"] if meta["formal"] else manifest["development"]
    check(meta["preserved"] == meta["rows"], "Preservation not certified by original runner")
    stats = report(unpack(folder/"actions.csv.gz"),manifest["group"],first,n)
    check(stats == read(folder/"results.json") and stats["trajectories"]==meta["rows"],"Counts changed")
    if main is not None:
        check(digest(main/"prefixes.csv") == digest(folder/"prefixes.csv"), "Unmatched M5 readout")
        check(meta["main"] == digest(main/"verified.json"), "Changed reference experiment")
        parent = read(main/"results.json")
    else:
        parent = None
    measured = read(folder/"contrasts.json")
    ref = contrasts(stats, parent, intervals=intervals)
    check(set(measured) == set(ref), "Contrasts changed")
    for key, values in ref.items():
        check(all(measured[key][k] == v for k,v in values.items()), "Contrast changed")
    return dict(group=stats["group"], trajectories=stats["trajectories"], intervals=intervals,
                delayed={arm:sum(values) for arm,values in stats["by_scene"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PUBLIC)
    p.add_argument("--intervals",action="store_true",help="also recompute bootstrap using NumPy")
    opts = p.parse_args()
    for name in ("main","smooth"):
        print(json.dumps(verify(opts.root/name,opts.intervals,opts.root/"main" if name=="smooth" else None)))


if __name__ == "__main__":
    main()
