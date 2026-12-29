"""Hand-authored frozen stage-A controls. No actor obtains an oracle stream."""

import copy

from .causal_dispatch_audit import (ACTOR_IDS, ORACLE_IDS, BATCH_SCHEMA, PROTOCOL_SHA256, audit_batch, audit_trace, digest, planned)


GOAL = "T"
ACTION = "a1"
CLOCK = "virtual-common-us"


def _event(kind, t, order=10, **fields):
    return {"kind": kind, "t": t, "order": order, **fields}


def _append_capture(out, name, begin, end, slot, *, state="unique", epoch=1, read=True):
    """Actor-only opaque visual evidence; no object IDs from the oracle."""
    out.extend((
        _event("capture", end, id=f"c{name}", begin_us=begin, begin_order=1, epoch=epoch,
               rgb_sha256=digest({"virtual_view": name, "predicted_slot": slot, "state": state})),
        _event("reading", end+2000, id=f"r{name}", source=f"c{name}", epoch=epoch,
               entry_us=end+500, start_us=end+1000, state=state, slot=slot),
        _event("disposition", end+3000, reading=f"r{name}", source=f"c{name}", epoch=epoch, status="published"),
    ))
    if read:
        out.append(_event("read", end+4000, id=f"u{name}", reading=f"r{name}", source=f"c{name}", epoch=epoch))


def _proposal(out, slot, obs="0", at=9900, issue=10000, sent=20000):
    out.append(_event("proposal", at, action=ACTION, request="q1", epoch=1, read=f"u{obs}", slot=slot))
    if issue is not None:
        out.extend((_event("issue", issue, action=ACTION, epoch=1, slot=slot),
                    _event("sent", sent, action=ACTION)))


def _verification(out, slot, begin=24000, end=25000):
    _append_capture(out, "v", begin, end, slot)
    out.append(_event("verify", end+5000, action=ACTION, read="uv", verdict="accept", observed_goal=GOAL))


def _actor(case, first, alternate, record_end):
    """Build the scripted visible/host record before building the oracle.

    This is a control fixture, not a deployed or learned policy. It has no
    object layout, input-hit, logical effect or oracle parameter.
    """
    out = [_event("request", 0, id="q1", epoch=1, goal=GOAL)]
    if case == "absent_explicit_abstain":
        _append_capture(out, "0", 1000, 5000, None, state="absent")
        out.append(_event("abstain", 9500, request="q1", epoch=1, reason="absent"))
    elif case == "ambiguous_input":
        _append_capture(out, "0", 1000, 5000, alternate, state="ambiguous")
        _proposal(out, alternate)
    else:
        _append_capture(out, "0", 1000, 5000, first)
        if case == "cancel_before_input":
            _proposal(out, first, at=9500, issue=None)
            out.append(_event("invalidate", 10000, 5, request="q1", epoch=1, next_epoch=2))
            out.append(_event("abstain", 10100, request="q1", epoch=1, reason="obsolete"))
        elif case == "click_after_invalidate_at_tie":
            _proposal(out, first)
            out.append(_event("invalidate", 12000, 5, request="q1", epoch=1, next_epoch=2))
        else:
            if case == "fresh_after_swap":
                _append_capture(out, "1", 9100, 11000, alternate)
                _proposal(out, alternate, "1", at=16000, issue=17000, sent=21000)
            else:
                _proposal(out, first)
            _verification(out, first)
    out.append(_event("complete", record_end, status="complete"))
    return {"clock": CLOCK, "events": sorted(out, key=lambda z: (z["t"], z["order"]))}


def _slots(first):
    result = ["D1", "D2", "D3"]
    result.insert(first, GOAL)
    return result


def _oracle(case, first, alternate, record_end):
    """Independently script actual input/event/effect truth, not policy output."""
    slots = _slots(first)
    if case == "absent_explicit_abstain":
        slots[first] = None
    out = [_event("layout", 0, 0, id="L0", slots=slots, ambiguous=case == "ambiguous_input")]
    if case in ("fresh_after_swap", "stale_before_issue", "click_before_swap", "click_after_swap_same_final_view"):
        swapped = slots.copy()
        swapped[first], swapped[alternate] = swapped[alternate], swapped[first]
        swap = 8500 if case in ("fresh_after_swap", "stale_before_issue") else 13000
        out.append(_event("layout", swap, 0, id="L1", slots=swapped, ambiguous=False))
    if case not in ("absent_explicit_abstain", "cancel_before_input"):
        at = {"fresh_after_swap":18000, "click_after_swap_same_final_view":14000}.get(case,12000)
        position = alternate if case in ("fresh_after_swap", "ambiguous_input") else first
        latest = next(z for z in reversed(out) if z["kind"] == "layout" and z["t"] <= at)
        hit = latest["slots"][position]
        out.append(_event("input", at, 20, id="i1", action=ACTION, slot=position, layout=latest["id"], hit=hit))
        if case == "rejected_then_external_correct_view":
            out.append(_event("effect", 22000, 20, id="fx1", action=ACTION, input="i1", target=None, outcome="rejected"))
        else:
            out.extend((_event("effect", 22000, 20, id="fx1", action=ACTION, input="i1", target=hit, outcome="applied"),
                        _event("render", 22500, 20, id="ack1", effect="fx1", display=hit)))
        if case in ("click_after_swap_same_final_view", "rejected_then_external_correct_view"):
            out.extend((_event("effect", 23000, 20, id="external1", action=None, input=None, target=GOAL, outcome="applied"),
                        _event("render", 23500, 20, id="external_ack", effect="external1", display=GOAL)))
    out.append(_event("complete", record_end, 20, status="complete"))
    return {"clock": "unmapped-page-us" if case == "unmapped_clock" else CLOCK,
            "events": sorted(out, key=lambda z: (z["t"], z["order"]))}


def repin(trace):
    # In-memory hypothetical envelope after a mutation. It is not an excuse
    # to re-pin edited real evidence: these are deliberately synthetic controls.
    for key in ("actor", "oracle"):
        trace[f"{key}_sha256"] = digest(trace[key])
    return trace


def _scope(stream, run, fields):
    # Scope opaque IDs independently. It is not oracle-to-actor information.
    for e in stream["events"]:
        for key in fields.get(e["kind"], ()):
            if e[key] is not None:
                e[key] = run + "/" + e[key]
    return stream


def make_trace(item, p):
    first = item["layout"] % 4
    alternate = (first + 1) % 4
    end = p["clock"]["record_end_us"]
    actor = _scope(_actor(item["case"], first, alternate, end), item["run"], ACTOR_IDS)
    # Freeze and hash the actor before constructing the hidden truth stream.
    host_pin = digest(actor)
    oracle = _scope(_oracle(item["case"], first, alternate, end), item["run"], ORACLE_IDS)
    assert digest(actor) == host_pin
    return {"schema": p["trace"]["schema"], "protocol_sha256": PROTOCOL_SHA256,
            "run": item["run"], "actor_sha256": host_pin, "oracle_sha256": digest(oracle),
            "actor": actor, "oracle": oracle}


def batch(p):
    return {"schema": BATCH_SCHEMA, "protocol_sha256": PROTOCOL_SHA256,
            "rows": [make_trace(item, p) for item in planned(p)]}


def _sid(trace, name):
    return trace["run"] + "/" + name


def _event_of(trace, side, kind, **where):
    return next(e for e in trace[side]["events"] if e["kind"] == kind and
                all(e.get(k) == v or (type(v) is str and e.get(k) == _sid(trace,v)) for k,v in where.items()))


def _remove(trace, side, kind, **where):
    trace[side]["events"].remove(_event_of(trace, side, kind, **where))


def _add(trace, side, event):
    trace[side]["events"].append(event)
    trace[side]["events"].sort(key=lambda z:(z["t"],z["order"]))


def mutate(name, p):
    plan = {v["run"]:v for v in planned(p)}
    key = {"unmapped_reversed_clock":"stable-l00-B", "inflight_effect_after_invalidation":"preemption-l00-B"}.get(name,"stable-l00-A")
    item = plan[key]
    t = make_trace(item,p)
    if name == "missing_actor_complete":_remove(t,"actor","complete")
    elif name == "missing_oracle_complete":_remove(t,"oracle","complete")
    elif name == "duplicate_stamp":_add(t,"actor",copy.deepcopy(_event_of(t,"actor","read",id="u0")))
    elif name in ("duplicate_input_id","multiple_inputs"):
        a = copy.deepcopy(_event_of(t,"oracle","input"));a["t"] = 12500
        if name == "multiple_inputs":a["id"] = _sid(t,"i2")
        _add(t,"oracle",a)
    elif name in ("duplicate_effect_id","multiple_effects"):
        a = copy.deepcopy(_event_of(t,"oracle","effect",id="fx1"));a["t"] = 22100
        if name == "multiple_effects":a["id"] = _sid(t,"fx2")
        _add(t,"oracle",a)
    elif name == "wrong_effect_cause":_event_of(t,"oracle","effect",id="fx1")["action"]=_sid(t,"old-action")
    elif name == "missing_render":_remove(t,"oracle","render",id="ack1")
    elif name == "missing_fresh_verify":_remove(t,"actor","verify")
    elif name == "source_rebind":_event_of(t,"actor","read",id="u0")["source"]=_sid(t,"cv")
    elif name == "terminal_consumed":_event_of(t,"actor","disposition",reading="r0")["status"]="terminal_unpublished"
    elif name == "contradictory_hit":_event_of(t,"oracle","input")["hit"]="different-object"
    elif name == "unmapped_reversed_clock":_event_of(t,"oracle","input")["t"]=3000
    elif name == "inflight_effect_after_invalidation":
        _event_of(t,"actor","invalidate")["t"]=14000;t["actor"]["events"].sort(key=lambda z:(z["t"],z["order"]))
    elif name == "crossing_capture":
        initial=_event_of(t,"oracle","layout",id="L0");_add(t,"oracle",_event("layout",3000,0,id=_sid(t,"Lx"),slots=initial["slots"].copy(),ambiguous=False))
        _event_of(t,"oracle","input")["layout"]=_sid(t,"Lx")
    elif name == "accidental_correct":
        initial=_event_of(t,"oracle","layout",id="L0");good=initial["slots"].copy();bad=good.copy();bad[0],bad[1]=bad[1],bad[0];initial["slots"]=bad
        _add(t,"oracle",_event("layout",11000,0,id=_sid(t,"La"),slots=good,ambiguous=False));_event_of(t,"oracle","input")["layout"]=_sid(t,"La")
    elif name == "late_effect":
        _event_of(t,"oracle","effect",id="fx1")["t"]=410000
        _event_of(t,"oracle","render",id="ack1")["t"]=420000
        c=_event_of(t,"actor","capture",id="cv");c["begin_us"]=430000;c["t"]=431000
        r=_event_of(t,"actor","reading",id="rv");r.update(t=433000,entry_us=431500,start_us=432000)
        _event_of(t,"actor","disposition",reading="rv")["t"]=434000
        _event_of(t,"actor","read",id="uv")["t"]=435000
        _event_of(t,"actor","verify")["t"]=436000
    else:raise ValueError("unknown synthetic control")
    return repin(t),item


def independent_controls(p):
    results=[]
    for control in p["independent_controls"]:
        name=control["id"]
        if name=="missing_rows":
            data=batch(p)
            data["rows"]=[r for r in data["rows"] if r["run"] not in ("stable-l00-A","unavailable-l00-A")]
            score=audit_batch(data,p)
            observed=("unknown_denominators" if score["planned"]==96 and score["received"]==94
                      and score["positive"]["planned"]==64 and score["negative"]["planned"]==32
                      and score["positive"]["unknown"]==9 and score["negative"]["unknown"]==1
                      and score["positive"]["verified_correct"]==31 and score["negative"]["safe_abstain"]==15 else "invalid")
            results.append({"id":name,"expected":control["expected"],"observed":observed,"pass":observed==control["expected"]})
        else:
            trace,item=mutate(name,p); result=audit_trace(trace,item,p); observed=result["status"]
            results.append({"id":name,"expected":control["expected"],"observed":observed,"reason":result["reason"],"pass":observed==control["expected"]})
    return results
