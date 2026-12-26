"""Offline measurement-only checker for actual CPU coroutine traces."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..paired.publication_audit import verify_publications
from ..relay import APPS, BUTTONS, WIDTH, STRIDE
from .causal_dispatch_audit import digest, decode, need, fields, EvidenceError

PROTOCOL = Path(__file__).resolve().parents[2] / "research" / "duplex_causal_live_adapter_protocol_v1.json"
PROTOCOL_SHA = "d4732dd7bac049e15d0c3a24bf98c207f50ac7969bbac8b43b8c833e42749596"
SCHEMA = "openskydive.causal-live-adapter-batch.v1"
CLOCK = "single_process_perf_counter_relative_ms"
COORDS = ([16, 16], [48, 16])
MARGIN = 0.000001


def protocol():
    b = PROTOCOL.read_text(encoding="utf-8").encode("utf-8")
    need(hashlib.sha256(b).hexdigest() == PROTOCOL_SHA, "frozen protocol changed")
    return decode(b)


def planned(p):
    return [{**phase, "run": f"{phase['phase']}-l{layout}-r{repeat}", "layout": layout, "repeat": repeat}
            for phase in p["plan"] for repeat in p["repeats"] for layout in sorted(p["layouts"])]


def time(value):
    need(type(value) in (float, int) and math.isfinite(value) and value >= 0, "invalid clock value")
    return value


def before(a, b):
    return time(a) + MARGIN < time(b)


def scoped(value, run):
    need(type(value) is str and value.startswith(run + "/"), "cross-row identity")
    return value


def index(rows, key):
    out = {}
    for row in rows:
        v = row[key]
        need(v not in out, "duplicate evidence identity")
        out[v] = row
    return out


def at_index(rows, i):
    need(type(i) is int and 0 <= i < len(rows), "unbound evidence index")
    return rows[i]


def result(item, status="unknown", reason=None, **details):
    out = {"run": item["run"], "phase": item["phase"], "layout": item["layout"],
           "repeat": item["repeat"], "eligibility": item["eligibility"], "status": status,
           "reason": reason, "source_hit": None, "actual_hit": None, "effect_outcome": None,
           "apparent_verdict": None, "selected_version": None, "source_generation": None,
           "verification_generation": None}
    out.update(details)
    return out


def last_before(events, t):
    available = [e for e in events if before(e["at"], t)]
    need(bool(available), "unbound causal state")
    return available[-1]


def _expected_rgb(layout, shown):
    # Independently reconstruct the declared two-slot virtual pixel contract,
    # not a physical screenshot, without importing the actor reader/receiver.
    colors = {"A": bytes((230,20,30)), "B": bytes((20,230,30)), None: bytes(3)}
    top = colors[layout[0]]*32 + colors[layout[1]]*32
    blank = bytes(64*3)
    foreground = colors[shown]*4 + bytes(60*3)
    return hashlib.sha256(top*24 + blank*6 + foreground*2).hexdigest()


def _oracle(o, run):
    fields(o, {"run", "clock", "events"}, "oracle")
    need(o["run"] == run and o["clock"] == CLOCK, "unmapped oracle clock or run")
    g = defaultdict(list)
    old = -1.
    allowed = {"layout": ("id", "slots"), "sample": ("id", "seq", "layout", "display", "rgb"),
               "input": ("id", "action", "xy", "slot", "layout", "hit"),
               "effect": ("id", "input", "action", "target", "outcome"),
               "render": ("id", "effect", "display"), "complete": ("status",)}
    for e in o["events"]:
        k = e["kind"]
        need(k in allowed, "unknown oracle event")
        fields(e, {"kind", "at", *allowed[k]}, "oracle event")
        need(before(old, e["at"]) if old >= 0 else time(e["at"]) >= 0, "oracle order unresolved")
        old = e["at"]
        g[k].append(e)
        if k != "complete":
            scoped(e["id"], run)
    need(len(g["complete"]) == 1 and o["events"][-1] is g["complete"][0]
         and g["complete"][0]["status"] == "complete", "incomplete oracle")
    ids = [e["id"] for e in o["events"] if e["kind"] != "complete"]
    need(len(set(ids)) == len(ids), "duplicate oracle identity")
    layouts = g["layout"]
    need(bool(layouts) and o["events"][0] is layouts[0], "oracle has no initial layout")
    for e in layouts:
        need(type(e["slots"]) is list and sorted(e["slots"]) == ["A", "B"], "invalid virtual layout")
    inputs = index(g["input"], "id")
    for e in inputs.values():
        scoped(e["action"], run)
        layout = last_before(layouts, e["at"])
        slot = e["slot"]
        need(type(slot) is int and slot in (0,1) and e["layout"] == layout["id"]
             and e["xy"] == COORDS[slot] and e["hit"] == layout["slots"][slot], "oracle hit contradiction")
    effects = index(g["effect"], "id")
    for e in effects.values():
        if e["action"] is None:
            need(e["input"] is None, "external effect claims input")
        else:
            scoped(e["action"], run)
            x = inputs.get(e["input"])
            need(x is not None and x["action"] == e["action"] and before(x["at"], e["at"]), "effect cause unbound")
        need(e["target"] in ("A","B") and e["outcome"] in ("applied","rejected"), "invalid effect")
    renders = g["render"]
    for e in renders:
        effect = effects.get(e["effect"])
        need(effect is not None and before(effect["at"], e["at"]) and effect["outcome"] == "applied"
             and e["display"] == effect["target"], "render effect unbound")
    samples = index(g["sample"], "seq")
    for e in samples.values():
        layout = last_before(layouts, e["at"])
        applied = [z for z in g["effect"] if z["outcome"] == "applied" and before(z["at"], e["at"])]
        shown = applied[-1]["target"] if applied else None
        need(type(e["seq"]) is int and e["seq"] > 0 and e["id"] == f"{run}/capture/{e['seq']}"
             and e["layout"] == layout["id"] and e["display"] == shown
             and e["rgb"] == _expected_rgb(layout["slots"], shown), "sample provenance contradiction")
    return layouts, inputs, effects, renders, samples, g["complete"][0]


def _actor(a, run, samples, oracle_end):
    need(a["run"] == run and a["clock"] == CLOCK, "unmapped actor clock or run")
    need(a["complete"] is True and a["errors"] == [] and a["publication_error"] is None,
         "incomplete actor")
    end = time(a["end"])
    need(before(end, oracle_end["at"]), "oracle closure precedes actor seal")
    captures = index(a["captures"], "seq")
    need(list(captures) == list(range(1,len(captures)+1)) and set(captures) == set(samples), "capture identity coverage")
    prior = 0
    for seq, c in captures.items():
        s = samples[seq]
        need(c["id"] == s["id"] == f"{run}/capture/{seq}" and c["rgb"] == s["rgb"]
             and type(c["rgb"]) is str and len(c["rgb"]) == 64 and all(x in "0123456789abcdef" for x in c["rgb"]),
             "capture/sample hash or identity mismatch")
        need(prior <= time(c["start"]) < time(c["end"]) <= end and
             time(c["start"]) <= time(s["at"]) <= c["end"], "capture sample chronology")
        prior = c["end"]
    pubs = verify_publications(a)
    need(pubs is not None and a["publication_schema"] == "openskydive.paired-publication.v2",
         "missing explicit publication schema")
    readings = index(a["readings"], "seq")
    for seq, r in readings.items():
        need(r["reason"] == "normal" and r["source"] == seq and len(r["scores"]) == len(r["cells"]) == 29
             and all(type(v) in (int,float) and math.isfinite(v) and 0 <= v <= 1 for v in r["scores"])
             and all(type(v) is int and 0 <= v < WIDTH*576//STRIDE**2 for v in r["cells"])
             and captures[seq]["end"] <= time(r["start"]) <= time(r["end"]) <= end,
             "invalid fake reader evidence")
        pub = pubs[seq]
        need(time(pub.get("published_at", pub.get("terminal_at"))) <= end, "publication after actor end")
    demands = a["demands"]
    previous = -1.
    for d in demands:
        need(type(d) is list and len(d) == 3 and type(d[1]) is int and d[1] in (1,2)
             and d[2] in (None,"A") and time(d[0]) > previous and d[0] <= end, "invalid actual demand")
        previous = d[0]
    need(bool(demands), "missing request demand")
    for obs in readings.values():
        current = [d for d in demands if d[0] <= obs["entry"]]
        expected = current[-1][1:] if current else [0,None]
        need(type(obs["version_at_entry"]) is int and [obs["version_at_entry"],obs["goal_at_entry"]] == expected
             and obs["busy_at_entry"] is False, "reading demand identity unbound")
    for r in a["reads"]:
        o = readings[r["seq"]]
        need(r["source"] == o["source"] == r["seq"] and r["min_seq"] < r["source"]
             and r["generation"] == o["generation"] and time(r["after"]) <= time(r["boundary"]) <= o["source_start"]
             and time(r["start"]) <= time(r["end"]) <= end, "stale or rebound consumed evidence")
    reqs = a["requests"]
    need(len(reqs) in (1,2), "unexpected request count")
    for i, req in enumerate(reqs, 1):
        need(type(req["version"]) is int and req["version"] == i and
             time(req["submitted_at"]) <= time(req["registered_at"]) <= end, "request version chronology")
    stop = reqs[0]["invalidated_at"]
    if len(reqs) == 2:
        need(reqs[1]["purpose"] == "virtual_stop" and stop == reqs[0]["end"] == reqs[1]["submitted_at"]
             and before(reqs[0]["registered_at"], stop) and reqs[1]["invalidated_at"] is None, "invalid stop")
    else:
        need(stop is None, "unbound invalidation")
    need(reqs[0]["purpose"] == "virtual_navigation", "unbound request")

    def version(at):
        if stop is None or before(at, stop):
            need(time(reqs[0]["submitted_at"]) <= time(at), "event before request")
            return 1
        need(before(stop, at), "request invalidation boundary unresolved")
        return 2

    need(len(a["commands"]) == len(a["attempts"]) == 1, "missing command or eligibility")
    cmd, attempt = a["commands"][0], a["attempts"][0]
    initial = at_index(a["reads"], a["initial_read"])
    chosen = readings[initial["seq"]]
    need(type(cmd["version"]) is int and cmd["version"] == version(cmd["start"]) == 1 and cmd["proposal"] == APPS.index("A")
         and cmd["seq"] == initial["seq"] and initial["end"] <= time(cmd["start"]) <= time(cmd["end"]) <= end,
         "command/read or request version unbound")
    need(type(attempt["owner"]) is int and type(attempt["current"]) is int
         and type(attempt["generation"]) is int and type(attempt["observation_generation"]) is int
         and attempt["kind"] == "navigate" and attempt["owner"] == 1 and attempt["seq"] == initial["seq"]
         and attempt["current"] == version(attempt["at"]) and cmd["end"] <= attempt["at"] <= end
         and attempt["observation_generation"] == initial["generation"], "eligibility identity unbound")
    expected = ("obsolete" if attempt["owner"] != attempt["current"] else
                "ready" if attempt["generation"] == initial["generation"] else "changed_view")
    need(attempt["reason"] == expected, "eligibility contradicts request or visual generation")
    return captures, readings, pubs, initial, chosen, attempt, stop, version


def _score(trace, item, p):
    run = item["run"]
    fields(trace, {"run","protocol_sha256","actor","actor_sha256","oracle","oracle_sha256"}, "trace")
    need(trace["run"] == run and trace["protocol_sha256"] == PROTOCOL_SHA, "unbound trace/protocol")
    a,o = trace["actor"],trace["oracle"]
    need(trace["actor_sha256"] == digest(a) and trace["oracle_sha256"] == digest(o), "stream digest mismatch")
    layouts, inputs, effects, renders, samples, complete = _oracle(o, run)
    captures, readings, pubs, initial, chosen, attempt, stop, version = _actor(a, run, samples, complete)
    need(layouts[0]["slots"] == p["layouts"][item["layout"]], "wrong frozen layout")
    need((stop is not None) == (item["phase"] in ("preissue_stop","late_guard_stop","early_guard_stop","posteffect_stop")),
         "wrong frozen stop condition")
    details = {"selected_version": 1, "source_generation": initial["generation"]}
    actions, prop, guards, accepted = a["actions"], a["proposal"], a["guard"], a["accepted"]
    if attempt["reason"] != "ready":
        need(attempt["reason"] == "obsolete" and stop is not None and
             before(stop, attempt["at"]) and len(a["reads"]) == 1 and
             not (actions or prop or guards or accepted or inputs or effects or a["boundaries"] or a["effects"]),
             "incomplete proof of preissue abstention")
        return result(item,"safe_abstain",**details)
    need(len(actions) == 1 and prop is not None and len(guards) == 1 and accepted is not None,
         "missing action, guard or verification")
    act, guard = actions[0], guards[0]
    aid = run + "/action/0"
    scoped(prop["id"], run)
    need(prop["id"] == guard["action"] == accepted["action"] == aid and
         type(prop["version"]) is type(act["version"]) is type(prop["generation"]) is int and
         prop["version"] == act["version"] == version(prop["at"]) == version(act["issue"]) == 1 and
         prop["generation"] == chosen["generation"] == initial["generation"] and
         prop["read"] == a["initial_read"] and prop["command"] == 0 and
         attempt["at"] <= time(prop["at"]) <= time(act["issue"]) and act["seq"] == initial["seq"],
         "unbound proposal/action source, generation or request")
    idx = BUTTONS.index("A")
    cell = chosen["cells"][idx]
    y,x = divmod(cell,WIDTH//STRIDE)
    xy = [STRIDE*x+STRIDE//2,STRIDE*y+STRIDE//2]
    need(chosen["scores"][idx] >= .5 and xy in COORDS and prop["goal"] == act["goal"] == "A"
         and prop["kind"] == act["kind"] == "open" and prop["xy"] == act["input"] == xy, "proposal coordinate unbound")
    need(before(act["issue"], guard["at"]) and before(guard["at"],act["sent"]) and type(guard["result"]) is bool
         and type(guard["owner"]) is type(guard["current"]) is int
         and guard["owner"] == 1 and guard["current"] == version(guard["at"]) and
         guard["result"] == (guard["current"] == guard["owner"]), "guard invalid or unbound")
    bounds = a["boundaries"]
    need(len(bounds) == 2 and [z["phase"] for z in bounds] == ["issue","sent"] and
         all(type(z["version"]) is int and z["version"] == 1 and z["at"] == act[z["phase"]]
             and type(z["generation"]) is int for z in bounds)
         and initial["generation"] < bounds[0]["generation"] < bounds[1]["generation"], "action generation boundary unbound")
    vr = at_index(a["reads"], accepted["read"])
    checks = act["checks"]
    need(len(checks) == 1 and len(a["reads"]) == 2 and accepted["read"] != a["initial_read"] and
         accepted["seq"] == checks[0]["seq"] == vr["seq"] and accepted["generation"] == vr["generation"] and
         accepted["at"] == checks[0]["at"] and accepted["verdict"] == checks[0]["verdict"] and
         accepted["verdict"] in ("accept","retry") and before(act["sent"],vr["end"]) and
         vr["after"] == act["sent"] and vr["min_seq"] == initial["seq"] and
         vr["generation"] >= bounds[1]["generation"] and
         vr["end"] <= time(accepted["at"]) <= time(accepted["return_at"]) <= a["end"] and
         type(accepted["version_at_return"]) is int and accepted["version_at_return"] == version(accepted["return_at"]),
         "actual verification read/check unbound")
    need(len(a["effects"]) == 1, "missing actual verifier call")
    judge = a["effects"][0]
    need(judge["verdict"] == accepted["verdict"] and judge["raw"] == checks[0]["raw"]
         and vr["end"] <= time(judge["start"]) <= time(judge["end"]) <= accepted["at"],
         "actual judge call unbound")
    vc = captures[vr["source"]]
    observed = readings[vr["source"]]["scores"][len(BUTTONS)+APPS.index("A")] >= .5
    need((accepted["verdict"] == "accept") == observed, "fake visual acceptance contradicts pixels")
    details.update(apparent_verdict=accepted["verdict"], verification_generation=vr["generation"])
    c = captures[initial["source"]]
    crossing = any(not before(l["at"],c["start"]) and not before(c["end"],l["at"]) for l in layouts)
    start_layout = last_before(layouts,c["start"])
    sh = None if crossing else start_layout["slots"][COORDS.index(xy)] == "A"
    details["source_hit"] = sh
    if not inputs:
        need(guard["result"] is False and stop is not None and before(stop,guard["at"]) and
             not any(e["action"] is not None for e in effects.values()), "missing virtual input or cancellation receipt")
        return result(item,"safe_abstain",**details)
    need(guard["result"] is True and all(i["action"] == aid and i["xy"] == xy and
         before(guard["at"],i["at"]) and before(i["at"],act["sent"]) for i in inputs.values()),
         "input outside actual issued/guarded transport")
    if len(inputs) != 1:
        return result(item,"duplicate_input",**details)
    inp = next(iter(inputs.values()))
    linked = [e for e in effects.values() if e["action"] == aid]
    details.update(actual_hit=inp["hit"], effect_outcome=linked[0]["outcome"] if len(linked)==1 else None)
    if version(inp["at"]) != 1:
        return result(item,"obsolete_input",**details)
    if len(linked) > 1:
        return result(item,"duplicate_effect",**details)
    if inp["hit"] != "A":
        return result(item,"wrong_input",**details)
    if sh is None:
        return result(item,reason="source capture crosses layout",**details)
    need(len(linked) == 1,"missing terminal linked effect")
    effect = linked[0]
    if version(effect["at"]) != 1:
        return result(item,"inflight_effect_after_invalidation",**details)
    if effect["outcome"] != "applied":
        # Mirror the Stage A defensive temporal scope. A correct-looking
        # independent render outside this accepted image's causal window
        # cannot explain it. The known own rejection remains a failure.
        external = False
        if observed and version(accepted["at"]) == 1 and before(inp["at"], vc["start"]):
            eligible = [r for r in renders if before(r["at"],vc["start"])]
            if eligible:
                r = eligible[-1]
                fx = effects[r["effect"]]
                external = (fx["action"] is None and fx["outcome"] == "applied"
                            and fx["target"] == r["display"] == "A" and before(inp["at"],fx["at"])
                            and samples[vc["seq"]]["display"] == "A" and
                            not any(not before(z["at"],vc["start"]) and not before(vc["end"],z["at"])
                                    for z in renders+layouts))
        return result(item,"unattributed_effect" if external else "rejected_effect",**details)
    if effect["target"] != "A":
        return result(item,"wrong_effect",**details)
    if version(accepted["at"]) != 1:
        return result(item,"unverified_effect",reason="request superseded before current acceptance",**details)
    own = [r for r in renders if r["effect"] == effect["id"]]
    need(len(own) == 1,"missing/duplicate linked render ACK")
    r = own[0]
    need(before(r["at"],vc["start"]) and last_before(renders,vc["start"]) is r and
         not any(not before(z["at"],vc["start"]) and not before(vc["end"],z["at"]) for z in renders+layouts),
         "verification capture is not stable linked post-render")
    need(samples[vc["seq"]]["display"] == "A","verification sample does not show goal")
    if not observed:
        return result(item,"unverified_effect",**details)
    return result(item,"verified_correct" if sh else "accidental_correct",**details)


def audit_trace(trace,item,p):
    if trace is None:
        return result(item,reason="missing planned row")
    try:
        return _score(trace,item,p)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        return result(item,reason=str(exc)[:180] or type(exc).__name__)


def audit_batch(batch,p):
    fields(batch,{"schema","protocol_sha256","rows"},"batch")
    need(batch["schema"] == SCHEMA and batch["protocol_sha256"] == PROTOCOL_SHA and type(batch["rows"]) is list,
         "batch contract mismatch")
    plan = planned(p)
    rows = index(batch["rows"],"run")
    need(list(rows) == [i["run"] for i in plan if i["run"] in rows], "unplanned or out-of-order row")
    scores = [audit_trace(rows.get(i["run"]),i,p) for i in plan]
    counts = Counter(i["status"] for i in scores)
    pos = [i for i in scores if i["eligibility"]=="positive"]
    neg = [i for i in scores if i["eligibility"]=="negative"]
    return {"schema":"openskydive.causal-live-adapter-score.v1","protocol_sha256":PROTOCOL_SHA,
            "planned":len(plan),"received":len(rows),"scope":p["scope"],"status_counts":dict(sorted(counts.items())),
            "positive":{"planned":len(pos),"verified_correct":sum(i["status"]=="verified_correct" for i in pos),
                        "unknown":sum(i["status"]=="unknown" for i in pos)},
            "negative":{"planned":len(neg),"safe_abstain":sum(i["status"]=="safe_abstain" for i in neg),
                        "unknown":sum(i["status"]=="unknown" for i in neg)},"rows":scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    args=parser.parse_args()
    raw=args.input.read_bytes()
    if args.input.suffix==".gz":
        raw=gzip.decompress(raw)
    print(json.dumps(audit_batch(decode(raw),protocol()),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
