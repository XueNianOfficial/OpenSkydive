"""Offline C1 evidence contract. No browser, model, OS input or device code."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from ..paired.publication import verify_publications
from ..recall.verified import ONLINE_PUBLICATION
from ..relay import APPS, BUTTONS, WIDTH, STRIDE

PROTOCOL = Path(__file__).resolve().parents[2]/"research/duplex_causal_headless_protocol_v1.json"
PROTOCOL_SHA = "d78294ed77816d4c7e5bc8103b0a312a8a0a2ab675404d8fdfdd09148eea6726"
SCHEMA = "openskydive.causal-headless-qualification-batch.v1"
HOST_CLOCK = "journal-perf-counter-ms"
COORDS = ((80,80),(144,80))
FOREGROUND = (16,160)
MARGIN = 0.000001


class Unknown(ValueError):
    pass


def need(ok, message):
    if not ok:
        raise Unknown(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),
                                    ensure_ascii=False,allow_nan=False).encode("utf-8")).hexdigest()


def protocol():
    raw=PROTOCOL.read_text(encoding="utf8").encode()
    need(hashlib.sha256(raw).hexdigest()==PROTOCOL_SHA,"frozen protocol changed")
    return json.loads(raw)


def plan(p):
    return [{**phase,"layout":layout,"run":f"{phase['phase']}-l{layout}"}
            for phase in p["phases"] for layout in sorted(p["layouts"])]


def number(x):
    need(type(x) in (int,float) and math.isfinite(x) and x>=0,"invalid monotonic time")
    return x


def integer(x):
    need(type(x) is int and x>=0,"invalid event identity")
    return x


def before(a,b):
    return number(a)+MARGIN<number(b)


def index(rows,key):
    result={}
    for r in rows:
        k=r[key];need(k not in result,"duplicate identity");result[k]=r
    return result


def rgb_color(value):
    need(type(value) is list and len(value)==3 and all(type(v) is int and 0<=v<=255 for v in value),
         "invalid RGB sample")
    r,g,b=value
    if r>=150 and r-g>=90 and r-b>=90:return "A"
    if g>=150 and g-r>=90 and g-b>=90:return "B"
    if max(value)<100 and max(value)-min(value)<=30:return None
    raise Unknown("ambiguous sampled color")


def bit(value):
    need(type(value) is list and len(value)==3 and all(type(v) is int and 0<=v<=255 for v in value),
         "invalid marker RGB")
    if min(value)>=200:return 1
    if max(value)<=55:return 0
    raise Unknown("ambiguous marker bit")


def pixel_token(samples):
    """Recompute revision witness from raw median RGBs, never from actor labels."""
    need(set(samples)=={"slots","foreground","marker","inverse"} and len(samples["slots"])==2
         and len(samples["marker"])==len(samples["inverse"])==8,"invalid pixel samples")
    bits=[bit(v) for v in samples["marker"]];opp=[bit(v) for v in samples["inverse"]]
    need(all(a+b==1 for a,b in zip(bits,opp,strict=True)),"marker inverse disagreement")
    serial=sum(v<<i for i,v in enumerate(bits));layout=serial&15;display=serial>>4
    slots=[rgb_color(v) for v in samples["slots"]];shown=rgb_color(samples["foreground"])
    need(layout>0 and sorted(slots)==["A","B"],"unknown visual layout token")
    return {"layout":layout,"display":display,"slots":slots,"shown":shown}


def page_ledger(page,run,phase):
    need(page["run"]==run and type(page["doc"]) is str and page["doc"]==run+"/document",
         "page run/document mismatch")
    number(page["origin"]); events=page["events"];need(type(events) is list and bool(events),"missing page ledger")
    groups={}
    old=0.;layout=0;display=0;slots=None
    known={}
    def prior(identity,kind=None):
        z=known.get(identity);need(z is not None and (kind is None or z["kind"]==kind),"unbound page event cause")
        return z
    for seq,e in enumerate(events,1):
        k=e["kind"];need(integer(e["seq"])==seq and e["id"]==f"{run}/{k}/{seq}","page sequence/identity gap")
        need(number(e["t"])>=old,"page clock regressed");old=e["t"]
        need(e["id"] not in known,"duplicate page ID")
        if k=="layout":
            need(integer(e["layout"])==layout+1 and integer(e["display"])==display
                 and type(e["slots"]) is list and sorted(e["slots"])==["A","B"],"invalid DOM layout transition")
            layout=e["layout"];slots=e["slots"]
        elif k in ("pointerdown","pointerup","click"):
            need(layout>0 and e["layout"]==layout and type(e["layout"]) is int
                 and e["display"]==display and type(e["display"]) is int and e["trusted"] is True
                 and type(e["button"]) is int and e["button"]==0,"invalid browser pointer event")
            xy=e["xy"];need(type(xy) is list and len(xy)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in xy),
                         "invalid DOM coordinates")
            i=e["slot"]
            if i is None:
                need(e["hit"] is None,"unbound DOM target")
            else:
                need(type(i) is int and i in (0,1) and e["hit"]==slots[i]
                     and abs(xy[0]-COORDS[i][0])<17 and abs(xy[1]-COORDS[i][1])<17,
                     "DOM event target/layout contradiction")
            if k!="pointerdown":
                down=prior(e["down"],"pointerdown")
                if k=="pointerup":
                    need(down["pointer_id"]==e["pointer_id"],"gesture pointer mismatch")
                else:
                    up=prior(e["up"],"pointerup")
                    need(up["down"]==down["id"],"click gesture mismatch")
        elif k=="effect":
            need(type(e["layout"]) is int and e["layout"]==layout and e["outcome"] in ("applied","rejected"),"effect transition")
            if e["cause"] is None:
                need(phase=="external_render" and e["outcome"]=="applied" and e["target"]=="A","undeclared external effect")
            else:
                click=prior(e["cause"],"click")
                need(e["target"]==click["hit"],"logical effect target contradicts actual click")
            if e["outcome"]=="applied":
                need(e["target"] in ("A","B"),"applied effect lacks target")
                display+=1
            need(integer(e["display"])==display,"display revision contradiction")
        elif k in ("layout_opportunity","render_opportunity"):
            cause=prior(e["cause"],"layout" if k=="layout_opportunity" else "effect")
            need(e["layout"]==cause["layout"] and e["display"]==cause["display"]
                 and integer(e["current_layout"])==layout and integer(e["current_display"])==display
                 and (k=="layout_opportunity" or cause["outcome"]=="applied"),"unbound render opportunity")
        elif k=="probe":
            need(type(e["label"]) is str,"invalid clock probe")
        elif k=="complete":
            need(e["status"]=="complete" and seq==len(events),"page log incomplete")
        else:
            raise Unknown("unexpected page record")
        known[e["id"]]=e;groups.setdefault(k,[]).append(e)
    need(events[-1]["kind"]=="complete" and len(groups.get("complete",[]))==1 and layout>0,"missing page terminal")
    # Distinct pointer gestures cannot silently be reused as one click.
    clicks=groups.get("click",[])
    need(len({x["down"] for x in clicks})==len(clicks) and len({x["up"] for x in clicks})==len(clicks),
         "duplicate click gesture")
    return groups,known


def validate_probes(probes,page,known):
    out=[];past=-1.;seq=0
    need(type(probes) is list and len(probes)>=2,"no clock bridge probes")
    for p in probes:
        e=known.get(p["id"])
        need(e is not None and e["kind"]=="probe" and e["seq"]==p["seq"] and e["t"]==p["t"] and e["label"]==p["label"]
             and p["doc"]==page["doc"] and p["origin"]==page["origin"],"probe document/identity mismatch")
        need(number(p["host_start"])<=number(p["host_end"]) and p["host_start"]>=past and p["seq"]>seq,
             "host probe order invalid")
        past=p["host_end"];seq=p["seq"];out.append(p)
    need(len(out)==sum(x["kind"]=="probe" for x in known.values()),"missing probe receipt")
    return out


def event_bounds(event,probes):
    """Bound page event using causal probes; no fitted point offset or drift assumption."""
    own=next((p for p in probes if p["seq"]==event["seq"]),None)
    if own:return own["host_start"],own["host_end"]
    earlier=[p for p in probes if p["seq"]<event["seq"]]
    later=[p for p in probes if p["seq"]>event["seq"]]
    if not earlier or not later:return None
    return earlier[-1]["host_start"],later[0]["host_end"]


def bounded_before(event,host,probes):
    b=event_bounds(event,probes)
    return b is not None and before(b[1],host)


def bounded_after(event,host,probes):
    b=event_bounds(event,probes)
    return b is not None and before(host,b[0])


def capture_content(c,groups):
    x=pixel_token(c["samples"])
    layouts=[z for z in groups.get("layout",[]) if z["layout"]==x["layout"]]
    applied=[z for z in groups.get("effect",[]) if z["outcome"]=="applied" and z["display"]==x["display"]]
    need(len(layouts)==1 and layouts[0]["slots"]==x["slots"],"pixel layout not witnessed by page")
    need((x["display"]==0 and x["shown"] is None and not applied) or
         (len(applied)==1 and applied[0]["target"]==x["shown"]),"pixel effect revision not witnessed")
    return x


def stable_capture(c,groups,probes):
    """Content token is separate from conservative whole-Frame stable interval."""
    x=capture_content(c,groups)
    for z in groups.get("layout",[])+[e for e in groups.get("effect",[]) if e["outcome"]=="applied"]:
        n=z["layout"] if z["kind"]=="layout" else z["display"]
        wanted=x["layout"] if z["kind"]=="layout" else x["display"]
        if n<=wanted:
            if not bounded_before(z,c["start"],probes):return x,False
        elif not bounded_after(z,c["end"],probes):
            return x,False
    return x,True


def verified_read(row,read_index,readings,captures):
    need(type(read_index) is int and 0<=read_index<len(row["reads"]),"unbound consume index")
    r=row["reads"][read_index]
    obs=readings[r["seq"]];source=readings[r["source"]];c=captures[r["source"]]
    need(type(r["generation"]) is int and obs["generation"]==source["generation"]==r["generation"]
         and obs["source"]==source["seq"]==source["source"]==c["seq"]
         and source["reason"]!="cache" and "published_at" in source and r["min_seq"]<r["source"]<=r["seq"]
         and number(r["after"])<=number(r["boundary"])<=number(c["start"])==number(obs["source_start"])
         and number(r["start"])<=number(r["end"]),"unbound consumed source or generation")
    return r,source,c


def result(item,status="unknown",reason=None,**fields):
    r={"run":item["run"],"eligibility":item["eligibility"],"phase":item["phase"],"status":status,"reason":reason,
       "source_hit":None,"dom_hit":None,"logical_effect":None,"apparent_verdict":None,
       "no_browser_pointer_proven":None,"verification_location":"unknown",
       "action_id":None,"input_id":None,"logical_effect_id":None,"render_opportunity_id":None,
       "source_frame_seq":None,"verification_frame_seq":None,"source_layout_epoch":None,
       "verification_display_epoch":None,"input_host_interval":None,"effect_host_interval":None}
    r.update(fields);return r


def _audit(trace,item,p):
    run=item["run"]
    need(trace["run"]==run and trace["protocol_sha256"]==PROTOCOL_SHA,"unbound trace")
    a=trace["actor"];page=trace["page"];probes=trace["probes"]
    need(all(trace[k+"_sha256"]==digest(trace[k]) for k in ("actor","page","probes")),"stream digest mismatch")
    need(a["run"]==run and a["clock"]==HOST_CLOCK and a["complete"] is True and a["errors"]==[]
         and type(a["blocked_requests"]) is int and a["blocked_requests"]==0,
         "incomplete actor stream")
    need(a["format"]==ONLINE_PUBLICATION and a["publication"] is True and a["publication_lifecycle"] is True
         and not {"publication_schema","publications","publication_audit","publication_audit_error"}.intersection(a),
         "missing or mixed explicit online publication contract")
    groups,known=page_ledger(page,run,item["phase"])
    probes=validate_probes(probes,page,known)
    need(groups["layout"][0]["slots"]==p["layouts"][item["layout"]],"wrong frozen mirror")
    verify_publications(a,lifecycle=True)
    # Page terminal proof must cover actor and owned producer termination,
    # not merely an early independent receiver prefix with no pointer event.
    owned=number(a["owned_workers_end"])
    final=[z for z in probes if z["label"]=="after_owned_workers"]
    need(len(final)==1 and final[0] is probes[-1]
         and number(a["end"])<=number(a["producer_end"]["drained_at"])<=owned
         and before(owned,final[0]["host_start"]),"final page probe does not cover owned worker closure")
    captures=index(a["captures"],"seq");readings=index(a["readings"],"seq")
    need(list(captures)==list(range(1,len(captures)+1)),"capture sequence gap")
    for seq,c in captures.items():
        need(c["id"]==f"{run}/capture/{seq}" and all(type(c[k]) is str and len(c[k])==64
             and all(ch in "0123456789abcdef" for ch in c[k]) for k in ("rgb_sha256","jpeg_sha256"))
             and number(c["start"])<=number(c["cdp_start"])<=number(c["cdp_end"])<=number(c["end"])<=owned,
             "capture request/Frame interval unbound")
    reqs=a["requests"];need(len(reqs) in (1,2) and all(type(q["version"]) is int and q["version"]==i
         for i,q in enumerate(reqs,1)),"request version invalid")
    for q in reqs:
        need(number(q["submitted_at"])<=number(q["registered_at"])<=number(q["end"])<=number(a["end"]),
             "request submission/registration/terminal chronology")
    stop=reqs[0]["invalidated_at"]
    need((stop is not None)==(len(reqs)==2) and (stop is None or
          stop==reqs[1]["submitted_at"]==reqs[0]["end"]),"unbound invalidation")
    need((stop is not None)==(item["phase"] in ("preissue_stop","early_guard_stop","posteffect_stop")),
         "unexpected frozen stop condition")

    def current(at):
        if stop is None or before(at,stop):v=1
        elif before(stop,at):v=2
        else:raise Unknown("request authority order unresolved")
        need(number(reqs[v-1]["registered_at"])<=number(at),"event before registered request")
        return v
    need(len(a["attempts"])==1 and len(a["commands"])==1,"unbound eligibility or command")
    attempt=a["attempts"][0];cmd=a["commands"][0]
    initial,source,c=verified_read(a,a["initial_read"],readings,captures)
    need(type(cmd["version"]) is int and cmd["version"]==current(cmd["start"])==1 and cmd["seq"]==initial["seq"]
         and type(cmd["proposal"]) is int and cmd["proposal"]==APPS.index("A")
         and number(reqs[0]["registered_at"])<=number(initial["after"])<=number(initial["end"])
         <=number(cmd["start"])<=number(cmd["end"])<=number(attempt["at"])
         and type(attempt["owner"]) is type(attempt["current"]) is int and attempt["owner"]==1
         and attempt["current"]==current(attempt["at"]) and attempt["seq"]==initial["seq"]
         and attempt["observation_generation"]==initial["generation"],"unbound proposal source/attempt")
    pdown=groups.get("pointerdown",[]);pup=groups.get("pointerup",[]);clicks=groups.get("click",[])
    effects=groups.get("effect",[]);details={"no_browser_pointer_proven":not(pdown or pup or clicks)}
    if not a["actions"]:
        need(item["phase"]=="preissue_stop" and stop is not None and before(stop,attempt["at"])
             and attempt["reason"]=="obsolete" and attempt["current"]==2
             and not(pdown or pup or clicks) and not any(e["cause"] is not None for e in effects)
             and not(a["proposal"] or a["guards"] or a["accepted"] or a["boundaries"] or a["effects"]),
             "missing valid stop/no-pointer evidence")
        return result(item,"safe_abstain",**details)
    need(len(a["actions"])==1 and type(attempt["current"]) is int and attempt["current"]==1
         and attempt["reason"]=="ready" and attempt["generation"]==initial["generation"],"unbound actual attempt")
    act=a["actions"][0];prop=a["proposal"];guard=a["guards"]
    need(prop["action_id"]==run+"/action/0" and type(act["version"]) is type(prop["version"]) is int
         and act["version"]==prop["version"]==current(act["issue"])==1
         and prop["generation"]==initial["generation"] and act["seq"]==initial["seq"] and
         prop["read"]==a["initial_read"] and prop["xy"]==act["input"] and act["goal"]=="A"
         and act["kind"]=="open" and number(attempt["at"])<=number(prop["at"])<=number(act["issue"])<=number(act["sent"])<=number(a["end"]),
         "action/source binding")
    boundaries=a["boundaries"]
    need(len(boundaries)==2 and [z["phase"] for z in boundaries]==["issue","sent"]
         and all(type(z["version"]) is int and z["version"]==1 and type(z["generation"]) is int
                 and z["at"]==act[z["phase"]] for z in boundaries)
         and initial["generation"]<boundaries[0]["generation"]<boundaries[1]["generation"],"unbound action generation")
    idx=BUTTONS.index("A");cell=source["cells"][idx];y,x=divmod(cell,WIDTH//STRIDE)
    xy=[STRIDE*x+STRIDE//2,STRIDE*y+STRIDE//2]
    need(source["scores"][idx]>=.5 and xy==act["input"] and tuple(xy) in COORDS,"unbound fake pixel route")
    need(len(guard)==1 and guard[0]["action_id"]==prop["action_id"] and type(guard[0]["result"]) is bool
         and type(guard[0]["version"]) is int and
         number(act["issue"])<=number(guard[0]["at"])<=number(act["sent"]),"unbound transport guard")
    v=guard[0]["version"]
    need(v==current(guard[0]["at"]) and guard[0]["result"]==(v==1),
         "guard contradicts request authority")
    content,stable=stable_capture(c,groups,probes)
    details.update(action_id=prop["action_id"],source_frame_seq=c["seq"],source_layout_epoch=content["layout"])
    if stable:details["source_hit"]=content["slots"][COORDS.index(tuple(xy))]=="A"
    accepted=a["accepted"];vr,vs,vc=verified_read(a,accepted["read"],readings,captures)
    need(accepted["action_id"]==prop["action_id"] and len(act["checks"])==1 and accepted["seq"]==vr["seq"]==act["checks"][0]["seq"]
         and accepted["verdict"]==act["checks"][0]["verdict"] and accepted["at"]==act["checks"][0]["at"]
         and type(accepted["generation"]) is int and vr["generation"]==accepted["generation"]>=boundaries[1]["generation"]
         and vr["after"]==act["sent"] and vr["min_seq"]==initial["seq"]
         and number(vr["end"])<=number(accepted["at"])<=number(accepted["return_at"])
         and type(accepted["version_at_return"]) is int
         and accepted["version_at_return"]==current(accepted["return_at"]),
         "unbound actual verification")
    # Actual deterministic fake Reader/judge contract: acceptance is a
    # statement about the consumed verifier foreground, not just a string.
    expected_verdict="accept" if vs["scores"][len(BUTTONS)+APPS.index("A")]>=.5 else "retry"
    need(accepted["verdict"]==expected_verdict,"actual verification contradicts consumed score")
    judges=a["effects"]
    need(type(judges) is list and len(judges)==1,"missing actual RecordedVision judge receipt")
    judge=judges[0];check=act["checks"][0]
    expected_raw=[1.,0.,0.] if expected_verdict=="accept" else [0.,0.,1.]
    need(judge["verdict"]==check["verdict"]==expected_verdict and
         judge["raw"]==check["raw"]==expected_raw and
         number(vr["end"])<=number(judge["start"])<=number(judge["end"])<=number(check["at"]),
         "actual RecordedVision judge/verification mismatch")
    details["apparent_verdict"]=accepted["verdict"]
    vtoken,vstable=stable_capture(vc,groups,probes)
    details.update(verification_frame_seq=vc["seq"],verification_display_epoch=vtoken["display"])
    if vstable:
        j=BUTTONS.index("A");vcell=vs["cells"][j];yy,xx=divmod(vcell,WIDTH//STRIDE)
        vxy=(STRIDE*xx+STRIDE//2,STRIDE*yy+STRIDE//2)
        if vs["scores"][j]>=.5 and vxy in COORDS:
            details["verification_location"]="target_hit" if vtoken["slots"][COORDS.index(vxy)]=="A" else "other_slot"
    if not clicks:
        return result(item,"no_dom_click" if pdown or pup else "unknown",
                      "no click event; pointer activity separately recorded",**details)
    if len(clicks)>1:return result(item,"duplicate_browser_click",**details)
    click=clicks[0];need(click["xy"]==xy and guard[0]["result"] is True,"click not bound to actual transport")
    need(all(z["xy"]==xy and bounded_after(z,guard[0]["at"],probes) and bounded_before(z,act["sent"],probes)
             for z in pdown+pup+clicks),"unresolved actual pointer/guard/transport order")
    details.update(dom_hit=click["hit"],input_id=click["id"],input_host_interval=event_bounds(click,probes))
    linked=[e for e in effects if e["cause"]==click["id"]]
    if len(linked)>1:return result(item,"duplicate_logical_effect",**details)
    need(len(linked)==1,"missing terminal click effect")
    effect=linked[0];details.update(logical_effect=effect["outcome"],logical_effect_id=effect["id"],
                                    effect_host_interval=event_bounds(effect,probes))
    if stop is not None:
        if bounded_after(click,stop,probes):return result(item,"obsolete_dom_input",**details)
        need(bounded_before(click,stop,probes),"unresolved click vs stop")
    if click["hit"]!="A":return result(item,"wrong_dom_input",**details)
    if current(accepted["at"])!=1:
        need(bounded_before(effect,stop,probes),"unresolved historical effect vs stop")
        return result(item,"unverified_effect","superseded before accepted verification",**details)
    need(effect["target"]=="A","wrong logical target")
    if effect["outcome"]!="applied":
        external=[e for e in effects if e["cause"] is None and e["outcome"]=="applied" and e["target"]=="A"
                  and e["seq"]>click["seq"]]
        matching=[z for z in groups.get("render_opportunity",[]) if any(z["cause"]==e["id"] for e in external)
                  and z["display"]==vtoken["display"] and z["current_display"]==z["display"]]
        seen=(accepted["verdict"]=="accept" and vstable and vtoken["shown"]=="A" and len(matching)==1
              and bounded_before(matching[0],vc["start"],probes))
        if seen:details["render_opportunity_id"]=matching[0]["id"]
        return result(item,"unattributed_effect" if seen else "rejected_effect",**details)
    own=[z for z in groups.get("render_opportunity",[]) if z["cause"]==effect["id"]
         and z["display"]==z["current_display"] and z["layout"]==z["current_layout"]]
    if len(own)==1:details["render_opportunity_id"]=own[0]["id"]
    if not (stable and vstable and len(own)==1 and bounded_before(own[0],vc["start"],probes)
            and vtoken["display"]==effect["display"] and vtoken["shown"]=="A"):
        return result(item,reason="strict capture/render cross-domain proof unavailable",**details)
    if accepted["verdict"]!="accept":return result(item,"unverified_effect",**details)
    return result(item,"verified_correct" if details["source_hit"] else "accidental_correct",**details)


def audit_trace(trace,item,p):
    if trace is None:return result(item,reason="missing planned row")
    try:return _audit(trace,item,p)
    except (Unknown,ValueError,KeyError,TypeError,IndexError,OverflowError) as exc:
        return result(item,reason=str(exc)[:160] or type(exc).__name__)


def audit_batch(batch,p):
    need(batch["schema"]==SCHEMA and batch["protocol_sha256"]==PROTOCOL_SHA,"batch contract")
    rows=index(batch["rows"],"run");planned=plan(p)
    need(list(rows)==[i["run"] for i in planned if i["run"] in rows],"unplanned/out-of-order row")
    scores=[audit_trace(rows.get(i["run"]),i,p) for i in planned]
    return {"schema":"openskydive.causal-headless-qualification-score.v1","planned":len(planned),"received":len(rows),
            "positive_denominator":sum(i["eligibility"]=="positive" for i in planned),
            "negative_stop_denominator":sum(i["eligibility"]=="negative_stop" for i in planned),
            "status_counts":dict(sorted(Counter(s["status"] for s in scores).items())),"rows":scores,
            "scope":"headless DOM qualification, not native desktop/model performance or physical timing"}



def audit_actual_run(batch,p,review_manifest,supervisor_receipt):
    """Formal provenance gate separate from the purely synthetic fixture scorer."""
    ex=batch.get("execution")
    receipt=supervisor_receipt
    need(type(ex) is dict and set(ex)=={"reviewed_commit","review_manifest_sha256","edge_sha256",
                                        "owned_job_membership_verified"}
         and review_manifest.get("schema")=="openskydive.c1-exact-review.v1"
         and ex["owned_job_membership_verified"] is True
         and ex["reviewed_commit"]==review_manifest.get("commit")
         and ex["review_manifest_sha256"]==digest(review_manifest)
         and ex["edge_sha256"]==review_manifest.get("edge_sha256"),"missing formal exact review/job membership")
    need(receipt["status"]=="clean_exit" and type(receipt["child_exit_code"]) is int and receipt["child_exit_code"]==0
         and receipt["forced_cleanup"] is False and receipt["owned_job_empty"] is True
         and type(receipt["owned_processes_remaining"]) is int and receipt["owned_processes_remaining"]==0
         and receipt["deadline_seconds"]==360 and receipt["cleanup_reserve_seconds"]==5,
         "supervisor did not certify normal owned cleanup")
    result=audit_batch(batch,p)
    result["formal_provenance"]={"reviewed_commit":ex["reviewed_commit"],"supervisor_clean_exit":True}
    return result


def main():
    import argparse,gzip
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--review-manifest",type=Path,required=True)
    parser.add_argument("--supervisor-receipt",type=Path,required=True)
    args=parser.parse_args()
    raw=args.input.read_bytes()
    if args.input.suffix==".gz":raw=gzip.decompress(raw)
    score=audit_actual_run(json.loads(raw),protocol(),json.loads(args.review_manifest.read_bytes()),
                           json.loads(args.supervisor_receipt.read_bytes()))
    print(json.dumps(score,sort_keys=True,allow_nan=False))


if __name__=="__main__":main()
