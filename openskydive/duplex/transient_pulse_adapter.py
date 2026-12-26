"""Convert an independently pinned, anonymous pulse exchange into a reported-only audit.

This is not a parser for unpublished pulse01/02 files. It never imputes times.
"""
import argparse
import hashlib
import itertools
import json
import re
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

from .transient_window_audit import _hex, _int, _need, _pairs, audit, digest


class UnknownEvidence(ValueError):
    """An essential timing/provenance field was not supplied."""


def required(value, field):
    if value is None:
        raise UnknownEvidence(field)
    return value


def shape(obj, names, scope):
    expected = set(names.split())
    if obj is None:
        raise UnknownEvidence(scope)
    _need(type(obj) is dict, f"{scope}: not an object")
    _need(not set(obj)-expected, f"{scope}: unexpected fields")
    if expected-set(obj):
        raise UnknownEvidence(scope + "." + ",".join(sorted(expected-set(obj))))


def pin(value, scope):
    return _hex(required(value, scope))


def stamp_ms(value, scope):
    value = required(value, scope)
    _need(type(value) is str and re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,12})?",value),
          f"{scope}: expected exact nonnegative decimal ms text")
    return Decimal(value)


def micros(stamp):
    # Floor, without binary float conversion; independently budget one extra us per stamp.
    with localcontext() as ctx:
        ctx.prec=40
        return _int(int(stamp*1000))


def decode(raw):
    def invalid(_):
        raise ValueError("non-finite JSON constant")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs, parse_constant=invalid)


def _row(row, readiness, sessions):
    shape(row, "pair arm origin_session_sha256 episode_sha256 window_index completeness_sha256 "
               "clock_sha256 windows captures readings", "row")
    session = pin(row["origin_session_sha256"], "origin_session_sha256")
    episode = pin(row["episode_sha256"], "episode_sha256")
    clock = pin(row["clock_sha256"], "row.clock_sha256")
    window_index = _int(required(row["window_index"], "window_index"))
    win=row["windows"]
    shape(win,"begin ack until end_kind clock_sha256","windows")
    _need(pin(win["clock_sha256"],"windows.clock_sha256")==clock,"cross-clock window")
    begin,ack,until = (stamp_ms(win[k],"windows."+k) for k in ("begin","ack","until"))
    _need(begin<=ack<until, "window reversed")
    end_kind=required(win["end_kind"],"windows.end_kind")
    _need(end_kind in ("next_mutation","observation_end"),"unknown right-boundary semantics")
    entries=sessions.setdefault(session,{"clock":clock,"windows":[],"captures":{},"reads":{},
                                          "capture_windows":{},"read_windows":{}})
    _need(entries["clock"]==clock, "origin session reused with another clock")
    _need(all(w[2]!=window_index for w in entries["windows"]), "duplicate session window")
    entries["windows"].append((begin,until,window_index,end_kind))
    captures = required(row["captures"],"captures")
    _need(type(captures) is list, "captures: not a list")
    by_source={}
    last_start=None
    last_source=-1
    for c in captures:
        shape(c,"source start end clock_sha256","captures[]")
        _need(pin(c["clock_sha256"],"captures.clock_sha256")==clock,"cross-clock capture")
        source=_int(required(c["source"],"captures.source"))
        start,end=(stamp_ms(c[k],"captures."+k) for k in ("start","end"))
        _need(source>last_source and start<=end and (last_start is None or last_start<=start),
              "duplicate/reversed source or capture")
        prior=entries["captures"].setdefault(source,(start,end))
        _need(prior==(start,end),"origin source identity rebound across windows")
        entries["capture_windows"].setdefault(source,set()).add(window_index)
        by_source[source]=(start,end)
        last_source,last_start=source,start
    readings=required(row["readings"],"readings")
    _need(type(readings) is list,"readings: not a list")
    observations=[]
    last_seq=-1
    for r in readings:
        shape(r,"seq source start end ready clock_sha256 observed_sha256 annotation_sha256","readings[]")
        _need(pin(r["clock_sha256"],"readings.clock_sha256")==clock,"cross-clock reading")
        seq,source=(_int(required(r[k],"readings."+k)) for k in ("seq","source"))
        _need(seq>last_seq,"duplicate/reversed reading sequence")
        if source not in by_source:
            raise UnknownEvidence("reading.source: original capture unavailable")
        last_seq=seq
        start,end=(stamp_ms(r[k],"readings."+k) for k in ("start","end"))
        ready=(end if readiness=="end_attested" else stamp_ms(r["ready"],"readings.ready"))
        if readiness=="end_attested" and r["ready"] is not None:
            _need(stamp_ms(r["ready"],"readings.ready")==end,"ready conflicts with attested end")
        src_start,src_end=by_source[source]
        _need(src_end<=start<=end<=ready,"reading precedes source completion or is reversed")
        observed=pin(r["observed_sha256"],"readings.observed_sha256")
        annotation=pin(r["annotation_sha256"],"readings.annotation_sha256")
        identity=(source,start,end,ready,observed,annotation)
        prior=entries["reads"].setdefault(seq,identity)
        _need(prior==identity,"origin reading identity rebound across windows")
        entries["read_windows"].setdefault(seq,set()).add(window_index)
        observations.append((src_start,source,seq,src_end,ready,observed,annotation))
    # Multiple readings of an original source are legitimate. Never substitute reading
    # timestamps for source times. v1 frame ordinal reflects stable sort, not native source ID.
    frames=[]
    joins=[]
    for ordinal,(start,source,seq,end,ready,observed,annotation) in enumerate(sorted(observations),1):
        frames.append({"seq":ordinal,"capture_start_us":micros(start),"capture_end_us":micros(end),
                       "ready_us":micros(ready),"observed_sha256":observed})
        joins.append({"ordinal":ordinal,"source":source,"reading_seq":seq,
                      "annotation_sha256":annotation})
    # v1's session field is the unique, externally pinned window/episode identity in
    # this adapter, not proof of independent sessions. Keep original clusters below.
    claim={"pair":required(row["pair"],"row.pair"),"arm":required(row["arm"],"row.arm"),
           "session_sha256":episode,"completeness_sha256":pin(row["completeness_sha256"],"completeness"),
           "command_us":micros(begin),"confirmed_us":micros(ack),
           "next_mutation_us":micros(until),"frames":frames}
    if claim["confirmed_us"]==claim["next_mutation_us"]:
        raise UnknownEvidence("window shorter than conversion granularity")
    mapping={"pair":row["pair"],"arm":row["arm"],"origin_session_sha256":session,
             "episode_sha256":episode,"window_index":window_index,"end_kind":end_kind,
             "captures":len(captures),"reads":len(readings),"joins":joins}
    return claim,mapping


def _verify_window_membership(session, eps):
    """Do not let known within-window evidence disappear into another row.

    Source acquisition and reading (start through usable ready, never source
    time) have separate immutable identities. They can be referenced again by
    a later window, but known evidence cannot be omitted from its owner. A
    boundary-crossing event may belong to any intersecting measured window;
    a gap/earlier event need not have a measured owner. Use a conservative
    two-stamp uncertainty margin, expressed in original exact decimal ms.
    """
    windows=session["windows"]

    def check(start,end,members,kind,margin):
        interior={w[2] for w in windows if w[0]+margin<start and end+margin<w[1]}
        if interior and not interior.issubset(members):
            raise UnknownEvidence(f"origin {kind}: missing measured owner window")
        possible={w[2] for w in windows if start<=w[1]+margin and w[0]-margin<=end}
        if possible and not possible.intersection(members):
            raise UnknownEvidence(f"origin {kind}: no plausible measured window membership")

    with localcontext() as ctx:
        ctx.prec=40
        margin=Decimal(2*eps)/1000
        for source,(start,end) in session["captures"].items():
            check(start,end,session["capture_windows"][source],"capture",margin)
        for seq,(_,start,_,ready,_,_) in session["reads"].items():
            check(start,ready,session["read_windows"][seq],"reading",margin)


def adapt(raw,*,contract_sha256=None,export_sha256=None):
    """Bad/edited evidence raises; missing evidence yields unknown without score."""
    try:
        observed_hash=hashlib.sha256(raw).hexdigest()
        _need(observed_hash==pin(export_sha256,"independent export pin"),"export bytes hash mismatch")
        data=decode(raw)
        shape(data,"schema contract audit_manifest completed stop","export")
        _need(data["schema"]=="openskydive.pulse-exchange.v1","unsupported format (not a raw pulse archive parser)")
        c=data["contract"]
        shape(c, "schema audit_manifest_sha256 producer_sha256 mapping_receipt_sha256 "
                 "clock_receipt_sha256 annotation_receipt_sha256 source_clock_error_us "
                 "timestamp_unit readiness", "contract")
        _need(digest(c)==pin(contract_sha256,"independent prerun contract pin"),"contract hash mismatch")
        _need(c["schema"]=="openskydive.pulse-exchange-contract.v1","contract schema")
        for k in ("producer_sha256","mapping_receipt_sha256","clock_receipt_sha256","annotation_receipt_sha256"):
            pin(c[k],"contract."+k)
        _need(required(c["timestamp_unit"],"contract.timestamp_unit")=="decimal_ms_text","timestamp unit")
        readiness=required(c["readiness"],"contract.readiness")
        _need(readiness in ("explicit","end_attested"),"unsupported readiness semantics")
        m=required(data["audit_manifest"],"audit_manifest")
        _need(type(m) is dict,"audit_manifest not an object")
        mhash=pin(c["audit_manifest_sha256"],"audit_manifest_sha256")
        _need(digest(m)==mhash,"audit manifest edited")
        uncertainty=_int(required(c["source_clock_error_us"],"source_clock_error_us"))
        eps=_int(required(m.get("timestamp_error_us"),"timestamp_error_us"))
        _need(eps>=uncertainty+1,"manifest must budget conversion uncertainty")
        rows=required(data["completed"],"completed")
        _need(type(rows) is list,"completed: not a list")
        sessions={}
        claims=[]
        joins=[]
        for row in rows:
            claim,mapping=_row(row,readiness,sessions)
            claims.append(claim)
            joins.append(mapping)
        for s in sessions.values():
            windows=sorted(s["windows"])
            starts=[v[0] for _,v in sorted(s["captures"].items())]
            _need(starts==sorted(starts),"origin capture source order reversed across windows")
            _need(all(left[1]<=right[0] for left,right in itertools.pairwise(windows)),
                  "overlapping stimulus windows in one origin session")
            _need(sum(w[3]=="observation_end" for w in windows)<=1
                  and all(w[3]!="observation_end" for w in windows[:-1]),
                  "terminal observation end before further windows")
            _verify_window_membership(s,eps)
        scored=audit({"manifest":m,"completed":claims,"stop":data["stop"]},mhash)
        counts=Counter(j["origin_session_sha256"] for j in joins)
        repeated=any(n>1 for n in counts.values())
        # Matched windows are descriptive, not independent observations.
        scored["descriptive_matched_pair_outcomes"]=scored.pop("matched_pair_outcomes")
        return {"status":"reported_only","export_sha256":observed_hash,"contract_sha256":contract_sha256,
                "original_sessions":len(counts),"correlated_window_reuse":repeated,
                "independent_trials_claimed":False,"source_joins":joins,"score":scored,
                "evidence_limit":"hash pins do not validate producer semantics, independent annotation, completeness, or clock claims"}
    except UnknownEvidence as exc:
        return {"status":"unknown","reason":str(exc),"score":None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("export",type=Path)
    p.add_argument("--contract-sha256")
    p.add_argument("--export-sha256")
    args=p.parse_args()
    try:
        report=adapt(args.export.read_bytes(),contract_sha256=args.contract_sha256,
                     export_sha256=args.export_sha256)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        p.exit(2,f"invalid exchange: {exc}\n")
    print(json.dumps(report,sort_keys=True,ensure_ascii=True,allow_nan=False))


if __name__=="__main__":
    main()
