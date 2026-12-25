"""Deterministic counterfactual V3 prefetch timing. Not a desktop/model benchmark.

Assumed work durations, source events and prefix arrival times only. The 738ms
release anchor is a scenario choice based on the previous language-only V3
median; no actual V3 prefix arrival or postcommit resolver cost was measured.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from openskydive.duplex.plan_ir_v3 import build_slot_ledger
from openskydive.duplex.plan_prep_v3 import PrefixPreparation,VisualSnapshot,VisualTarget

RELEASE=.738
GUARD=.005
TARGET=VisualTarget("app_notes",(300.,180.),.93)
PREFIX="PLAN\nOPEN:NOTES|"
FULL="PLAN\nOPEN:NOTES|WRITE:L1\nEND"
LEDGER=build_slot_ledger("打开便签保存「只读模拟样例Q7」")


def view(source: float,available: float,seq: int,*,generation: int=1,
         frame: float|None=None,source_seq: int|None=None,state="ready",targets=(TARGET,)):
    return VisualSnapshot(generation,seq,source if frame is None else frame,
        seq if source_seq is None else source_seq,source,available,state,targets)


@dataclass(frozen=True)
class Scenario:
    name: str
    prefix_at: float
    lookup_cost_ms: float
    observations: tuple[tuple[float,VisualSnapshot],...]
    final_raw: str=FULL
    transport: bool=True
    cancelled: bool=False
    boundary_at_commit: float=0.0
    expected_full_ready: bool=True
    max_source_age_s: float=.25


def simulate(c: Scenario)->dict:
    prep=PrefixPreparation(LEDGER,1,max_age_s=c.max_source_age_s)
    timeline=[]
    lookup=prep.observe(PREFIX,current_epoch=1,at=c.prefix_at)
    assert lookup is not None
    candidates=[]
    before=[(t,v) for t,v in c.observations if t<=c.prefix_at]
    if before:
        t,v=before[-1]
        candidates.append((c.prefix_at+c.lookup_cost_ms/1000,v))
    for t,v in c.observations:
        if c.prefix_at<t<RELEASE:
            candidates.append((t+c.lookup_cost_ms/1000,v))
    for ready,v in sorted(candidates,key=lambda x:x[0]):
        if ready>RELEASE:
            continue  # optional prep cannot extend the commit or block fallback
        available=[other for u,other in c.observations if u<=ready]
        current=available[-1]
        kept=prep.record(lookup,v,current_epoch=1,current_generation=current.generation,
            boundary=0.,now=ready)
        timeline.append({"ready_ms":round(1000*ready,3),"source_seq":v.source_seq,
                         "generation":v.generation,"stored":kept})
    committed=prep.finish(c.final_raw,current_epoch=1,transport_complete=c.transport,
                          cancelled=c.cancelled,at=RELEASE)
    latest=[v for t,v in c.observations if t<=RELEASE][-1]
    hint=prep.claim(latest,current_epoch=1,current_generation=latest.generation,
                    boundary=c.boundary_at_commit,now=RELEASE,cancelled=c.cancelled)
    hit=hint is not None
    # This represents only post-gate *lookup readiness*. Guard remains in both
    # paths. There is no action dispatch in the experiment.
    baseline=(RELEASE+GUARD+c.lookup_cost_ms/1000)*1000 if c.expected_full_ready else None
    prepared=(RELEASE+GUARD+(0.0 if hit else c.lookup_cost_ms/1000))*1000 if c.expected_full_ready else None
    return {
        "case":c.name,"prefix_at_ms":round(c.prefix_at*1000,3),
        "release_ms":RELEASE*1000,"assumed_lookup_ms":c.lookup_cost_ms,
        "lookup_attempts":len(candidates),
        "attempts_completed_before_gate":len(timeline),
        "prep_work_budget_ms_if_all_started":len(candidates)*c.lookup_cost_ms,
        "complete_gate_ready_with_target":committed,"advisory_hit":hit,
        "advisory_source_age_ms":round(1000*(RELEASE-hint.source_start),3) if hit else None,
        "baseline_hypothetical_readiness_ms":round(baseline,3) if baseline is not None else None,
        "prep_hypothetical_readiness_ms":round(prepared,3) if prepared is not None else None,
        "hypothetical_savings_ms":round(baseline-prepared,3) if baseline is not None else None,
        "timeline":timeline,
    }


def all_scenarios():
    stable=((.62,view(.60,.62,4)),)
    cached=stable+((.71,view(.60,.71,5,frame=.70,source_seq=4)),)
    newer=stable+((.725,view(.71,.725,5)),)
    refreshed=stable+((.69,view(.67,.69,5)),)
    new_generation=stable+((.731,view(.72,.731,5,generation=2)),)
    old=((.42,view(.40,.42,2)),(.72,view(.40,.72,4,frame=.71,source_seq=2)))
    hidden=stable+((.731,view(.72,.731,5,targets=())),)
    for cost in (1.,5.,20.,80.):
        yield Scenario(f"stable_cost_{cost:g}ms",.18,cost,stable)
    yield Scenario("fresh_cached_frame_same_encoder",.18,20.,cached)
    yield Scenario("new_encoded_source_before_gate_no_finished_lookup",.18,20.,newer)
    yield Scenario("new_encoded_source_refreshed_in_time",.18,20.,refreshed)
    yield Scenario("new_generation_before_gate",.18,20.,new_generation)
    yield Scenario("previous_writer_boundary_advanced",.18,20.,stable,boundary_at_commit=.65)
    yield Scenario("new_screenshot_but_old_encoder_source",.18,20.,old)
    yield Scenario("target_disappeared",.18,20.,hidden)
    yield Scenario("late_symbolic_prefix_cannot_finish_lookup",.720,40.,stable)
    yield Scenario("malformed_suffix_no_action",.18,20.,stable,
                   final_raw=FULL+"\nCLICK:modal_confirm",expected_full_ready=False)
    yield Scenario("cancelled_epoch_no_action",.18,20.,stable,
                   cancelled=True,expected_full_ready=False)
    yield Scenario("truncated_transport_no_action",.18,20.,stable,
                   transport=False,expected_full_ready=False)


def report():
    rows=[simulate(c) for c in all_scenarios()]
    valid=[r for r in rows if r["baseline_hypothetical_readiness_ms"] is not None]
    return {
        "scope":"Pure deterministic CPU fake timeline; no model inference, capture, GUI input, or real resolver benchmark.",
        "assumptions":{
            "release_anchor_ms":738,"release_is_not_accelerated":True,
            "required_guard_ms_hypothetical":5,"lookup_cost_scenarios_ms":[1,5,20,40,80],
            "source_age_cap_ms":250,
            "warning":"Artificial scenarios not an empirical distribution. Real runtime's simple coordinate lookup may be much faster; extra prep competes for CPU and may be a net loss. No claim of desktop speed-up.",
        },
        "valid_scenarios":len(valid),
        "hit_scenarios":sum(r["advisory_hit"] for r in valid),
        "nonready_scenarios":len(rows)-len(valid),
        "nonready_advisory_hits":sum(r["advisory_hit"] for r in rows if r not in valid),
        "cases":rows,
    }


if __name__=="__main__":
    print(json.dumps(report(),ensure_ascii=True,indent=2))
