"""Measure actual deployed LanguageStream planning on disjoint synthetic intent groups.

This is language-only local inference (no screenshot, mouse, keyboard or GUI).
Teacher-plan benchmark uses a different grammar and is not substituted here.
"""
from __future__ import annotations
import asyncio
import json
from pathlib import Path
from time import perf_counter
from statistics import median
from itertools import islice

import torch
from openskydive.atlas.semantic import Qwen
from openskydive.duplex.fast_planner import FastSpeculativePlanner, PlanPrediction, extract_structured_args, parse_canonical_plan
from openskydive.duplex.runtime import Request
from openskydive.duplex.streams import GoalBuffer, LanguageStream, _normalize_fast_prediction, extract_instruction
from openskydive.duplex.train import build_planner_datasets


def typed_steps(steps):
    """Compare bound operation semantics, resolving implicit editor via prior open."""
    rows=[]; editor=""
    for s in steps:
        if s.op == "open":
            editor={"notes":"notes_input","notepad":"notepad_editor"}.get(s.target,editor)
        target=(s.target or editor) if s.op=="write_text" else s.target
        # Memorize/keep is handled by the separate memory write gate; compare requested
        # operation and the original utterance, not the learned retain probability.
        rows.append((s.op,target,s.text if s.op in ("write_text","hotkey") else "",
                     s.value if s.op=="drag_slider" else None,s.save if s.op=="write_text" else None))
    return rows


async def main():
    torch.set_num_threads(2)
    qwen=Qwen()
    planner=FastSpeculativePlanner.load(device="cpu")
    if planner.threshold <= 1:
        raise RuntimeError("This experiment expects disabled speculation")
    lang=LanguageStream(qwen,planner)
    splits=build_planner_datasets()
    counts={}
    for name in ("seen_holdout","unseen_ood_holdout"):
        report=[]
        for i,row in enumerate(splits[name],1):
            prompt=row["prompt"]
            raw=row["canonical"]
            unsupported=raw=="-"
            if unsupported:
                expected=[]
            else:
                try:
                    canonical=parse_canonical_plan(raw,extract_structured_args(prompt)[1])
                    _,payloads=extract_instruction(prompt)
                    ok,_,steps,_=_normalize_fast_prediction(PlanPrediction(prompt,canonical,raw,1.0,True,False),
                                                              payloads,0.0,prompt)
                    if not ok:
                        report.append({"index":i,"expected_parse_failed":True})
                        continue
                    expected=typed_steps(steps)
                except ValueError:
                    report.append({"index":i,"expected_parse_failed":True})
                    continue
            req=Request(i,prompt)
            buf=GoalBuffer(i)
            t=perf_counter()
            await lang.produce(req,buf)
            elapsed=1000*(perf_counter()-t)
            actual=typed_steps(buf.items)
            correct=(not actual) if unsupported else (not req.error and actual==expected)
            report.append({"index":i,"unsupported":unsupported,"correct":correct,
                           "route":req.planner_route,"duration_ms":round(elapsed,3),
                           "expected":expected,"actual":actual,"error":req.error})
        measured=[r for r in report if "correct" in r]
        times=sorted(r["duration_ms"] for r in measured)
        counts[name]={"count":len(report),"measured":len(measured),
                      "expected_parse_failure":len(report)-len(measured),
                      "correct":sum(r["correct"] for r in measured),
                      "accuracy":sum(r["correct"] for r in measured)/max(1,len(measured)),
                      "p50_ms":median(times) if times else None,
                      "p95_ms":times[min(len(times)-1,int(.95*len(times)))] if times else None,
                      "rows":report}
        print(name,{k:v for k,v in counts[name].items() if k!="rows"},flush=True)
    from openskydive.duplex import ROOT
    out=ROOT/"research"/"duplex_runtime_language.json"
    out.write_text(json.dumps({"scope":"language-only actual runtime grammar, student disabled",
                                "checkpoint_threshold":planner.threshold,"splits":counts},
                               ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(out,flush=True)

if __name__=="__main__":
    asyncio.run(main())
