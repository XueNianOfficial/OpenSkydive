"""Actual paired local-Qwen language experiment on newly frozen grouped fixtures.

Compares legacy streaming, source-bound V3 ledger alone, and ledger + explicit
complete-transport envelope. No native executor, screenshots or training.
"""
import argparse,asyncio,hashlib,json,random
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from openskydive.atlas.semantic import Qwen
from openskydive.duplex import ROOT
from openskydive.duplex.fast_planner import FastSpeculativePlanner
from openskydive.duplex.runtime import Request
from openskydive.duplex.streams import GoalBuffer,LanguageStream
from openskydive.duplex.v3_language_route import decode_complete_v3,decode_symbolic_v3
from tools.duplex_language_v2_holdout import as_typed

MODES=("legacy_stream","v3_ledger","v3_complete")

def summarize(rows):
    out={}
    for mode in MODES:
        subset=[r for r in rows if r["mode"]==mode]
        ready=[r for r in subset if r["expected_status"]=="ready"]
        negative=[r for r in subset if r["expected_status"]!="ready"]
        release=[r["release_ms"] for r in subset if r["release_ms"] is not None]
        lat=[r["elapsed_ms"] for r in subset]
        accepted=[r for r in ready if r["nonempty"]]
        out[mode]={"count":len(subset),"ready_count":len(ready),
                   "exact_ready":sum(r["exact"] for r in ready),
                   "ready_accuracy":sum(r["exact"] for r in ready)/max(1,len(ready)),
                   "emitted_ready":len(accepted),"exact_among_emitted_ready":sum(r["exact"] for r in accepted),
                   "negative_count":len(negative),"negative_nonempty":sum(r["nonempty"] for r in negative),
                   "runtime_compatible_ready":sum(r["runtime_compatible"] and r["nonempty"] for r in ready),
                   "statuses":{k:sum(r["status"]==k for r in subset) for k in sorted(set(r["status"] for r in subset))},
                   "wall_p50_ms":median(lat) if lat else None,"wall_p95_ms":float(np.percentile(lat,95)) if lat else None,
                   "time_to_plan_release_p50_ms":median(release) if release else None,
                   "time_to_plan_release_p95_ms":float(np.percentile(release,95)) if release else None}
    return out

def load_rows(path,split):
    data=json.loads(path.read_text(encoding="utf8"))
    if isinstance(data,list):rows=data
    elif "rows" in data:rows=[r for r in data["rows"] if r.get("split",split)==split]
    else:rows=data[split]
    if not rows:raise ValueError("No rows in requested frozen split")
    return rows

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixture",type=Path,required=True)
    parser.add_argument("--split",required=True)
    parser.add_argument("--output",type=Path,required=True)
    opts=parser.parse_args()
    if opts.output.exists():
        raise FileExistsError("Refuse to overwrite an existing language experiment")
    rows=load_rows(opts.fixture,opts.split)
    torch.set_num_threads(2)
    student=FastSpeculativePlanner.load(device="cpu")
    assert student.threshold>1
    qwen=Qwen();legacy=LanguageStream(qwen,student)
    qwen.generate(["\u6253\u5f00\u8ba1\u7b97\u5668"])
    results=[];rng=random.Random(151604)
    for i,row in enumerate(rows,1):
        expected=row.get("expected_typed_steps",row.get("typed_steps",[]))
        expected=[list(s) for s in expected]
        status=row.get("expected_status",row.get("status","abstain" if row.get("ood") else "ready"))
        if status in ("valid","plan"):status="ready"
        if status in ("unsupported","ambiguous","invalid"):status="abstain"
        modes=list(MODES);rng.shuffle(modes)
        for mode in modes:
            t=perf_counter();release=None;error="";compatible=True
            if mode=="legacy_stream":
                req=Request(i,row["prompt"]);buf=GoalBuffer(i)
                await legacy.produce(req,buf)
                actual=as_typed(buf.items)
                raw=req.raw;error=req.error;nt=req.tokens
                state="ready" if actual and not error else "invalid" if error else (
                    "stop" if req.planner_route=="hard_stop" else "abstain")
                if req.first_prefix:release=1000*(req.first_prefix-t)
            else:
                decoder=decode_symbolic_v3 if mode=="v3_ledger" else decode_complete_v3
                result=decoder(qwen,row["prompt"],lambda:False)
                actual=[list(x) for x in result.steps];state=result.status
                raw=result.raw;nt=result.tokens;error=result.reason if state=="invalid" else ""
                compatible=result.runtime_compatible
                if actual:release=1000*(perf_counter()-t)
            elapsed=1000*(perf_counter()-t)
            exact=(state=="ready" and actual==expected) if status=="ready" else (
                state=="stop" and not actual if status=="stop" else not actual)
            rec={"id":row.get("id",i),"group_id":row.get("group_id",row.get("family_id","")),
                 "stratum":row.get("stratum",""),"mode":mode,"expected_status":status,"status":state,
                 "exact":exact,"nonempty":bool(actual),"runtime_compatible":compatible,
                 "elapsed_ms":round(elapsed,3),"release_ms":round(release,3) if release is not None else None,
                 "tokens":nt,"error":error,"expected":expected,"actual":actual,"raw":raw}
            results.append(rec)
        print("row",i,"of",len(rows),[(x["mode"],x["exact"],x["status"]) for x in results[-3:]],flush=True)
    result={"scope":"actual local Qwen language output only; no native actions or user input",
            "fixture_filename":opts.fixture.name,"fixture_sha256":hashlib.sha256(opts.fixture.read_bytes()).hexdigest(),
            "split":opts.split,"task_count":len(rows),"paired_order_seed":151604,
            "time_scope":"language result availability; legacy first prefix vs V3 complete typed plan, no physical input",
            "route_sha256":hashlib.sha256((ROOT/"openskydive/duplex/v3_language_route.py").read_bytes()).hexdigest(),
            "ledger_sha256":hashlib.sha256((ROOT/"openskydive/duplex/plan_ir_v3.py").read_bytes()).hexdigest(),
            "summary":summarize(results),"results":results}
    opts.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result["summary"],indent=2),flush=True)
if __name__=="__main__":asyncio.run(main())
