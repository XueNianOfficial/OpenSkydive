"""Fixed stratified external subset: actual deployed Qwen language only, no input."""
import asyncio,json,random
from collections import defaultdict
from statistics import median
from time import perf_counter
import torch
from openskydive.atlas.semantic import Qwen
from openskydive.duplex import ROOT
from openskydive.duplex.fast_planner import FastSpeculativePlanner
from openskydive.duplex.runtime import Request
from openskydive.duplex.streams import LanguageStream,GoalBuffer
from tools.duplex_language_v2_holdout import as_typed

async def main():
    data=json.loads((ROOT/"research"/"duplex_language_v2_independent.json").read_text(encoding="utf8"))["rows"]
    rng=random.Random(151602)
    groups=defaultdict(list)
    for row in data:groups[row["stratum"]].append(row)
    selected=[]
    for key,rows in sorted(groups.items()):
        selected.extend(rng.sample(rows,10 if key=="unsupported OOD" else 3))
    torch.set_num_threads(2)
    student=FastSpeculativePlanner.load(device="cpu")
    assert student.threshold>1
    qwen=Qwen()
    lang=LanguageStream(qwen,student)
    results=[]
    for i,row in enumerate(selected,1):
        req=Request(i,row["prompt"]);buf=GoalBuffer(i)
        t=perf_counter()
        await lang.produce(req,buf)
        steps=as_typed(buf.items)
        exact=not steps if row["ood"] else (not req.error and steps==row["expected_typed_steps"])
        rec={"id":row["id"],"stratum":row["stratum"],"ood":row["ood"],"exact":exact,
             "unsupported_nonempty":bool(steps) and row["ood"],"route":req.planner_route,
             "duration_ms":round(1000*(perf_counter()-t),3),"error":req.error}
        results.append(rec);print(rec,flush=True)
    idr=[r for r in results if not r["ood"]];ood=[r for r in results if r["ood"]]
    report={"scope":"actual deployed frozen Qwen language only on pre-existing external frozen data; no actions",
            "selection":"3 uniform random tasks per ID stratum, 10 unsupported; seed151602; no tuning",
            "id_count":len(idr),"id_exact":sum(r["exact"] for r in idr),
            "ood_count":len(ood),"unsupported_nonempty":sum(r["unsupported_nonempty"] for r in ood),
            "p50_ms":median(r["duration_ms"] for r in results),"results":results}
    (ROOT/"research"/"duplex_external_runtime_subset.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in report.items() if k!="results"},flush=True)
if __name__=="__main__":asyncio.run(main())
