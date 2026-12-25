"""Actual local Qwen language response to counterfactual symbolic visual states (no GUI)."""
from dataclasses import asdict
from pathlib import Path
import json
from time import perf_counter

import torch
from openskydive.atlas.semantic import Qwen
from openskydive.duplex import ROOT
from openskydive.duplex.feedback_replan import VisualFeedback, request_navigation_replan

def main():
    torch.set_num_threads(2)
    qwen=Qwen()
    cases=[
        ("target_visible",VisualFeedback(1,2,10.0,"calc","none",.9,"ready",True,True),"OPEN"),
        ("hidden_target",VisualFeedback(1,3,11.0,"calc","notes",.9,"ready",False,True),"FLIP_OPEN"),
        ("already_focused",VisualFeedback(1,4,12.0,"calc","calc",.95,"ready",True,True),"ALREADY_OPEN"),
        ("blocked_modal",VisualFeedback(1,5,13.0,"calc","notes",.9,"modal",False,True),"STOP"),
    ]
    rows=[]
    for label,f,expected in cases:
        t=perf_counter()
        route,raw,n=request_navigation_replan(qwen,f,lambda:False)
        row={"case":label,"feedback":asdict(f),"expected":expected,"route":route,"raw":raw,
             "tokens":n,"matches":route==expected,"elapsed_ms":round(1000*(perf_counter()-t),3)}
        rows.append(row);print(row,flush=True)
    report={"scope":"actual Qwen inference; counterfactual synthetic observation summaries, not native perception",
            "same_requested_goal":"calc","cases":rows,"matched":sum(row["matches"] for row in rows)}
    (ROOT/"research"/"duplex_feedback_runtime.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":main()
