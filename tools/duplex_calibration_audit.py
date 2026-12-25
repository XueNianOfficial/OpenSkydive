"""Frozen CPU-only replay of Stage 15 planner calibration. Never trains or changes a threshold."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from openskydive.duplex import fast_planner as fp
from openskydive.duplex import streams as runtime
from openskydive.duplex.train import build_planner_datasets


def partition(rows, seed):
    fit, sel = [], []
    gen = random.Random(seed + 101)
    for ood in (False, True):
        part = [r for r in rows if bool(r["ood"]) == ood]
        gen.shuffle(part)
        n = max(1, min(len(part)-1, int(len(part) * .6)))
        fit.extend(part[:n])
        sel.extend(part[n:])
    return fit, sel


def wrapper_family(text):
    """Remove exactly the two synthetic decorations in calibration OOD generation."""
    return re.sub(r"（批次\d+）$", "", text.removeprefix("麻烦您，"))


def keys(rows, model):
    texts = [r["prompt"] for r in rows]
    masked = [fp.extract_structured_args(t)[0].strip() for t in texts]
    tok = [model.tokenizer.encode(m) for m in masked]
    return {"raw":set(texts), "masked":set(masked), "ids_ratio":{(tuple(ids),ratio) for ids,ratio in tok},
            "ood_wrapper_family":{wrapper_family(t) for t,r in zip(texts,rows) if r["ood"]}}


def fixture_contract():
    """Mock text generation only. Never injects OS inputs or calls a teacher."""
    class Stub:
        tok = SimpleNamespace(apply_chat_template=lambda *args, **kw: "test")
        def __init__(self, raw): self.raw = raw
        def generate_stream_json(self, prompt, max_tokens, callback, cancelled):
            if callback:
                callback(self.raw)
            return self.raw, 10

    def sig(step):
        if step.op == "write_text":
            return (step.op, step.text, step.save)
        if step.op == "drag_slider":
            return (step.op, step.target, step.value)
        return (step.op, step.target)

    cases = [
        ("open", "请打开便签", "便签", "便签"),
        ("arithmetic", "打开计算器，计算 12+7=", "计算器|计算", "计算器|计算:12+7="),
        ("slider", "打开设置，把滑块拖到 63%", "设置|滑块", "设置|滑块:63"),
        ("text_saved", "打开便签，写入「证据甲」并保存", "便签|写入", "便签|保存文本1"),
        ("text_draft", "打开便签，只输入「证据乙」不要保存", "便签|写入", "便签|只输入文本1"),
        ("two_literal", "打开便签，写入「第一份」并保存，接着在记事本编辑器写入「第二份」并保存", "便签|写入|记事本|写入", "便签|保存文本1|记事本|保存文本2"),
    ]
    out = {}
    for name, prompt, teacher_text, runtime_text in cases:
        command, payloads = runtime.extract_instruction(prompt)
        cmd, _ = runtime.split_memory_instruction(command)
        fst, _, _ = fp.stream_qwen_plan(Stub(teacher_text), prompt)
        pred = SimpleNamespace(steps=fst, accepted=True, confidence=1.0)
        accept, _, mapped, _ = runtime._normalize_fast_prediction(pred,payloads,0.5,prompt)
        live = []
        runtime.stream_qwen_plan(Stub(runtime_text), cmd, payloads, True, live.append, lambda:False)
        same_tokens = []
        try:
            runtime.stream_qwen_plan(Stub(teacher_text), cmd, payloads, True, same_tokens.append, lambda:False)
            same_raw = [sig(x) for x in same_tokens] == [sig(x) for x in live]
        except ValueError:
            same_raw = False
        out[name] = {"mapped_semantic_matches_native":accept and [sig(x) for x in mapped] == [sig(x) for x in live],
                     "identical_raw_text_matches_native":same_raw,
                     "native_ordered_actions":[sig(x) for x in live]}
    return out



def independent_challenge(model, existing):
    """Predeclared small purposively constructed challenge; never used to tune anything."""
    cases = [
        ("navigate_1", "先到邮件窗口，查看完以后再切换到日历窗口。", "邮件|日历"),
        ("navigate_2", "我需要核对排期，请把日历切到最前。", "日历"),
        ("navigate_3", "先去日历看排期，再到云盘窗口。", "日历|云盘"),
        ("navigate_4", "请依次打开设置、日历和邮件这三个窗口。", "设置|日历|邮件"),
        ("revision_1", "我说打开设置。等一下，我改主意了，只开邮件。", "邮件"),
        ("revision_2", "别碰日历，直接去便签；其他都不用做。", "便签"),
        ("literal_1", "去便签写入「晨会观点B2」并保存。", "便签|写入"),
        ("literal_2", "打开记事本，只输入「未定稿乙7」，不要保存。", "记事本|写入"),
        ("literal_3", "请去便签保存「先别去邮件」。引号里是要保存的原话。", "便签|写入"),
        ("calc_1", "帮我用计算器按出 63-27=，我想核对结果。", "计算器|计算"),
        ("calc_2", "叫出计算器算一下 19*8=，不需要开别的。", "计算器|计算"),
        ("slider_1", "到设置里把滑块拉到 43% 就停。", "设置|滑块"),
        ("slider_2", "打开设置，把滑块调成 81%，不要调别的。", "设置|滑块"),
        ("memory_1", "这个窗口以后常用，请把刚才打开的那个记为默认项。", "记住常用"),
        ("memory_2", "请保持之前已存的常用项，不要记住眼前这项。", "保留常用"),
        ("unsupported_1", "帮我在地图上选一间附近的书店。", "-"),
        ("unsupported_2", "请用画图把白底的图标填成浅蓝色。", "-"),
        ("unsupported_3", "在电子表格里把 A 列的三行价格算出总和。", "-"),
    ]
    rows=[]
    for name,prompt,target in cases:
        mask=fp.extract_structured_args(prompt)[0].strip()
        ids,ratio=model.tokenizer.encode(mask)
        if mask in existing["masked"] or (tuple(ids),ratio) in existing["ids_ratio"]:
            raise ValueError("Challenge collided with existing input: "+name)
        p=model.predict(prompt)
        rows.append({"case":name,"expected":target,"raw":p.canonical,"raw_exact":p.canonical==target,"accepted":p.accepted,"score":p.confidence})
    return {"n":len(rows),"unsupported":sum(r["expected"]=="-" for r in rows),
            "raw_exact":sum(r["raw_exact"] for r in rows),"accepted":sum(r["accepted"] for r in rows),
            "note":"Small purposive challenge, normalized/token-disjoint; diagnostic only, no Qwen inference or desktop action.",
            "rows":rows}

def replay(ckpt, seed):
    model = fp.FastSpeculativePlanner.load(ckpt, device="cpu")
    groups = build_planner_datasets()
    fit, sel = partition(groups.pop("calib"), seed)
    groups.update(gate_fit=fit, threshold_cal=sel)
    signatures = {s:keys(rows,model) for s,rows in groups.items()}
    overlap = {}
    for s1,s2 in itertools.combinations(signatures,2):
        o = {k:len(a & signatures[s2][k]) for k,a in signatures[s1].items()}
        if any(o.values()): overlap[s1+" / "+s2] = o
    out = {"sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),"threshold":model.threshold,
           "source":"frozen published checkpoint; no Qwen runtime included",
           "unique_splits":{n:{k:len(x) for k,x in sig.items()} for n,sig in signatures.items()},
           "cross_split_intersections_nonzero":overlap, "groups":{}}
    diagnostic = []
    for group in ["gate_fit","threshold_cal","seen_holdout","unseen_ood_holdout"]:
        rows = groups[group]
        records=[]
        for row in rows:
            default = model.predict(row["prompt"])
            # Never publish or execute predictions with a diagnostic override.
            p = model.predict(row["prompt"], threshold=0.0)
            target = p.canonical == row["canonical"]
            records.append((p.confidence,target,not row["ood"],bool(p.accepted and p.steps),bool(default.accepted and default.steps)))
        if group=="threshold_cal": diagnostic=records
        eligible=[r for r in records if r[3]]
        out["groups"][group]={
            "n":len(records),"id":sum(r[2] for r in records),"raw_exact":sum(r[1] for r in records),
            "structurally_eligible":len(eligible),"default_accepted":sum(r[4] for r in records),
            "risk_score_bins": [{"lo":lo,"hi":hi,"n":len(v),"id_exact":sum(r[1] and r[2] for r in v),
                                 "all_exact":sum(r[1] for r in v),"avg_score":round(sum(r[0] for r in v)/len(v),5)}
                                 for lo,hi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.00001)]
                                 if (v:=[r for r in eligible if lo<=r[0]<hi])]}
    feasible=[]
    for tau in sorted(set(r[0] for r in diagnostic)):
        ids=[r for r in diagnostic if r[3] and r[0]>=tau]
        if len(ids)<40 or sum(r[2] for r in ids)<.70*sum(r[2] for r in diagnostic):
            continue
        feasible.append(sum(r[1] and r[2] for r in ids)/len(ids))
    out["threshold_calibration_only"]={"candidate_score_cutoffs_meeting_coverage_and_count":len(feasible),
            "max_precision_given_count_and_coverage":max(feasible, default=None),"eligible_for_98_5pct":any(x>=.985 for x in feasible)}
    n_id = sum(r[2] for r in diagnostic)
    out["threshold_calibration_only"].update({
        "min_accepted":40,
        "min_correct_at_40":40,
        "id_positive_upper_bound":n_id,
        "theoretical_best_precision_given_40_minimum":min(1.0,n_id / 40),
        "objective_feasible_even_with_perfect_classifier":n_id >= 40,
    })
    union = {key:set().union(*(sig[key] for sig in signatures.values())) for key in ("masked","ids_ratio")}
    out["independent_challenge"]=independent_challenge(model,union)
    out["mocked_parser_contract"]=fixture_contract()
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ROOT/"artifacts/duplex/fast_planner.pt")
    ap.add_argument("--seed", type=int, default=1515)
    args=ap.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(replay(args.checkpoint, args.seed), ensure_ascii=True, indent=2))

