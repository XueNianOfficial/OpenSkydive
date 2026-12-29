"""Aggregate candidate results. All model choices are made before this module reads outcomes."""
from __future__ import annotations

from itertools import combinations
import numpy as np

from .margin import TIME, EVENTS, utility, targets


def by_choice(values, choice):
    s,h = np.indices(choice.shape)
    return values[s,h,choice]


def profile(success, ticks):
    default = success[...,0].astype(bool)
    prompt = success[...,1:].astype(float)
    completion = ticks[default]*50.
    p = float(default.mean())
    r = float(prompt.mean())
    t = float(ticks.mean())
    score = utility(default.astype(float),prompt.mean(-1),ticks).mean(1)
    return dict(normal_total=int(default.size), normal_correct=int(default.sum()),
                normal_success=p, normal_failed=int((~default).sum()),
                normal_ms_mean=float(completion.mean()) if completion.size else None,
                normal_ms_p95=float(np.percentile(completion,95,method="higher")) if completion.size else None,
                penalized_ms=t*50, edit_total=int(prompt.size), edit_correct=int(prompt.sum()),
                edit_success=r, utility=float(utility(p,r,t)),
                four_prefix_scene_normal=int(default.all(1).sum()),
                worst_edit_condition=float(prompt.mean(axis=(0,1)).min()),
                edit_by_intent={k:float(prompt[...,i*15:(i+1)*15].mean())
                                for i,k in enumerate(("first","second","hold","cancel"))},
                edit_by_delay={str(k):float(prompt[...,np.arange(60)%5==k-1].mean()) for k in range(1,6)}),score


def evaluate_one(data, choice):
    success = by_choice(data["success"],choice)
    duration = by_choice(data["duration"],choice)[...,0]
    result, score = profile(success,duration)
    result["choices"] = np.bincount(choice.ravel(),minlength=3).tolist()
    for key in ("wrong","early","late","stop_extra","old_effects","intact"):
        arr = by_choice(data[key],choice)
        result[key] = int(arr.sum())
    result["protected_violation"] = int(success.size-result["intact"])
    return result,score


def matched(summary):
    # Descriptive interpolation with held-set speeds, never used to choose a deployable arm.
    names = ("move","wait1","wait2")
    target = summary["learned"]["penalized_ms"]
    options = []
    for a,b in combinations(names,2):
        left,right=summary[a],summary[b]
        gap = right["penalized_ms"]-left["penalized_ms"]
        fractions=[0.,1.]
        if abs(gap)>1e-10:
            fractions.append(float(np.clip((target-left["penalized_ms"])/gap,0,1)))
        for w in fractions:
            mix = {k:left[k]*(1-w)+right[k]*w for k in
                   ("normal_success","edit_success","penalized_ms","utility")}
            mix.update(a=a,b=b,b_fraction=w,absolute_speed_gap=abs(mix["penalized_ms"]-target))
            options.append(mix)
    winner = min(options, key=lambda x:(round(x["absolute_speed_gap"],8),-x["utility"]))
    winner["learned_minus_mixed"] = summary["learned"]["utility"]-winner["utility"]
    return winner


def score(data, choices, when, later):
    outcomes = data["success"]
    assert outcomes.shape[1:]==(4,3,len(EVENTS))
    assert np.array_equal(outcomes[...,0]==1,data["duration"][...,0]<TIME)
    assert all(v.shape==outcomes.shape[:2] for v in choices.values())
    assert all(np.isin(v,[0,1,2]).all() for v in choices.values())
    expanded = dict(choices, prefix_oracle=targets(data).argmax(-1))
    methods, paired = {},{}
    for name,policy in expanded.items():
        methods[name],paired[name] = evaluate_one(data,policy)
    scenarios = len(outcomes)
    bootstrap = np.random.default_rng(731253).integers(0,scenarios,(2000,scenarios))
    contrasts = {}
    for other in ("move","wait1","wait2","lag","fixed","table","prefix_oracle"):
        delta = paired["learned"]-paired[other]
        contrasts[other] = dict(mean=float(delta.mean()),
            interval=np.percentile(delta[bootstrap].mean(axis=1),[2.5,97.5]).tolist(),
            win=int((delta>1e-10).sum()),equal=int((abs(delta)<=1e-10).sum()),
            worse=int((delta< -1e-10).sum()))
    best = max(("move","wait1","wait2"),key=lambda k:methods[k]["utility"])
    oracle,_ = profile(outcomes.max(axis=2),data["duration"][...,0].min(axis=2))
    assert oracle["utility"] + 1e-9 >= methods["prefix_oracle"]["utility"]
    assert methods["prefix_oracle"]["utility"]+1e-9 >= max(d["utility"] for d in methods.values())
    return dict(scenes=scenarios, methods=methods, paired=contrasts,
                matches=matched(methods), descriptive_best_constant=best,
                per_future_oracle=oracle, branches=int(outcomes.size),
                brier_edit=float(np.mean((later-outcomes[...,1:])**2)),
                normal_mae_ms=float(np.abs(when@np.arange(1,TIME+1)-data["duration"][...,0]).mean()*50),
                predecision_sent_moves=int(np.isin(data["sent"],[1,2]).sum()))
