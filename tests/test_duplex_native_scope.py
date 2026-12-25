"""Scoped native-model and incremental pilot contracts, headless CPU only."""
import asyncio
import json
from types import SimpleNamespace
import pytest

from openskydive.duplex import ActionCommand, ViewPrediction
from openskydive.duplex.model import DuplexVision
from openskydive.duplex import evaluate


def test_native_localization_checkpoint_supports_only_qualified_visible_operations():
    net=DuplexVision(device="cpu",use_cuda_graph=False)
    net.native_scope="owned_tk_localization_only"
    net.eligible_visual_targets={"app_calc","page_flip","slider_knob","slider_start","slider_end"}
    assert net.supports_native_command(ActionCommand("click","app_calc",(1,1)))
    assert not net.supports_native_command(ActionCommand("click","app_mail",(1,1)))
    assert net.supports_native_command(ActionCommand("flip_page","page_flip",(1,1)))
    assert net.supports_native_command(ActionCommand("drag","slider_knob",(1,1),end_xy=(2,2)))
    assert not net.supports_native_command(ActionCommand("click","calc_2",(1,1)))
    assert not net.supports_native_command(ActionCommand("type","notes_input",(1,1),text="dummy"))


def test_native_visual_verdict_does_not_use_random_causal_head():
    before=ViewPrediction({"app_calc":.9,"app_mail":.8},{})
    after=ViewPrediction({"app_calendar":.9,"app_notes":.9},{},
                         foreground_app="calc",foreground_probs={"calc":.9})
    assert DuplexVision._scoped_visual_verdict(before,after,"click","app_calc")[0]=="accept"
    assert DuplexVision._scoped_visual_verdict(before,after,"click","app_mail")[0]=="retry"
    assert DuplexVision._scoped_visual_verdict(before,after,"flip_page","page_flip")[0]=="accept"
    assert DuplexVision._scoped_visual_verdict(before,after,"click","calc_2")[0]=="retry"


def test_navigation_pilot_preserves_existing_benchmark_ids():
    assert len(evaluate.CASES)==30
    assert evaluate.case_by_index(30).visits==("calendar","mail")
    assert evaluate.parse_args(["--cases","30","32","--no-replay"]).cases==[30,32]


def test_incremental_pilot_preserves_completed_trial_and_aborted_attempt(monkeypatch,tmp_path):
    from openskydive.duplex import model,fast_planner,desktop_env
    from openskydive.atlas import semantic
    checkpoint=tmp_path/"candidate.pt";checkpoint.write_bytes(b"test-only")
    vision=SimpleNamespace(loaded_checkpoint=str(checkpoint),native_scope="owned_tk_localization_only",
                           eligible_visual_targets={"app_calc","app_mail"})
    monkeypatch.setattr(model.DuplexVision,"load",lambda *_:vision)
    monkeypatch.setattr(fast_planner.FastSpeculativePlanner,"load",lambda *_:SimpleNamespace(threshold=1.01))
    monkeypatch.setattr(semantic,"Qwen",lambda:SimpleNamespace(generate=lambda _:None))
    class Env:
        def __init__(self,**k):pass
        async def __aenter__(self):return self
        async def __aexit__(self,*args):return False
    monkeypatch.setattr(desktop_env,"RealDesktopEnv",Env)
    calls=[]
    async def run(env,qwen,vision,planner,i,mode_name,save_replay):
        calls.append((i,mode_name))
        if len(calls)>1:raise RuntimeError("simulated isolated abort")
        return dict(case=i,mode=mode_name,category="workflow",phrasing="standard",
                    success=True,strict=True,first_action_ms=10.,e2e_ms=20.,overlap_3way_ms=0.,
                    overlap_2way_ms=0.,obsolete_inputs=0,vision_frames=1,actions=[],opened=["calc"])
    monkeypatch.setattr(evaluate,"run_single_trial",run)
    out=tmp_path/"out.json"
    opts=evaluate.parse_args(["--cases","32","--modes","duplex_full","serial_ondemand",
                              "--no-replay","--output",str(out)])
    with pytest.raises(RuntimeError,match="simulated isolated abort"):asyncio.run(evaluate.main(opts))
    r=json.loads(out.read_text(encoding="utf8"))
    assert r["status"]=="aborted" and len(r["trials"])==1
    assert [a["status"] for a in r["attempts"]]==["completed","aborted"]
    assert r["checkpoint"]["filename"]=="candidate.pt"
