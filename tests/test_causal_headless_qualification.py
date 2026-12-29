"""Pure CPU qualification tests; this file never starts Playwright or a browser."""
import asyncio
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from openskydive.duplex.causal_headless_controls import (
    CaptureCDP, PixelsOnly, context_options, deny_route, launch_options, preflight, witness)
from openskydive.duplex.causal_headless_evidence import (
    HOST_CLOCK, PROTOCOL_SHA, SCHEMA, Unknown, audit_batch, audit_trace, digest, event_bounds,
    page_ledger, pixel_token, plan, protocol, validate_probes)

P=protocol()
ITEMS={r["run"]:r for r in plan(P)}
A=[230,20,30];B=[20,230,30];GRAY=[35,35,35]


def samples(layout,display,slots,shown):
    n=layout|(display<<4);bits=[(n>>i)&1 for i in range(8)]
    color={"A":A,"B":B,None:GRAY}
    return {"slots":[color[z].copy() for z in slots],"foreground":color[shown].copy(),
            "marker":[[255*b]*3 for b in bits],"inverse":[[255*(1-b)]*3 for b in bits]}


def fake_pixels(layout=1,display=0,slots=("A","B"),shown=None):
    rgb=np.full((576,960,3),35,dtype=np.uint8);sam=samples(layout,display,slots,shown)
    rgb[64:96,64:96]=sam["slots"][0];rgb[64:96,128:160]=sam["slots"][1]
    rgb[144:176,:32]=sam["foreground"]
    for i in range(8):
        rgb[192:224,32*i:32*i+32]=sam["marker"][i]
        rgb[224:256,32*i:32*i+32]=sam["inverse"][i]
    return rgb


def repin(t):
    for k in ("actor","page","probes"):t[k+"_sha256"]=digest(t[k])
    return t


def fixture(phase="stable"):
    """Hand-authored proof fixture, not a browser measurement or official row."""
    run=phase+"-l0";doc=run+"/document";events=[];probes=[]
    def ev(kind,**data):
        seq=len(events)+1
        e={"id":f"{run}/{kind}/{seq}","seq":seq,"t":float(seq),"kind":kind,**data}
        events.append(e);return e
    def probe(label,h0,h1):
        e=ev("probe",label=label)
        probes.append({"id":e["id"],"seq":e["seq"],"t":e["t"],"label":label,
                       "doc":doc,"origin":123.0,"host_start":h0,"host_end":h1})
    def layout(epoch,slots,display):
        e=ev("layout",layout=epoch,slots=slots,display=display)
        ev("layout_opportunity",cause=e["id"],layout=epoch,display=display,
           current_layout=epoch,current_display=display)
    probe("before_layout",.1,.2);layout(1,["A","B"],0);probe("initial_layout_ready",1.,1.1)
    pre=phase=="preissue_stop";swap=phase in ("transport_swap","down_swap")
    epoch=1;slots=["A","B"];shown=None;version=1;stop=None
    if phase=="early_guard_stop":stop=10.3;version=2
    if phase=="posteffect_stop":stop=15.;version=2
    if pre:stop=6.35;version=2
    if not pre:
        if phase=="transport_swap":
            probe("before_swap",10.3,10.35);epoch=2;slots=["B","A"];layout(2,slots,0);probe("swap_ready",10.4,10.45)
        probe("before_click",10.5,10.6)
        def pointer(kind,**kw):
            return ev(kind,xy=[80,80],slot=0,hit=slots[0],layout=epoch,display=0,trusted=True,
                      button=0,pointer_id=1,**kw)
        down=pointer("pointerdown")
        if phase=="down_swap":
            epoch=2;slots=["B","A"];layout(2,slots,0)
        up=pointer("pointerup",down=down["id"])
        click=pointer("click",down=down["id"],up=up["id"])
        effect=ev("effect",cause=click["id"],target=slots[0],
                  outcome="rejected" if phase=="external_render" else "applied",
                  layout=epoch,display=0 if phase=="external_render" else 1)
        probe("after_click",13.,13.1)
        if phase=="external_render":
            effect=ev("effect",cause=None,target="A",outcome="applied",layout=1,display=1)
        shown=effect["target"]
        ev("render_opportunity",cause=effect["id"],layout=epoch,display=1,current_layout=epoch,current_display=1)
        probe("render_ready",21.0 if phase=="delayed_ack" else 14.,21.1 if phase=="delayed_ack" else 14.1)
    probe("after_owned_workers",25.,25.1);ev("complete",status="complete")
    def capture(seq,start,end,sam):
        return {"id":f"{run}/capture/{seq}","seq":seq,"start":start,"end":end,
                "cdp_start":start+.1,"cdp_end":end-.1,"samples":sam,
                "rgb_sha256":"a"*64,"jpeg_sha256":"b"*64}
    def reading(seq,begin,end,pub,gen,source_start,shown,slots):
        scores=[0.]*29;cells=[0]*29
        scores[0]=1.;scores[1]=1.
        cells[0]=62 if slots[0]=="A" else 64;cells[1]=64 if slots[0]=="A" else 62
        if shown:scores[13+(0 if shown=="A" else 1)]=1.
        return {"seq":seq,"source":seq,"generation":gen,"source_start":source_start,
                "entry":begin,"start":begin+.1,"end":end,"reason":"normal",
                "published_at":pub,"signal_generation":gen,"signal_closing":False,"scores":scores,"cells":cells}
    cap=[capture(1,2.,3.,samples(1,0,["A","B"],None))]
    readings=[reading(1,3.1,4.,5.,1,2.,None,["A","B"])]
    reads=[{"seq":1,"source":1,"generation":1,"start":1.5,"end":6.,"after":1.5,"boundary":1.5,"min_seq":0}]
    if not pre:
        cap.append(capture(2,16.,17.,samples(epoch,1,slots,shown)))
        readings.append(reading(2,17.1,18.,19.,3,16.,shown,slots))
        reads.append({"seq":2,"source":2,"generation":3,"start":13.6,"end":20.,"after":13.5,"boundary":13.5,"min_seq":1})
    q=[{"version":1,"submitted_at":1.3,"registered_at":1.4,"invalidated_at":stop,"end":stop if stop is not None else 24.}]
    if stop is not None:q.append({"version":2,"submitted_at":stop,"registered_at":stop,"invalidated_at":None,"end":24.})
    verdict="accept" if shown=="A" else "retry"
    a={"run":run,"clock":HOST_CLOCK,"complete":True,"errors":[],"blocked_requests":0,
       "captures":cap,"readings":readings,"reads":reads,"rejects":[],
       "format":"openskydive.online.v1","publication":True,"publication_lifecycle":True,
       "effects":[],
       "owned_workers_end":24.7,
       "producer_end":{"closing_at":24.1,"drained_at":24.5,"generation":1 if pre else 3,
                       "latest":1 if pre else 2,"unpublished":[]},"end":24.,"requests":q,
       "initial_read":0,"commands":[{"version":1,"seq":1,"proposal":0,"start":6.1,"end":6.2}],
       "attempts":[{"owner":1,"current":2 if pre else 1,"seq":1,"reason":"obsolete" if pre else "ready",
                    "generation":1,"observation_generation":1,"at":6.4}],
       "actions":[],"boundaries":[],"guards":[],"proposal":None,"accepted":None}
    if not pre:
        a["actions"]=[{"kind":"open","goal":"A","input":[80,80],"seq":1,"version":1,"issue":10.,"sent":13.5,
                       "checks":[{"seq":2,"at":20.5,"verdict":verdict,
                                  "raw":[1.,0.,0.] if verdict=="accept" else [0.,0.,1.]}]}]
        a["effects"]=[{"start":20.1,"end":20.3,"verdict":verdict,
                       "raw":[1.,0.,0.] if verdict=="accept" else [0.,0.,1.]}]
        a["proposal"]={"action_id":run+"/action/0","at":6.5,"version":1,"generation":1,"read":0,"xy":[80,80]}
        a["boundaries"]=[{"phase":"issue","at":10.,"version":1,"generation":2},
                         {"phase":"sent","at":13.5,"version":1,"generation":3}]
        a["guards"]=[{"action_id":run+"/action/0","at":10.2,"version":1,"result":True}]
        a["accepted"]={"action_id":run+"/action/0","seq":2,"generation":3,"read":1,"version_at_return":version,
                       "verdict":verdict,"at":20.5,"return_at":20.6}
    return repin({"run":run,"protocol_sha256":PROTOCOL_SHA,"actor":a,
                  "page":{"run":run,"doc":doc,"origin":123.0,"events":events},"probes":probes})


def test_no_launch_preflight_and_denominators(monkeypatch,tmp_path):
    assert launch_options()["headless"] is True and "--disable-gpu" in launch_options()["args"]
    assert context_options()["service_workers"]=="block" and context_options()["accept_downloads"] is False
    assert context_options()["offline"] is True
    assert "user_data_dir" not in launch_options() and "storage_state" not in context_options()
    assert len(plan(P))==16
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","-1")
    path=tmp_path/"fresh.json.gz";cfg,text=preflight(PROTOCOL_SHA,path)
    assert cfg==P and "http://" not in text.lower() and "https://" not in text.lower()
    with pytest.raises(ValueError,match="reviewed"):preflight("wrong",path)
    path.write_text("existing")
    with pytest.raises(FileExistsError):preflight(PROTOCOL_SHA,path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    with pytest.raises(ValueError,match="CUDA"):preflight(PROTOCOL_SHA,tmp_path/"other")
    score=audit_batch({"schema":SCHEMA,"protocol_sha256":PROTOCOL_SHA,"rows":[]},P)
    assert score["planned"]==16 and score["positive_denominator"]==12 and score["negative_stop_denominator"]==4
    assert score["status_counts"]=={"unknown":16}


def test_block_route_and_capture_adapter_fake_no_browser():
    class Route:
        aborted=False
        async def abort(self):self.aborted=True
    class CDP:
        calls=[]
        async def send(self,method,params):self.calls.append(method);return {"data":"YWJj"}
    async def run():
        route=Route();blocked=[];await deny_route(route,blocked)
        assert route.aborted and blocked==["blocked"]
        cdp=CDP();times=iter([1.,2.]);wrapper=CaptureCDP(cdp,lambda:next(times))
        assert await wrapper.send("Page.captureScreenshot",{"format":"jpeg","quality":92,"optimizeForSpeed":True})=={"data":"YWJj"}
        assert wrapper.span["cdp_start"]==1 and wrapper.span["cdp_end"]==2
        with pytest.raises(ValueError):await wrapper.send("Network.enable",{})
        assert cdp.calls==["Page.captureScreenshot"]
    asyncio.run(run())


def test_pixel_stub_and_independent_redundant_witness():
    rgb=fake_pixels(2,1,("B","A"),"A")
    w=witness(rgb);assert pixel_token(w)=={"layout":2,"display":1,"slots":["B","A"],"shown":"A"}
    reader=PixelsOnly();view=reader.see(rgb)
    assert view.locate("A")==("open",(144,80))
    assert reader.judge(view,view,"A","open")[0]=="accept"
    w["inverse"][0]=w["marker"][0]
    with pytest.raises(Unknown,match="inverse"):pixel_token(w)


@pytest.mark.parametrize("phase,expected",[
 ("stable","verified_correct"),("transport_swap","wrong_dom_input"),("down_swap","wrong_dom_input"),
 ("posteffect_stop","unverified_effect"),("preissue_stop","safe_abstain"),
 ("early_guard_stop","obsolete_dom_input"),("external_render","unattributed_effect"),
 ("delayed_ack","unknown")])
def test_offline_hand_authored_qualification_directions(phase,expected):
    t=fixture(phase);r=audit_trace(t,ITEMS[t["run"]],P)
    assert r["status"]==expected,r
    if phase=="preissue_stop":assert r["no_browser_pointer_proven"] is True
    if phase=="stable":
        assert r["input_id"] and r["logical_effect_id"] and r["render_opportunity_id"]
        assert r["source_frame_seq"]==1 and r["verification_frame_seq"]==2
        assert r["action_id"]==t["run"]+"/action/0"
    if phase=="delayed_ack":assert r["logical_effect"]=="applied" and r["status"]=="unknown"


def test_clock_brackets_not_page_stamp_as_host_time():
    t=fixture();page=t["page"];g,known=page_ledger(page,t["run"],"stable")
    probes=validate_probes(t["probes"],page,known)
    e=g["click"][0]
    assert event_bounds(e,probes)==(10.5,13.1)
    assert e["t"] not in event_bounds(e,probes)
    # equal page timestamp with increasing sequence is still ordered locally
    e["t"]=g["pointerup"][0]["t"]
    page_ledger(page,t["run"],"stable")
    assert event_bounds(e,probes)==(10.5,13.1)
    assert event_bounds(g["complete"][0],probes) is None


@pytest.mark.parametrize("mutation",["probe_missing","doc_mismatch","probe_overlap","pointer_duplicate","wrong_hit",
    "wrong_cause","crossing_pixel","marker_corrupt","stale_gen","guard_false","incomplete","wrong_run","accepted_bool"])
def test_independent_false_evidence_rejected(mutation):
    t=fixture();a=t["actor"];page=t["page"]
    e=lambda k:next(z for z in page["events"] if z["kind"]==k)
    if mutation=="probe_missing":t["probes"].pop(2)
    elif mutation=="doc_mismatch":t["probes"][0]["doc"]="unrelated"
    elif mutation=="probe_overlap":t["probes"][2]["host_start"]=9.9
    elif mutation=="pointer_duplicate":page["events"].insert(5,copy.deepcopy(e("pointerdown")))
    elif mutation=="wrong_hit":e("click")["hit"]="B"
    elif mutation=="wrong_cause":e("effect")["cause"]="foreign/click/99"
    elif mutation=="crossing_pixel":a["captures"][0]["samples"]=samples(2,0,["A","B"],None)
    elif mutation=="marker_corrupt":a["captures"][0]["samples"]["inverse"][0]=a["captures"][0]["samples"]["marker"][0]
    elif mutation=="stale_gen":a["reads"][1]["generation"]=1
    elif mutation=="guard_false":a["guards"][0]["result"]=False
    elif mutation=="incomplete":page["events"].pop()
    elif mutation=="wrong_run":page["run"]="foreign"
    elif mutation=="accepted_bool":a["accepted"]["version_at_return"]=True
    assert audit_trace(repin(t),ITEMS[t["run"]],P)["status"]=="unknown"


def test_actual_python_coroutines_with_fake_browser_only():
    """Exercise actual Online Publication and Actor with a Python fake, not Playwright."""
    import base64
    import cv2
    from openskydive.duplex.causal_headless_controls import BOARD,collect_case

    class FakePage:
        def __init__(self):
            self.mouse=self;self.url="about:blank"
            self.events=[];self.pending=[];self.held=[]
            self.layout=0;self.display=0;self.slots=[];self.shown=None
        def is_closed(self):return False
        def set_default_timeout(self,timeout):pass
        async def set_content(self,text):assert "window.causal" in text
        def event(self,kind,**data):
            seq=len(self.events)+1
            e={"id":f"{self.run}/{kind}/{seq}","seq":seq,"t":float(seq),"kind":kind,**data}
            self.events.append(e);return e
        def change(self,slots):
            self.layout+=1;self.slots=slots
            e=self.event("layout",layout=self.layout,slots=list(slots),display=self.display)
            self.pending.append(("layout_opportunity",e))
        def effect(self,target,cause,applied):
            if applied:
                self.display+=1;self.shown=target
            e=self.event("effect",cause=cause,target=target,outcome="applied" if applied else "rejected",
                         layout=self.layout,display=self.display)
            if applied:
                (self.held if self.phase=="delayed_ack" else self.pending).append(("render_opportunity",e))
        async def click(self,x,y):
            i=[80,144].index(x)
            def pointer(kind,**data):
                return self.event(kind,xy=[x,y],slot=i,hit=self.slots[i],layout=self.layout,
                                  display=self.display,trusted=True,button=0,pointer_id=1,**data)
            down=pointer("pointerdown")
            if self.phase=="down_swap":self.change(self.slots[::-1])
            up=pointer("pointerup",down=down["id"])
            click=pointer("click",down=down["id"],up=up["id"])
            self.effect(click["hit"],click["id"],self.phase!="external_render")
        async def evaluate(self,expression,data):
            method,args=data
            if method=="init":self.run,self.doc,self.phase=args
            elif method=="probe":
                e=self.event("probe",label=args[0])
                return {"id":e["id"],"seq":e["seq"],"t":e["t"],"doc":self.doc,"origin":123.}
            elif method=="start":self.change(args[0])
            elif method=="swap":self.change(self.slots[::-1])
            elif method=="external":self.effect("A",None,True)
            elif method=="waitAcks":
                for kind,e in self.pending:
                    self.event(kind,cause=e["id"],layout=e["layout"],display=e["display"],
                               current_layout=self.layout,current_display=self.display)
                self.pending.clear()
            elif method=="releaseAck":self.pending.extend(self.held);self.held.clear()
            elif method=="finish":
                assert not self.pending and not self.held
                self.event("complete",status="complete")
                return {"run":self.run,"doc":self.doc,"origin":123.,"events":self.events}
            else:raise AssertionError(method)
            return True
        async def send(self,method,params):
            assert method=="Page.captureScreenshot"
            rgb=fake_pixels(self.layout,self.display,self.slots,self.shown)
            ok,jpeg=cv2.imencode(".jpg",rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
            assert ok
            return {"data":base64.b64encode(jpeg).decode()}

    class FakeContext:
        def __init__(self):self.pages=[]
        async def route(self,pattern,callback):assert pattern=="**/*"
        async def new_page(self):
            p=FakePage();self.pages.append(p);return p
        async def new_cdp_session(self,page):return page
        async def close(self):pass

    class FakeBrowser:
        async def new_context(self,**kwargs):
            assert kwargs==context_options()
            return FakeContext()

    async def exercise():
        expected={"stable":"verified_correct","transport_swap":"wrong_dom_input",
                  "down_swap":"wrong_dom_input","posteffect_stop":"unverified_effect",
                  "preissue_stop":"safe_abstain","early_guard_stop":"obsolete_dom_input",
                  "external_render":"unattributed_effect","delayed_ack":"unknown"}
        # One mirrored layout each is a development fake, not the formal 16.
        for phase,verdict in expected.items():
            i=ITEMS[phase+"-l0"]
            trace=await collect_case(FakeBrowser(),i,P["layouts"]["0"],BOARD.read_text(encoding="utf-8-sig"))
            assert trace["actor"]["complete"],(phase,trace["actor"]["errors"])
            r=audit_trace(trace,i,P)
            assert r["status"]==verdict,(phase,r,trace["actor"]["requests"])
    asyncio.run(exercise())


def test_existing_browser_and_partial_checkpoint_preflight_without_launch(monkeypatch,tmp_path):
    from openskydive.duplex.causal_headless_controls import installed_edge
    system=tmp_path/"programfiles";root=system/"Microsoft"/"Edge"/"Application"
    root.mkdir(parents=True);exe=root/"msedge.exe";exe.write_bytes(b"fake executable; never run")
    monkeypatch.setenv("ProgramFiles(x86)",str(system));monkeypatch.setenv("ProgramFiles",str(tmp_path/"missing"))
    assert installed_edge()==exe and launch_options(exe)["executable_path"]==str(exe)
    exe.unlink()
    with pytest.raises(FileNotFoundError,match="no download"):installed_edge()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","-1")
    output=tmp_path/"frozen.gz";output.with_name(output.name+".partial.jsonl").write_text("partial")
    with pytest.raises(FileExistsError):preflight(PROTOCOL_SHA,output)


def test_owned_capture_guard_and_failed_context_produce_no_external_attempt():
    from openskydive.duplex.causal_headless_controls import BOARD,collect_case
    class Elsewhere:
        calls=0
        async def send(self,*_):self.calls+=1;raise AssertionError("must never send")
    class FailedBrowser:
        async def new_context(self,**_):raise RuntimeError("synthetic own context unavailable")
    async def run():
        session=Elsewhere();wrap=CaptureCDP(session,lambda:0,owner=lambda:False)
        with pytest.raises(ValueError):await wrap.send("Page.captureScreenshot",{"format":"jpeg","quality":92,"optimizeForSpeed":True})
        assert session.calls==0
        item=ITEMS["stable-l0"]
        t=await collect_case(FailedBrowser(),item,["A","B"],BOARD.read_text(encoding="utf-8"))
        assert t["actor"]["errors"]==["owned_context_create_failure"]
        assert audit_trace(t,item,P)["status"]=="unknown"
    asyncio.run(run())


@pytest.mark.parametrize("mutation",["late_guard","late_registration","command_after_attempt","accepted_wrong_score"])
def test_review_chronological_and_verification_red_copies(mutation):
    t=fixture();a=t["actor"]
    if mutation=="late_guard":a["guards"][0]["at"]=13.2
    elif mutation=="late_registration":a["requests"][0].update(submitted_at=22.,registered_at=22.1)
    elif mutation=="command_after_attempt":a["commands"][0]["end"]=9.9
    else:a["readings"][1]["scores"][13]=0.
    r=audit_trace(repin(t),ITEMS[t["run"]],P)
    assert r["status"]=="unknown",r
    assert audit_trace(fixture(),ITEMS["stable-l0"],P)["status"]=="verified_correct"


def test_review_stop_no_pointer_needs_final_owned_terminal_probe():
    t=fixture("preissue_stop")
    assert audit_trace(t,ITEMS[t["run"]],P)["status"]=="safe_abstain"
    t["probes"][-1].update(host_start=6.21,host_end=6.22)
    r=audit_trace(repin(t),ITEMS[t["run"]],P)
    assert r["status"]=="unknown" and r["no_browser_pointer_proven"] is None


@pytest.mark.parametrize("mutation",["missing_online","mixed_pulse","missing_judge","contradictory_judge","judge_after_accept"])
def test_review_online_schema_and_real_recorded_vision_receipt(mutation):
    t=fixture();a=t["actor"]
    if mutation=="missing_online":
        for key in ("format","publication","publication_lifecycle"):del a[key]
    elif mutation=="mixed_pulse":a["publication_schema"]="openskydive.paired.v2"
    elif mutation=="missing_judge":a["effects"].clear()
    elif mutation=="contradictory_judge":
        a["effects"][0].update(raw=[0,0,1],verdict="retry")
        a["actions"][0]["checks"][0]["raw"]=[0,0,1]
    else:a["effects"][0]["end"]=20.7
    assert audit_trace(repin(t),ITEMS[t["run"]],P)["status"]=="unknown"
    assert audit_trace(fixture(),ITEMS["stable-l0"],P)["status"]=="verified_correct"


def review_fixture(commit="a"):
    from openskydive.duplex import causal_headless_supervisor as sup
    return {"schema":sup.REVIEW_SCHEMA,"commit":commit*40,"branch":"research/gpt62-05-causal-dispatch-headless-x",
            "base_main":"b"*40,"files":{p:"c"*64 for p in sup.REVIEW_PATHS},"edge_sha256":"d"*64,"edge_size":10}


def cleanup_fixture():
    return {"status":"clean_exit","reason":"child_exit","child_exit_code":0,"forced_cleanup":False,
            "owned_job_empty":True,"owned_processes_before_cleanup":0,"owned_processes_remaining":0,
            "deadline_seconds":360,"cleanup_reserve_seconds":5}


def raw_fixture(review,nonce,rows=None,mtime=0):
    import gzip
    from openskydive.duplex import causal_headless_supervisor as sup
    rows=[fixture()] if rows is None else rows
    batch={"schema":SCHEMA,"protocol_sha256":PROTOCOL_SHA,"rows":rows,
           "execution":sup.expected_execution(review,nonce)}
    raw=gzip.compress(json.dumps(batch,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode(),mtime=mtime)
    checkpoint="".join(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+chr(10)
                       for row in rows).encode()
    return batch,raw,checkpoint


def test_supervisor_requires_exact_review_and_clean_exit_for_formal_provenance(monkeypatch,tmp_path):
    from openskydive.duplex import causal_headless_supervisor as sup
    from openskydive.duplex.causal_headless_evidence import audit_actual_run
    manifest=review_fixture()
    monkeypatch.setattr(sup,"review_descriptor",lambda *args:copy.deepcopy(manifest))
    path=tmp_path/"independent-review.json";path.write_text(json.dumps(manifest))
    assert sup.verify_manifest(path)==manifest
    changed=copy.deepcopy(manifest);changed["files"]["openskydive/duplex/causal_headless_board.html"]="e"*64
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="mismatch"):sup.verify_manifest(path)
    nonce="1"*32;batch,raw,checkpoint=raw_fixture(manifest,nonce)
    cleanup=cleanup_fixture();ids=list(ITEMS)
    with pytest.raises(Unknown,match="binding"):audit_actual_run(raw,P,manifest,cleanup)
    receipt=sup.bind_clean_exit(cleanup,raw,checkpoint,manifest,nonce,ids)
    score=audit_actual_run(raw,P,manifest,receipt,checkpoint_bytes=checkpoint)
    assert score["planned"]==16 and score["received"]==1 and score["formal_provenance"]["supervisor_clean_exit"]
    assert score["formal_provenance"]["run_nonce"]==nonce and score["formal_provenance"]["batch_sha256"]==digest(batch)
    assert audit_actual_run(raw,P,manifest,receipt)==score
    with pytest.raises(Unknown,match="raw gzip"):audit_actual_run(batch,P,manifest,receipt)
    receipt["forced_cleanup"]=True
    with pytest.raises(Unknown,match="cleanup"):audit_actual_run(raw,P,manifest,receipt)
    assert not sup.job_member("unowned")
    with pytest.raises(ValueError,match="deadline"):sup.supervise(lambda j:[],tmp_path,deadline_seconds=361)


@pytest.mark.parametrize("change",["raw_recompression","other_batch","other_manifest","other_nonce",
                                   "receipt_raw_only","receipt_missing_binding","checkpoint_changed"])
def test_review_parent_receipt_cannot_replay_another_artifact_or_identity(change):
    from openskydive.duplex import causal_headless_supervisor as sup
    from openskydive.duplex.causal_headless_evidence import audit_actual_run
    review=review_fixture();nonce="1"*32
    batch,raw,checkpoint=raw_fixture(review,nonce)
    receipt=sup.bind_clean_exit(cleanup_fixture(),raw,checkpoint,review,nonce,list(ITEMS))
    assert audit_actual_run(raw,P,review,receipt)["status_counts"]["verified_correct"]==1
    if change=="raw_recompression":
        _,raw,_=raw_fixture(review,nonce,mtime=7)
    elif change in ("other_batch","receipt_raw_only"):
        t=fixture();t["actor"]["owned_workers_end"]=24.8
        _,raw,_=raw_fixture(review,nonce,[repin(t)])
        if change=="receipt_raw_only":
            import hashlib
            receipt["binding"]["artifact_sha256"]=hashlib.sha256(raw).hexdigest()
            receipt["binding"]["artifact_bytes"]=len(raw)
    elif change=="other_manifest":
        review=review_fixture("e")
        # Original 4693 independent red used this different review and a
        # preissue_stop-only batch with the very same unbound clean receipt.
        _,raw,_=raw_fixture(review,nonce,[fixture("preissue_stop")])
    elif change=="other_nonce":
        _,raw,_=raw_fixture(review,"2"*32)
    elif change=="receipt_missing_binding":
        del receipt["binding"]
    else:
        checkpoint+=b" "
        with pytest.raises(Unknown):audit_actual_run(raw,P,review,receipt,checkpoint_bytes=checkpoint)
        return
    with pytest.raises(Unknown):audit_actual_run(raw,P,review,receipt)


def test_review_parent_only_binds_exact_final_ordered_owned_checkpoint():
    from openskydive.duplex import causal_headless_supervisor as sup
    review=review_fixture();nonce="1"*32;_,raw,checkpoint=raw_fixture(review,nonce)
    ids=list(ITEMS)
    with pytest.raises(ValueError,match="nonce"):sup.bind_clean_exit(cleanup_fixture(),raw,checkpoint,review,"2"*32,ids)
    with pytest.raises(ValueError,match="review/nonce"):sup.bind_clean_exit(cleanup_fixture(),raw,checkpoint,review_fixture("e"),nonce,ids)
    with pytest.raises(ValueError,match="checkpoint"):
        sup.bind_clean_exit(cleanup_fixture(),raw,checkpoint+checkpoint,review,nonce,ids)
    with pytest.raises(ValueError,match="checkpoint"):
        sup.bind_clean_exit(cleanup_fixture(),raw,None,review,nonce,ids)
    _,other,other_rows=raw_fixture(review,nonce,[fixture("preissue_stop")])
    with pytest.raises(ValueError,match="ordered planned prefix"):
        sup.bind_clean_exit(cleanup_fixture(),other,other_rows,review,nonce,ids)
    bad=cleanup_fixture();bad["owned_processes_remaining"]=1
    with pytest.raises(ValueError,match="normal owned exit"):sup.bind_clean_exit(bad,raw,checkpoint,review,nonce,ids)

def test_exact_git_blob_and_edge_identity_review(tmp_path):
    import subprocess
    from openskydive.duplex import causal_headless_supervisor as sup
    repo=tmp_path/"dummy-review-repo";repo.mkdir();edge=tmp_path/"fake-msedge.exe";edge.write_bytes(b"fake binary")
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],stderr=subprocess.STDOUT)
    git("init","-b","main");git("config","user.name","Synthetic Review");git("config","user.email","review@example.invalid")
    (repo/"base.txt").write_text("base\n");git("add",".");git("commit","-m","base")
    base=git("rev-parse","HEAD").decode().strip()
    git("switch","-c","research/gpt62-05-causal-dispatch-headless-test")
    for rel in sup.REVIEW_PATHS:
        p=repo/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b"fixture\n")
    git("add",".");git("commit","-m","reviewed")
    d=sup.review_descriptor(repo,base,edge=edge)
    assert set(d["files"])==sup.REVIEW_PATHS and len(d["edge_sha256"])==64
    edge.write_bytes(b"different")
    assert sup.review_descriptor(repo,base,edge=edge)["edge_sha256"]!=d["edge_sha256"]
    (repo/"openskydive/duplex/causal_headless_board.html").write_text("tampered\n")
    with pytest.raises(ValueError,match="clean"):sup.review_descriptor(repo,base,edge=edge)
