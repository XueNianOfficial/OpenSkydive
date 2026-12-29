"""Explicitly reviewed C1 launch only; pure helpers are safe to import/test.

No Playwright import or browser launch occurs unless the explicit future
qualification entrypoint is invoked after authorization.
"""

import argparse
import asyncio
import base64
import gzip
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..online.actor import Actor
from ..paired.bridge import components
from ..paired.publication import Publication
from ..paired.record import BrowserLatest, Journal
from ..recall.verified import ONLINE_PUBLICATION
from ..relay import APPS, BUTTONS, WIDTH, HEIGHT, STRIDE
from ..relay.model import View
from ..studio.capture import browser_feed
from .causal_headless_evidence import (COORDS, FOREGROUND, HOST_CLOCK, PROTOCOL_SHA, SCHEMA,
    Unknown, digest, plan, protocol, rgb_color)
from .causal_headless_supervisor import installed_edge, job_member, verify_manifest, expected_execution, hex_identity

BOARD = Path(__file__).with_name("causal_headless_board.html")


def launch_options(executable=None):
    # Nonpersistent browser launch, never a user profile or existing CDP.
    opts={"channel":"msedge","headless":True,
          "args":["--disable-gpu","--disable-gpu-compositing","--disable-background-networking",
                  "--disable-sync","--disable-extensions","--disable-default-apps",
                  "--no-first-run","--host-resolver-rules=MAP * ~NOTFOUND"]}
    if executable is not None:opts["executable_path"]=str(executable)
    return opts


def context_options():
    return {"viewport":{"width":WIDTH,"height":HEIGHT},"device_scale_factor":1,
            "service_workers":"block","accept_downloads":False,"permissions":[],"offline":True}


def preflight(reviewed_sha,output):
    if reviewed_sha!=PROTOCOL_SHA:
        raise ValueError("explicit reviewed frozen protocol SHA required")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or torch.cuda.is_initialized():
        raise ValueError("CUDA must be disabled before launch")
    if output.exists() or output.with_name(output.name+".partial.jsonl").exists():
        raise FileExistsError("preserve prior qualification artifact")
    if not output.parent.is_dir():
        raise ValueError("output parent must exist")
    cfg=protocol()
    if not (cfg["browser"]["headless"] is True and cfg["browser"]["ephemeral_context_per_row"] is True
            and cfg["browser"]["network"]=="deny_all" and cfg["browser"]["cpu_only"] is True):
        raise ValueError("unsafe protocol")
    # Read only the bundled local board. It contains no external resource URLs.
    text=BOARD.read_text(encoding="utf-8-sig")
    if any(word in text.lower() for word in ("http://","https://","fetch(","window.open(","websocket(")):
        raise ValueError("unexpected board external capability")
    return cfg,text


async def deny_route(route,counts):
    counts.append("blocked")
    await route.abort()


def median_sample(rgb,coord):
    x,y=coord
    if rgb.shape!=(HEIGHT,WIDTH,3) or rgb.dtype!=np.uint8:
        raise ValueError("unexpected isolated viewport RGB")
    return np.median(rgb[y-3:y+4,x-3:x+4],axis=(0,1)).astype(int).tolist()


def witness(rgb):
    return {"slots":[median_sample(rgb,xy) for xy in COORDS],
            "foreground":median_sample(rgb,FOREGROUND),
            "marker":[median_sample(rgb,(32*i+16,208)) for i in range(8)],
            "inverse":[median_sample(rgb,(32*i+16,240)) for i in range(8)]}


class PixelsOnly:
    receipt=None

    def see(self,rgb):
        scores=torch.zeros(29);cells=torch.zeros(29,dtype=torch.long)
        for xy in COORDS:
            try: app=rgb_color(median_sample(rgb,xy))
            except Unknown: app=None
            if app is not None:
                index=BUTTONS.index(app);scores[index]=1
                cells[index]=(xy[1]//STRIDE)*(WIDTH//STRIDE)+xy[0]//STRIDE
        try: active=rgb_color(median_sample(rgb,FOREGROUND))
        except Unknown: active=None
        if active is not None:scores[len(BUTTONS)+APPS.index(active)]=1
        return View(scores,cells)

    def judge(self,before,after,goal,kind):
        hit=bool(after.scores[len(BUTTONS)+APPS.index(goal)]>=.5)
        return ("accept",[1.,0.,0.]) if hit else ("retry",[0.,0.,1.])


class FixedCommand:
    def __call__(self,x,state):
        logits=torch.zeros((1,1,len(APPS)+1));logits[0,0,APPS.index("A")]=1
        return logits,state


def owned_page(page):
    return page.url=="about:blank" and not page.is_closed()


class CaptureCDP:
    """Only the existing page screenshot request. No OS or other CDP methods."""
    def __init__(self,cdp,clock,owner=lambda:True):
        self.cdp=cdp;self.clock=clock;self.span=None;self.owner=owner

    async def send(self,method,params):
        if (method!="Page.captureScreenshot" or params!={"format":"jpeg","quality":92,"optimizeForSpeed":True}
                or self.span is not None or not self.owner()):
            raise ValueError("unexpected screenshot transport")
        start=self.clock()
        result=await self.cdp.send(method,params)
        end=self.clock()
        self.span={"cdp_start":start,"cdp_end":end,
                   "jpeg_sha256":hashlib.sha256(base64.b64decode(result["data"])).hexdigest()}
        return result


class GatedBrowser:
    """Controllable availability of actual browser_frame acquisition, not a speed test."""
    def __init__(self,cdp,clock,page):
        self.pending=asyncio.Queue()
        self.transport=CaptureCDP(cdp,clock,lambda:owned_page(page))
        self.acquire_rgb=browser_feed(self.transport).acquire
        self.records=[]

    async def acquire(self):
        gate=asyncio.Event()
        await self.pending.put(gate);await gate.wait()
        rgb=await self.acquire_rgb()
        span=self.transport.span;self.transport.span=None
        self.records.append({**span,"samples":witness(rgb),"rgb_sha256":hashlib.sha256(rgb).hexdigest()})
        return rgb


class PageOracle:
    """Private page-side recorder. Its ledger and probes never enter actor logic."""
    def __init__(self,page,j):
        self.page=page;self.j=j;self.probes=[]

    async def call(self,method,*args):
        if method not in ("init","start","swap","external","releaseAck","waitAcks","finish","probe"):
            raise ValueError("unexpected oracle method")
        return await self.page.evaluate("([m,args])=>window.causal[m](...args)",[method,list(args)])

    async def probe(self,label):
        h0=self.j.at()
        evidence=await self.call("probe",label)
        h1=self.j.at()
        self.probes.append({**evidence,"label":label,"host_start":h0,"host_end":h1})


class BrowserTransport:
    """One deliberately controllable headless click, never native/global input."""
    def __init__(self,page,oracle,phase):
        self.page=page;self.oracle=oracle;self.phase=phase
        self.entered=asyncio.Event();self.release=asyncio.Event()

    async def __call__(self,kind,xy,valid,preview):
        if kind!="open" or tuple(xy) not in COORDS or preview is not None:
            raise ValueError("only isolated tile open clicks allowed")
        early=self.phase=="early_guard_stop"
        permit=valid() if early else None
        self.entered.set();await self.release.wait()
        if not early:permit=valid()
        if not permit:return
        await self.oracle.probe("before_click")
        if not owned_page(self.page):raise ValueError("isolated page ownership lost")
        await self.page.mouse.click(*xy)
        await self.oracle.probe("after_click")


def capture_rows(j,camera,run):
    if len(j.frames)!=len(camera.records):
        raise ValueError("frame and successful capture span count mismatch")
    rows=[]
    for f,record in zip(j.frames,camera.records,strict=True):
        if record["rgb_sha256"]!=hashlib.sha256(f.rgb).hexdigest():
            raise ValueError("capture hash rebind")
        rows.append({"id":f"{run}/capture/{f.seq}","seq":f.seq,"start":j.at(f.start),"end":j.at(f.end),**record})
    return rows


async def collect_case(browser,item,layout,text):
    run=item["run"];phase=item["phase"];j=Journal()
    errors=[];tasks=[];blocks=[];oracle=None;camera=None;page_log=None
    details={"initial_read":None,"proposal":None,"guards":[],"accepted":None,"owned_workers_end":None}
    context=None
    def task(coro):
        t=asyncio.create_task(coro);tasks.append(t);return t
    try:
        context=await browser.new_context(**context_options())
        async def deny(route):
            await deny_route(route,blocks)
        await context.route("**/*",deny)
        page=await context.new_page()
        page.set_default_timeout(5000)
        await page.set_content(text)
        if not owned_page(page):raise ValueError("isolated page ownership lost")
        cdp=await context.new_cdp_session(page)
        oracle=PageOracle(page,j)
        await oracle.call("init",run,run+"/document",phase)
        await oracle.probe("before_layout")
        await oracle.call("start",layout)
        await oracle.call("waitAcks")
        await oracle.probe("initial_layout_ready")
        camera=GatedBrowser(cdp,j.at,page)
        source=BrowserLatest(camera.acquire,j)
        models=SimpleNamespace(nets={"delta":FixedCommand(),"gate":None},vision=SimpleNamespace(receipt=None))
        transport=BrowserTransport(page,oracle,phase)
        try:
            async with asyncio.timeout(12),source:
                _,eyes=components("paced",source,PixelsOnly(),j)
                publication=Publication(eyes,lifecycle=True)
                eyes.signal=publication
                async with eyes:
                    actor=Actor(run,eyes,transport,models,publication_contract={
                        "format":ONLINE_PUBLICATION,"publication":True,"publication_lifecycle":True})
                    pre=await camera.pending.get()
                    owner=actor.submit("isolated_navigation")
                    initial=task(eyes.get(perf_counter()))
                    pre.set();fresh=await camera.pending.get();fresh.set()
                    obs=await initial;details["initial_read"]=len(j.reads)-1
                    cmd=actor.command(obs,3,"isolated_navigation")
                    if phase=="preissue_stop":
                        actor.submit("isolated_stop")
                        await oracle.probe("stopped_before_issue")
                    if actor.eligible(owner,obs,"navigate"):
                        goal=APPS[cmd["proposal"]];kind,xy=obs.view.locate(goal)
                        details["proposal"]={"action_id":run+"/action/0","at":j.at(),"version":owner,"generation":obs.generation,
                            "read":len(j.reads)-1,"xy":list(xy)}
                        stale=await camera.pending.get()
                        act,_=actor.begin(owner,obs,kind,goal,list(xy))
                        def guard():
                            valid=owner==actor.version
                            details["guards"].append({"action_id":run+"/action/0","at":j.at(),"version":actor.version,"result":valid})
                            return valid
                        async def send():
                            await actor.dispatch(kind,xy,guard,None)
                            return actor.stamp(act,"sent")
                        sending=task(send());await transport.entered.wait()
                        if phase=="transport_swap":
                            await oracle.probe("before_swap")
                            await oracle.call("swap");await oracle.call("waitAcks")
                            await oracle.probe("swap_ready")
                        if phase=="early_guard_stop":
                            actor.submit("isolated_stop");await oracle.probe("stop_before_click")
                        transport.release.set()
                        sent=await sending
                        if phase=="external_render":
                            await oracle.call("external")
                        if phase!="delayed_ack":
                            await oracle.call("waitAcks");await oracle.probe("render_opportunity_ready")
                        if phase=="posteffect_stop":
                            actor.submit("isolated_stop");await oracle.probe("stop_after_effect")
                        verification=task(actor.verify(act,obs,sent))
                        stale.set();fresh=await camera.pending.get();fresh.set()
                        after=await verification
                        details["accepted"]={"action_id":run+"/action/0","seq":after.frame.seq,"generation":after.generation,
                            "read":len(j.reads)-1,"version_at_return":actor.version,
                            "verdict":act["checks"][-1]["verdict"],"at":act["checks"][-1]["at"],
                            "return_at":j.at()}
                        if phase=="delayed_ack":
                            await oracle.call("releaseAck");await oracle.call("waitAcks")
                            await oracle.probe("delayed_opportunity_after_verify")
                        eyes.demand(owner,None)
                    j.requests[-1]["end"]=j.end=j.at()
                publication.finish()
        except Exception as exc:
            errors.append(type(exc).__name__)
        finally:
            for t in tasks:
                if not t.done():t.cancel()
            if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        details["owned_workers_end"]=j.at()
        try:
            await oracle.probe("after_owned_workers")
            page_log=await oracle.call("finish")
        except Exception as exc:
            errors.append(type(exc).__name__)
        if blocks or len(context.pages)!=1 or not owned_page(page):errors.append("isolation_violation")
    except Exception as exc:
        errors.append("owned_context_create_failure" if context is None else type(exc).__name__)
    finally:
        if context is not None:
            try:await asyncio.wait_for(context.close(),timeout=4)
            except Exception:errors.append("owned_context_close_failure")
    try:captures=capture_rows(j,camera,run) if camera is not None else []
    except ValueError:captures=[];errors.append("capture_coverage")
    keys=("requests","commands","attempts","readings","reads","rejects","actions","boundaries","demands","effects",
          "producer_end","end","format","publication","publication_lifecycle")
    a={"run":run,"clock":HOST_CLOCK,"captures":captures,
       **{k:deepcopy(getattr(j,k,None)) for k in keys},**details,
       "complete":not errors and page_log is not None,"errors":errors,"blocked_requests":len(blocks)}
    probes=oracle.probes if oracle else []
    return {"run":run,"protocol_sha256":PROTOCOL_SHA,
            "actor":a,"actor_sha256":digest(a),
            "page":page_log,"page_sha256":digest(page_log),"probes":probes,"probes_sha256":digest(probes)}


def incomplete_row(item,why):
    a={"run":item["run"],"clock":HOST_CLOCK,"complete":False,"errors":[why],"blocked_requests":0}
    page=None;probes=[]
    return {"run":item["run"],"protocol_sha256":PROTOCOL_SHA,"actor":a,"actor_sha256":digest(a),
            "page":page,"page_sha256":digest(page),"probes":probes,"probes_sha256":digest(probes)}


async def run_isolated(cfg,text,executable,on_row=None,*,reviewed_sha=None,review_manifest=None,
                       owned_job_name=None,run_nonce=None):
    # The CLI flag enforces deliberate invocation, not user authorization.
    if (reviewed_sha!=PROTOCOL_SHA or cfg!=protocol() or text!=BOARD.read_text(encoding="utf-8-sig")
            or Path(executable).resolve()!=installed_edge().resolve()
            or os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or torch.cuda.is_initialized()
            or not job_member(owned_job_name) or review_manifest is None or not hex_identity(run_nonce,32)):
        raise ValueError("isolated headless launch precondition failed")
    reviewed=verify_manifest(review_manifest)
    execution=expected_execution(reviewed,run_nonce)
    # Import and launch happen only here. Do not execute during code review.
    from playwright.async_api import async_playwright
    rows=[]
    async with asyncio.timeout(360),async_playwright() as pw:
        browser=await pw.chromium.launch(**launch_options(executable),timeout=8000)
        try:
            for item in plan(cfg):
                if torch.cuda.is_initialized():raise RuntimeError("unexpected CUDA")
                try:
                    async with asyncio.timeout(20):
                        row=await collect_case(browser,item,cfg["layouts"][item["layout"]],text)
                except TimeoutError:
                    row=incomplete_row(item,"attempt_timeout")
                rows.append(row)
                if on_row is not None:on_row(row)
                # If ownership or isolation cannot be established, do not
                # launch another row. Missing planned rows remain unknown.
                if any(x in row["actor"]["errors"] for x in
                       ("attempt_timeout","owned_context_create_failure","owned_context_close_failure","isolation_violation")):
                    break
        finally:
            # Close only the browser opened by this exact Playwright instance.
            # Never kill user browser/system processes or launch replacements.
            await asyncio.wait_for(browser.close(),timeout=6)
    if torch.cuda.is_initialized():raise RuntimeError("unexpected CUDA")
    return {"schema":SCHEMA,"protocol_sha256":PROTOCOL_SHA,"rows":rows,"execution":execution}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-isolated-headless",action="store_true")
    parser.add_argument("--reviewed-protocol-sha")
    parser.add_argument("--review-manifest",type=Path)
    parser.add_argument("--owned-job-name")
    parser.add_argument("--run-nonce")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run_isolated_headless:
        print(json.dumps({"protocol":protocol(),"launch":launch_options(),"context":context_options(),
                          "browser_started":False},sort_keys=True));return
    if args.output is None or args.review_manifest is None:
        parser.error("new artifact and independent exact review manifest required")
    if not job_member(args.owned_job_name) or not hex_identity(args.run_nonce,32):
        parser.error("only the parent-owned Job supervisor and fresh run nonce may launch")
    # Keep actual output/checkpoint and review manifest outside the Git tree
    # so both preflight identity checks see the exact clean review commit.
    repo=BOARD.resolve().parents[2]
    args.output=args.output.resolve()
    if args.output.is_relative_to(repo) or args.review_manifest.resolve().is_relative_to(repo):
        parser.error("review manifest and run artifact must be outside the clean review tree")
    verify_manifest(args.review_manifest)
    cfg,text=preflight(args.reviewed_protocol_sha,args.output)
    executable=installed_edge()
    # Create a new append-only row checkpoint before the authorized launch;
    # if the process aborts, retain this partial and do not silently retry.
    partial=args.output.with_name(args.output.name+".partial.jsonl")
    with partial.open("x",encoding="utf8",newline=chr(10)) as journal:
        def save(row):
            journal.write(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)+chr(10))
            journal.flush()
            os.fsync(journal.fileno())
        data=asyncio.run(run_isolated(cfg,text,executable,save,reviewed_sha=args.reviewed_protocol_sha,
                                      review_manifest=args.review_manifest,owned_job_name=args.owned_job_name,
                                      run_nonce=args.run_nonce))
    raw=json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    with args.output.open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))
        f.flush()
        os.fsync(f.fileno())
    # The supervisor owns final success/cleanup reporting. This child need
    # not have inherited a console or stdout handle.


if __name__=="__main__":main()
