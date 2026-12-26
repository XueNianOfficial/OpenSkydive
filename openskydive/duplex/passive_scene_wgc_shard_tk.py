"""Separate explicitly authorized schema-3 whole-run P2 acquisition CLI.

One fresh registry-fixed four-scene shard, one fold, one bounded owned-window
child. No monitor capture, user input, replay, retry, training or auto-admission.
No native operation on import or in the pure plan validator.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import uuid

from . import ROOT
from .passive_scene_tk import wait_owned_child
from .passive_scene_wgc_tk import run_wgc_native,verified_helper
from .passive_scene_wgc_shard import MAX_SECONDS,load_contract,check_reserved_log


def _load(args):
    if args.max_seconds!=MAX_SECONDS:raise ValueError('Acquisition max_seconds must match frozen fourteen-second bound')
    return load_contract(args.registry,args.registry_sha256,args.source_bundle,args.source_bundle_sha256,
                         args.capture_plan,args.capture_plan_sha256,args.shard_id,args.helper_sha256)


def _fresh(contract,*,allow_supervisor_log=False):
    target=contract.output
    logfile=target.with_name(target.name+'.supervisor.log')
    if target.exists() or (not allow_supervisor_log and logfile.exists()):raise FileExistsError('Preregistered acquisition run/shard already attempted')
    if target.resolve()!=target.absolute() or logfile.resolve()!=logfile.absolute():raise ValueError('Acquisition output path link/escape')
    return logfile


def input_preflight(expected_tick:int|None=None)->int:
    from .native_guard import session_last_input_tick,session_input_idle_ms,external_held_input
    tick=session_last_input_tick()
    if (session_input_idle_ms()<60000 or external_held_input() or session_last_input_tick()!=tick
            or (expected_tick is not None and tick!=expected_tick)):
        raise RuntimeError('Acquisition requires unchanged idle/empty input for at least 60 seconds')
    return tick


def run_supervised_shard(args):
    if os.name!='nt' or not args.execute_whole_run_native:raise ValueError('Explicit bounded Windows acquisition authorization required')
    contract=_load(args);logfile=_fresh(contract);helper=verified_helper(args.helper,args.helper_sha256)
    base=Path(sys._base_executable).resolve()
    if not base.is_file() or base.name.casefold()!='python.exe':raise RuntimeError('Direct base interpreter unavailable')
    tick=input_preflight()
    contract.output.parent.mkdir(parents=True,exist_ok=True)
    logfile=_fresh(contract)
    input_preflight(tick)
    token=uuid.uuid4().hex;env=dict(os.environ);env.update({'PYTHONPATH':os.pathsep.join((str(ROOT),sysconfig.get_path('purelib'))),
        'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'OPENSKYDIVE_WGC_SHARD_TOKEN':token})
    child=[str(base),'-m','openskydive.duplex.passive_scene_wgc_shard_tk','--execute-whole-run-native',
           '--registry',str(args.registry.resolve()),'--registry-sha256',args.registry_sha256,
           '--source-bundle',str(args.source_bundle.resolve()),'--source-bundle-sha256',args.source_bundle_sha256,
           '--capture-plan',str(args.capture_plan.resolve()),'--capture-plan-sha256',args.capture_plan_sha256,
           '--shard-id',args.shard_id,'--helper',str(helper),'--helper-sha256',args.helper_sha256,'--max-seconds',str(MAX_SECONDS),
           '--worker-parent',str(os.getpid()),'--worker-token',token,'--worker-input-tick',str(tick)]
    with logfile.open('xb') as log:
        # The log reservation records the attempted ID. A failed launch is
        # never silently retried/replaced with the same preregistration.
        input_preflight(tick)
        child_process=subprocess.Popen(child,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
        rc,timed=wait_owned_child(child_process,MAX_SECONDS+3)
    return rc,timed,contract.output


def run_shard_worker(args):
    if (not args.execute_whole_run_native or args.worker_parent!=os.getppid() or not args.worker_token
        or args.worker_token!=os.environ.pop('OPENSKYDIVE_WGC_SHARD_TOKEN',None) or type(args.worker_input_tick) is not int):
        raise ValueError('Acquisition worker needs exact owning supervisor/token/tick')
    contract=_load(args);logfile=_fresh(contract,allow_supervisor_log=True)
    check_reserved_log(contract)
    input_preflight(args.worker_input_tick)
    return run_wgc_native(contract.output,contract.specs,args.helper,args.helper_sha256,max_seconds=MAX_SECONDS,hard_exit_on_stall=True,
        stage_context=contract.stage_context,pulse_context=contract.pulse_context,shard_contract=contract,expected_input_tick=args.worker_input_tick)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path,required=True);p.add_argument('--registry-sha256',required=True)
    p.add_argument('--source-bundle',type=Path,required=True);p.add_argument('--source-bundle-sha256',required=True)
    p.add_argument('--capture-plan',type=Path,required=True);p.add_argument('--capture-plan-sha256',required=True)
    p.add_argument('--shard-id',required=True);p.add_argument('--helper',type=Path,required=True);p.add_argument('--helper-sha256',required=True)
    p.add_argument('--max-seconds',type=float,default=MAX_SECONDS);p.add_argument('--execute-whole-run-native',action='store_true')
    p.add_argument('--worker-parent',type=int,help=argparse.SUPPRESS);p.add_argument('--worker-token',help=argparse.SUPPRESS)
    p.add_argument('--worker-input-tick',type=int,help=argparse.SUPPRESS);a=p.parse_args()
    if not a.execute_whole_run_native:p.error('Explicit reviewed whole-run acquisition authorization required')
    if a.worker_parent is None and a.worker_token is None and a.worker_input_tick is None:
        rc,timed,dest=run_supervised_shard(a)
        print('WGC_WHOLE_RUN_SUPERVISOR '+json.dumps({'exit_code':rc,'outer_timeout':timed,'manifest':(dest/'manifest.json').is_file()}),flush=True)
        raise SystemExit(70 if timed else rc)
    result=run_shard_worker(a)
    print('WGC_WHOLE_RUN_RESULT '+json.dumps({k:result[k] for k in ('domain','complete','accepted_count','train_frames','val_frames','abort_reason','training_admissible','worker_still_live_at_shutdown')}),flush=True)
    raise SystemExit(0 if result['complete'] else 2)


if __name__=='__main__':main()
