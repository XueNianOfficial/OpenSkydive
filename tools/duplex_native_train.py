"""Prospective paired schema3 native-localizer training entrypoint.

Only an externally pinned COMPLETE independent candidate aggregate may enter;
the loader never opens heldout validation frames. Actual training requires
explicit separate authorization. The CLI cannot promote a runtime checkpoint,
train a causal verifier or open a desktop. No fit occurs on import.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys,time,subprocess,sysconfig,uuid,stat,math
from typing import Any

_TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(_TOOLS.parent),str(_TOOLS)]
import numpy as np
import torch
from openskydive.duplex import ROOT,OUT,ARENA_SHAPE,TARGETS,FOREGROUND_APPS,STATES
from openskydive.duplex.native_whole4_train import (
    SCHEMA,SYNTHETIC_CHECKPOINT,SYNTHETIC_SHA256,ARMS,PRIMARY_ARM,FINAL_FOLD,SEED,STEPS,CHECKPOINT_EVERY,
    policy,digest,load_fixed_synthetic,new_heads,paired_schedule,cache_train_features,fit_weights,localizer_loss,
    decode_output,score_predictions,calibrate,
)

BINDING=ROOT/'research'/'duplex_wgc_p2_whole4_binding_v1'
DATA_ROOT=OUT/'native_singlewindow_wgc_p2_whole_run_shards_v1'/'wgc-whole4-candidate-v1'
HELPER=OUT/'wgc_owned_bridge_stage_qpc_p0'/'openskydive_wgc_owned.exe'
REGISTRY_SHA='f0b66211ec85ae88c4d1b4cdbe5c2d22ed84505ee5ae8e888a6c69795777ed59'
SOURCE_BUNDLE_SHA='d47949ef859e0ef6fd5755bccf756e8fe15c489d91427dd6b6049009715e03e7'
HELPER_SHA='75093dea61bd0bb98ec5b0a2471de065e7d8eebec42eb3c97a51585145982029'
GROUP_PLAN_SHA='2262f32864da85c79f1538350ecf543b1c3ec9ceeba007ff9a245460cdea9556'
PROTOCOL=ROOT/'research'/'duplex_native_whole4_training_protocol.json'
MAX_RUN_SECONDS=180.
MAX_SUPERVISOR_SECONDS=210.
_WORKER_AUTHORITY=object() # private accidental-call guard; real CLI also verifies exact parent/token/START
TRAIN_SOURCE_FILES=(
 'openskydive/duplex/native_whole4_train.py','openskydive/duplex/model.py','openskydive/duplex/__init__.py',
 'tools/duplex_native_train.py','tools/duplex_native_train_data.py','tools/duplex_shard_audit.py',
 'tools/duplex_wgc_p2_acquisition_audit.py','tools/duplex_wgc_header_pulse_audit.py',
 'tools/duplex_wgc_stage_trace_audit.py','tools/duplex_wgc_passive_audit.py','tools/duplex_passive_audit.py',
 'tools/duplex_p2_shard_bind.py','tools/duplex_shard_plan.py','tools/duplex_passive_synthetic_train.py',
 'openskydive/duplex/wgc_owned_provider.py','openskydive/duplex/passive_scene_tk.py',
)


def _sha(s):
    return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def _pairs(items):
    out={}
    for k,v in items:
        if k in out:raise ValueError('Duplicate training protocol JSON key')
        out[k]=v
    return out


def protocol_value(source_sha256:dict)->dict:
    return {'schema':SCHEMA,'registry_sha256':REGISTRY_SHA,'source_bundle_sha256':SOURCE_BUNDLE_SHA,'helper_sha256':HELPER_SHA,
            'group_plan_sha256':GROUP_PLAN_SHA,'synthetic_checkpoint_sha256':SYNTHETIC_SHA256,'max_actual_fit_wall_seconds':MAX_RUN_SECONDS,'outer_supervisor_seconds':MAX_SUPERVISOR_SECONDS,
            'policy':policy(),'source_sha256':source_sha256,'training_authorized_by_file':False,'heldout_read_by_trainer':False}


def validate_protocol(expected_sha:str)->dict:
    if not _sha(expected_sha) or not PROTOCOL.is_file() or digest(PROTOCOL)!=expected_sha:
        raise ValueError('Training protocol must be externally hash-pinned')
    raw=PROTOCOL.read_bytes()
    if len(raw)>1_000_000:raise ValueError('Oversized training protocol')
    p=json.loads(raw,object_pairs_hook=_pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite protocol')))
    pins=p.get('source_sha256')
    if not isinstance(pins,dict) or set(pins)!=set(TRAIN_SOURCE_FILES) or p!=protocol_value(pins):raise ValueError('Training protocol/source allowlist or fixed policy changed')
    for source,pin in pins.items():
        f=(ROOT/source).resolve(strict=True)
        if not _sha(pin) or not f.is_relative_to(ROOT.resolve()) or digest(f)!=pin:raise ValueError('Training source pin mismatch')
    if digest(SYNTHETIC_CHECKPOINT)!=SYNTHETIC_SHA256:raise ValueError('Frozen synthetic artifact changed')
    return p


def write_new(path:Path,obj):
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def save_heads(path:Path,heads_state,metadata)->str:
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('xb') as f:
        torch.save({'heads':{k:v.detach().cpu().clone() for k,v in heads_state.items()},'metadata':metadata},f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return digest(path)


def ensure_train_only(dataset)->None:
    arrays=dataset.arrays;rows=dataset.rows;folds=dataset.folds;pr=dataset.provenance
    if (len(arrays)!=6 or arrays[0].shape!=(24,*ARENA_SHAPE) or arrays[0].dtype!=np.uint8 or
        tuple(a.shape for a in arrays[1:])!=((24,len(TARGETS)),(24,len(TARGETS),2),(24,len(TARGETS),4),(24,),(24,)) or
        len(rows)!=24 or len({r['run_id'] for r in rows})!=6 or len({r['rgb_sha256'] for r in rows})!=24 or
        any(r.get('fold')!='train' or r['spec']['split']!='train' for r in rows)):
        raise ValueError('Trainer requires exact unique train-only schema3 grouped arrays')
    if (pr.get('registry_sha256'),pr.get('source_bundle_sha256'),pr.get('helper_sha256'),pr.get('group_plan_sha256'))!=(REGISTRY_SHA,SOURCE_BUNDLE_SHA,HELPER_SHA,GROUP_PLAN_SHA):
        raise ValueError('Trainer dataset provenance differs from preregistered registry/groups')
    if (pr.get('heldout_accessed') is not False or pr.get('heldout_files_opened')!=0 or pr.get('heldout_used_for_selection') is not False or
        pr.get('training_authorized') is not False or pr.get('heldout_records_committed')!=24 or pr.get('train_records')!=24 or
        pr.get('train_runs')!=6 or pr.get('causal_action_pairs')!=0 or pr.get('causal_receipt_pairs')!=0 or
        pr.get('passive_localization_only') is not True):
        raise ValueError('Forbidden heldout/action access or missing passive provenance')
    if [f.fold_id for f in folds]!=['cv01','cv02','cv03']:raise ValueError('Wrong preregistered group folds')
    all_dev=[]
    for i,f in enumerate(folds):
        expected_dev=tuple('wgc-whole4-candidate-v1-train-%02d-run'%j for j in (2*i+1,2*i+2))
        if (tuple(f.dev_run_ids)!=expected_dev or len(f.fit_indices)!=16 or len(f.dev_indices)!=8 or
            set(f.fit_indices)&set(f.dev_indices) or set(f.fit_indices)|set(f.dev_indices)!=set(range(24)) or
            set(rows[j]['run_id'] for j in f.dev_indices)!=set(expected_dev) or
            set(rows[j]['run_id'] for j in f.fit_indices)!=set(f.fit_run_ids)):
            raise ValueError('Nonpreregistered or leaking fit/dev group')
        all_dev.extend(f.dev_indices)
    if sorted(all_dev)!=list(range(24)) or folds[0].fold_id!=FINAL_FOLD:raise ValueError('OOF group inventory invalid')


def train_data(aggregate_report:Path,aggregate_sha:str):
    # No held-out file path is accepted or passed; the independent aggregate
    # SHA commits its metadata, and the loader re-audits TRAIN only.
    from tools.duplex_native_train_data import DatasetPaths,DatasetPins,load_train_only
    path=aggregate_report.resolve(strict=True)
    if not path.is_relative_to((ROOT/'research').resolve()) or not _sha(aggregate_sha):
        raise ValueError('An exact local independent aggregate report pin is required')
    paths=DatasetPaths(DATA_ROOT,BINDING/'registry.json',BINDING/'source_bundle.json',HELPER,ROOT,BINDING/'plans',path)
    pins=DatasetPins(REGISTRY_SHA,SOURCE_BUNDLE_SHA,HELPER_SHA,aggregate_sha,GROUP_PLAN_SHA)
    data=load_train_only(paths,pins);ensure_train_only(data);return data


def health():
    # Existing bounded local system/CUDA telemetry **only in an authorized
    # actual fit**, never imported/called by pure protocol tests.
    from tools.duplex_passive_synthetic_train import telemetry
    row=telemetry()
    if row['temperature_c']>=75:raise RuntimeError('Training temperature abort')
    return row


def _deadline(start:float):
    if time.perf_counter()-start>=MAX_RUN_SECONDS:raise RuntimeError('Fixed whole native research fit wall deadline exceeded')


@torch.inference_mode()
def predict_features(heads,features:torch.Tensor,indices:tuple[int,...],device)->dict:
    heads.eval()
    pieces={}
    for ix in torch.tensor(indices,dtype=torch.long).split(4):
        out=decode_output(heads(features[ix,0].to(device)))
        for k,v in out.items():pieces.setdefault(k,[]).append(v.cpu())
    merged={k:torch.cat(v) for k,v in pieces.items()}
    if any(not torch.isfinite(v).all() for v in merged.values()):raise ValueError('Nonfinite research predictions')
    return merged


def _sub_labels(labels,ids):return tuple(a[torch.as_tensor(ids,dtype=torch.long)] for a in labels)


def fit_fold(trunk,features,labels,rows,fold,arm,device,outdir,protocol_sha,start,health_log):
    # Same fit runs, deterministic sampler and view schedule in both arms.
    seed=SEED+100*int(fold.fold_id[-2:])
    heads=new_heads(trunk,arm,seed).to(device)
    heads.train()
    params=[p for p in heads.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0012,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
    ids,views=paired_schedule(rows,fold.fit_indices,STEPS,seed)
    schedule_sha=sha256(ids.tobytes()+views.tobytes()).hexdigest()
    weights=fit_weights(*(_sub_labels(labels,fold.fit_indices)[i] for i in (0,3,4))).to(device)
    checkpoints=[];losses=[]
    for i,(batch,view) in enumerate(zip(ids,views),1):
        _deadline(start)
        feat=features[torch.from_numpy(batch),torch.from_numpy(view)].to(device)
        target=tuple(a.to(device) for a in _sub_labels(labels,batch))
        loss,parts=localizer_loss(heads(feat),*target,weights)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite native research loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,2.5,error_if_nonfinite=True)
        opt.step();sched.step()
        if i%CHECKPOINT_EVERY==0:
            if device.type=='cuda':torch.cuda.synchronize(device)
            _deadline(start);telemetry=health();health_log.append({'fold':fold.fold_id,'arm':arm,'step':i,**telemetry})
            meta={'schema':SCHEMA,'arm':arm,'fold':fold.fold_id,'step':i,'protocol_sha256':protocol_sha,
                  'synthetic_checkpoint_sha256':SYNTHETIC_SHA256,'schedule_sha256':schedule_sha,'runtime_release':False,
                  'causal_verifier_trained':False,'intermediate_not_for_holdout':True}
            name=f'{fold.fold_id}_{arm}_step_{i:03d}.pt';pin=save_heads(outdir/name,heads.state_dict(),meta)
            checkpoints.append({'file':name,'sha256':pin,'step':i})
            losses.append({'step':i,'total':float(loss.detach().cpu()),'gradient_norm':float(norm.detach().cpu()),
                           **{k:float(v.detach().cpu()) for k,v in parts.items()}})
    _deadline(start);pred=predict_features(heads,features,fold.dev_indices,device);_deadline(start)
    dev_labels=_sub_labels(labels,fold.dev_indices);raw=score_predictions(pred,*dev_labels)
    dev_groups={}
    for rid in fold.dev_run_ids:
        loc=[i for i,j in enumerate(fold.dev_indices) if rows[j]['run_id']==rid]
        dev_groups[rid]=score_predictions({k:v[loc] for k,v in pred.items()},*(x[loc] for x in dev_labels))
    state={k:v.detach().cpu().clone() for k,v in heads.state_dict().items()};_deadline(start)
    return state,pred,{'fold':fold.fold_id,'arm':arm,'fit_run_ids':list(fold.fit_run_ids),'dev_run_ids':list(fold.dev_run_ids),
                      'schedule_sha256':schedule_sha,'steps':STEPS,'trainable_parameters':sum(p.numel() for p in params),
                      'checkpoints':checkpoints,'losses':losses,'dev_raw':raw,'dev_raw_per_run':dev_groups}


def _oof_scatter(pieces:dict,used:set[int],indices,pred):
    if used&set(indices):raise ValueError('Duplicate OOF assignment')
    used.update(indices)
    for k,v in pred.items():
        if k not in pieces:pieces[k]=torch.empty((24,*v.shape[1:]),dtype=v.dtype)
        pieces[k][list(indices)]=v


def _fit_authorized_dataset(dataset,output:Path,protocol_sha:str,*,worker_authority=None):
    """Internal optimizer after private START and external complete report verification."""
    if worker_authority is not _WORKER_AUTHORITY:raise ValueError('Dedicated authorized worker required before optimizer/CUDA')
    ensure_train_only(dataset)
    output=output.resolve()
    if output.parent!=OUT.resolve() or not output.name.startswith('native_whole4_localizer_') or output.exists():
        raise ValueError('Fresh scoped research output required; never default vision.pt')
    start=time.perf_counter();health_log=[]
    initial=health()
    if initial['utilization_percent']>35 or initial['memory_used_mib']>6000:raise RuntimeError('Local GPU not quiet for bounded fit')
    _deadline(start)
    if not torch.cuda.is_available():raise RuntimeError('Approved local CUDA required; no silent provider/CPU training substitution')
    torch.set_num_threads(1);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    device=torch.device('cuda');_deadline(start)
    health_log.append({'phase':'pre',**initial});output.mkdir(exist_ok=False)
    # A run directory denotes an attempted fit. Partial candidates cannot be
    # used by heldout evaluator: complete frozen manifest below is mandatory.
    write_new(output/'fit_attempt.json',{'schema':SCHEMA,'protocol_sha256':protocol_sha,'dataset_provenance':dataset.provenance,
        'complete':False,'heldout_accessed':False,'training_authorized_by_report':False,'runtime_release':False})
    trunk=load_fixed_synthetic().to(device,memory_format=torch.channels_last);_deadline(start)
    features=cache_train_features(trunk,dataset.arrays[0],device)
    trunk=trunk.to('cpu');torch.cuda.empty_cache();_deadline(start)
    labels=tuple(torch.from_numpy(np.asarray(a).copy()) for a in dataset.arrays[1:])
    records=[];oof={arm:{} for arm in ARMS};used={arm:set() for arm in ARMS};frozen=[]
    for fold in dataset.folds:
        for arm in ARMS:
            _deadline(start)
            state,pred,record=fit_fold(trunk,features,labels,dataset.rows,fold,arm,device,output,protocol_sha,start,health_log)
            records.append(record);_oof_scatter(oof[arm],used[arm],fold.dev_indices,pred)
            if fold.fold_id==FINAL_FOLD:
                # Final fixed model never sees these calibration labels during fit.
                # Freeze both arms now, no selection based on calibration or later OOF.
                run_ids=[dataset.rows[i]['run_id'] for i in fold.dev_indices]
                gates=calibrate(pred,*_sub_labels(labels,fold.dev_indices),run_ids)
                metadata={'schema':SCHEMA,'arm':arm,'primary':arm==PRIMARY_ARM,'final_fit_fold':FINAL_FOLD,'fit_run_ids':list(fold.fit_run_ids),
                          'calibration_run_ids':list(fold.dev_run_ids),'protocol_sha256':protocol_sha,'synthetic_checkpoint_sha256':SYNTHETIC_SHA256,
                          'dataset_provenance':dataset.provenance,'calibration_gates':gates,'heldout_accessed':False,'refit_after_calibration':False,
                          'causal_verifier_trained':False,'runtime_release':False,'deployment_qualified':False}
                name=f'frozen_{arm}.pt';pin=save_heads(output/name,state,metadata);_deadline(start)
                frozen.append({'arm':arm,'file':name,'sha256':pin,'fit_run_ids':list(fold.fit_run_ids),'calibration_run_ids':list(fold.dev_run_ids),
                               'calibration_gates':gates,'calibration_metrics':score_predictions(pred,*_sub_labels(labels,fold.dev_indices),gates)})
            del state;torch.cuda.empty_cache()
    if any(used[a]!=set(range(24)) for a in ARMS) or len(frozen)!=len(ARMS):raise RuntimeError('Paired OOF/final inventory incomplete')
    for fold in dataset.folds:
        pair=[r for r in records if r['fold']==fold.fold_id]
        if len(pair)!=2 or pair[0]['schedule_sha256']!=pair[1]['schedule_sha256'] or pair[0]['trainable_parameters']!=pair[1]['trainable_parameters']:
            raise RuntimeError('Paired schedule or parameter budget drift')
    _deadline(start);health_log.append({'phase':'post',**health()});_deadline(start)
    report={'schema':SCHEMA,'complete':True,'protocol_sha256':protocol_sha,'dataset_provenance':dataset.provenance,
            'primary_arm':PRIMARY_ARM,'final_fit_fold':FINAL_FOLD,'frozen_candidates':frozen,'paired_oof_runs':records,
            'pooled_oof_descriptive':{arm:score_predictions(pred,*labels) for arm,pred in oof.items()},'oof_used_for_selection':False,
            'heldout_accessed':False,'heldout_used_for_selection':False,'runtime_release':False,'deployment_qualified':False,
            'causal_verifier_trained':False,'refit_after_calibration':False,'health':health_log,'seconds':time.perf_counter()-start}
    _deadline(start);write_new(output/'frozen_fit_report.json',report);_deadline(start)
    return report


def _output_scope(output:Path,*,worker:bool=False)->tuple[Path,Path]:
    out=output.absolute();log=out.with_name(out.name+'.supervisor.log')
    if out.resolve()!=out or out.parent!=OUT.resolve() or not out.name.startswith('native_whole4_localizer_') or out.exists() or log.resolve()!=log:
        raise ValueError('Fresh direct scoped training output required')
    if worker:
        st=log.lstat()
        if not stat.S_ISREG(st.st_mode) or log.is_symlink() or getattr(st,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0):
            raise ValueError('Training worker requires ordinary exact parent reservation')
    elif log.exists():raise FileExistsError('Training attempt ID already reserved')
    return out,log


def _exact_job(process):
    from openskydive.duplex.wgc_owned_provider import WindowsKillOnCloseJob
    return WindowsKillOnCloseJob(process)


def _bounded_wait(process,seconds):
    from openskydive.duplex.passive_scene_tk import wait_owned_child
    return wait_owned_child(process,seconds)


def _terminate_exact(process):
    if process.poll() is None:
        process.terminate()
        try:process.wait(timeout=1)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=1)


def fit_research(aggregate_report:Path,aggregate_sha:str,output:Path,protocol_sha:str,*,execute:bool=False):
    # Public parent revalidates external pins and complete audited aggregate
    # before any child/CUDA probe; no holdout access in either process.
    if execute is not True:raise ValueError('Explicit actual native research fit opt-in required')
    validate_protocol(protocol_sha)
    data=train_data(aggregate_report,aggregate_sha);del data
    if os.name!='nt':raise ValueError('Exact Windows training worker supervision required')
    out,logfile=_output_scope(output)
    base=Path(sys._base_executable).resolve()
    if not base.is_file() or base.name.casefold()!='python.exe':raise RuntimeError('Direct base training interpreter unavailable')
    token=uuid.uuid4().hex
    env=dict(os.environ);env.update({'PYTHONPATH':os.pathsep.join((str(ROOT),sysconfig.get_path('purelib'))),
        'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'OPENSKYDIVE_NATIVE_TRAIN_WORKER_TOKEN':token})
    cmd=[str(base),'-m','tools.duplex_native_train','--execute-native-training','--aggregate-report',str(aggregate_report.resolve()),
         '--aggregate-report-sha256',aggregate_sha,'--protocol-sha256',protocol_sha,'--output',str(out),
         '--worker-parent',str(os.getpid()),'--worker-token',token]
    with logfile.open('xb') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                                 close_fds=True,creationflags=subprocess.CREATE_NO_WINDOW)
        job=None
        try:
            # Child waits for private START and cannot enter loader/GPU work
            # until attached to the exact private kill-on-close Job.
            job=_exact_job(process)
            if process.stdin is None:raise RuntimeError('Missing private training start pipe')
            process.stdin.write(f'START {token}\n'.encode('ascii'));process.stdin.flush();process.stdin.close()
            rc,timed=_bounded_wait(process,MAX_SUPERVISOR_SECONDS)
        except BaseException:
            if process.stdin is not None and not process.stdin.closed:process.stdin.close()
            _terminate_exact(process);raise
        finally:
            if job is not None:job.close()
    if process.poll()!=rc:raise RuntimeError('Exact training worker exit status not proven')
    frozen_report=out/'frozen_fit_report.json';eligible=False
    if rc==0 and not timed:
        if not frozen_report.is_file():raise RuntimeError('Worker returned success without complete freeze report')
        if frozen_report.resolve()!=frozen_report.absolute() or frozen_report.stat().st_size>10_000_000:raise ValueError('Invalid frozen worker report path/size')
        report=json.loads(frozen_report.read_bytes(),object_pairs_hook=_pairs)
        provenance=report.get('dataset_provenance',{});seconds=report.get('seconds')
        if (report.get('schema')!=SCHEMA or report.get('complete') is not True or report.get('protocol_sha256')!=protocol_sha or
            report.get('primary_arm')!=PRIMARY_ARM or report.get('final_fit_fold')!=FINAL_FOLD or
            any(report.get(k) is not False for k in ('heldout_accessed','heldout_used_for_selection','oof_used_for_selection','runtime_release',
                  'deployment_qualified','causal_verifier_trained','refit_after_calibration')) or
            (provenance.get('registry_sha256'),provenance.get('source_bundle_sha256'),provenance.get('helper_sha256'),provenance.get('group_plan_sha256'),provenance.get('aggregate_report_sha256'))!=(
                REGISTRY_SHA,SOURCE_BUNDLE_SHA,HELPER_SHA,GROUP_PLAN_SHA,aggregate_sha) or
            provenance.get('heldout_accessed') is not False or provenance.get('heldout_files_opened')!=0 or
            provenance.get('heldout_used_for_selection') is not False or provenance.get('passive_localization_only') is not True or
            provenance.get('causal_action_pairs')!=0 or provenance.get('causal_receipt_pairs')!=0 or
            type(seconds) not in (float,int) or not math.isfinite(seconds) or not 0<=seconds<=MAX_RUN_SECONDS):
            raise ValueError('Worker complete freeze report not bound to authorized research fit')
        candidates=report.get('frozen_candidates',[])
        if not isinstance(candidates,list) or [x.get('arm') for x in candidates]!=list(ARMS):raise ValueError('Incomplete paired candidate freeze')
        for x in candidates:
            name=f'frozen_{x["arm"]}.pt';candidate=out/name
            if x.get('file')!=name or not _sha(x.get('sha256')) or candidate.resolve()!=candidate.absolute() or digest(candidate)!=x['sha256']:
                raise ValueError('Frozen candidate file/hash mismatch at supervisor close')
        write_new(out/'supervisor_receipt.json',{'schema':'duplex_native_fit_supervisor_receipt_v1','fit_report_sha256':digest(frozen_report),
            'supervisor_log_sha256':digest(logfile),'protocol_sha256':protocol_sha,'aggregate_report_sha256':aggregate_sha,
            'exit_code':0,'outer_timeout':False,'exact_job_closed':True,'heldout_accessed':False,'runtime_release':False})
        eligible=True
    return {'exit_code':rc,'outer_timeout':timed,'frozen_fit_report':frozen_report.is_file(),'supervisor_receipt':eligible}


def run_fit_worker(args):
    if (not args.execute_native_training or args.worker_parent!=os.getppid() or not args.worker_token
        or args.worker_token!=os.environ.pop('OPENSKYDIVE_NATIVE_TRAIN_WORKER_TOKEN',None)):
        raise ValueError('Training worker requires exact owning supervisor')
    _output_scope(args.output,worker=True)
    if sys.stdin.readline(128)!=f'START {args.worker_token}\n':raise ValueError('Missing exact training START from custodian')
    validate_protocol(args.protocol_sha256)
    data=train_data(args.aggregate_report,args.aggregate_report_sha256)
    return _fit_authorized_dataset(data,args.output,args.protocol_sha256,worker_authority=_WORKER_AUTHORITY)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aggregate-report',required=True,type=Path);p.add_argument('--aggregate-report-sha256',required=True)
    p.add_argument('--protocol-sha256',required=True);p.add_argument('--output',type=Path)
    p.add_argument('--execute-native-training',action='store_true');p.add_argument('--metadata-preflight-only',action='store_true')
    p.add_argument('--worker-parent',type=int,help=argparse.SUPPRESS);p.add_argument('--worker-token',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.execute_native_training==a.metadata_preflight_only:p.error('Choose exactly one explicit mode; no implicit training')
    if a.metadata_preflight_only:
        if a.worker_parent is not None or a.worker_token is not None:p.error('Unexpected training worker flags')
        validate_protocol(a.protocol_sha256)
        data=train_data(a.aggregate_report,a.aggregate_report_sha256)
        print(json.dumps({'complete_candidate_train_records':len(data.rows),'heldout_accessed':False,'training_started':False,'group_fold_count':len(data.folds)}))
    else:
        if a.output is None:p.error('Explicit fresh scoped output required')
        if a.worker_parent is None and a.worker_token is None:
            result=fit_research(a.aggregate_report,a.aggregate_report_sha256,a.output,a.protocol_sha256,execute=True)
            print('NATIVE_LOCALIZER_SUPERVISOR '+json.dumps(result),flush=True)
            raise SystemExit(70 if result['outer_timeout'] else result['exit_code'])
        report=run_fit_worker(a)
        print('NATIVE_LOCALIZER_WORKER '+json.dumps({'complete':report['complete'],'primary_arm':report['primary_arm'],'heldout_accessed':False,'runtime_release':False}),flush=True)


if __name__=='__main__':main()
