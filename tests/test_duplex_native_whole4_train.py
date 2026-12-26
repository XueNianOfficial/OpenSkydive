"""CPU-only tensors/fake metadata for prospective native localizer. No actual fit."""
from types import SimpleNamespace
from pathlib import Path
import math,json
import numpy as np
import torch
from torch import nn
import pytest

from openskydive.duplex import ARENA_SHAPE,TARGETS,FOREGROUND_APPS,STATES
from openskydive.duplex.model import GRID_H,GRID_W,STRIDE,HALF_STRIDE
from openskydive.duplex.native_whole4_train import (
    ARMS,PRIMARY_ARM,FINAL_FOLD,SEED,STEPS,HEAD_NAMES,SYNTHETIC_CHECKPOINT,SYNTHETIC_SHA256,
    ResearchHeads,policy,digest,paired_schedule,photometric_view,fit_weights,build_dense_targets,
    localizer_loss,decode_output,strict_correct,calibrate,apply_gate,score_predictions,exact_lower,
    DISABLED_THRESHOLD,
)
from tools import duplex_native_train as entry
from tools.duplex_native_train_data import GroupFold


def test_fixed_research_policy_and_synthetic_artifact_hash_only():
    p=policy()
    assert p['arms']==list(ARMS) and p['primary_arm']==PRIMARY_ARM=='transfer_heads' and FINAL_FOLD=='cv01'
    assert p['calibration']['runtime_release'] is False and p['calibration']['training_release'] is False
    assert p['causal_verifier_trained'] is False and p['runtime_default_promoted'] is False
    if SYNTHETIC_CHECKPOINT.is_file():assert digest(SYNTHETIC_CHECKPOINT)==SYNTHETIC_SHA256


def rows24():
    return tuple({'run_id':f'wgc-whole4-candidate-v1-train-{i//4+1:02d}-run',
                  'rgb_sha256':f'{i+1:064x}','fold':'train','spec':{'split':'train'}} for i in range(24))


def test_reproducible_paired_run_schedule_equal_groups_and_views():
    rows=rows24();idx=tuple(range(8,24))
    a,v=paired_schedule(rows,idx,STEPS,SEED)
    b,w=paired_schedule(rows,idx,STEPS,SEED)
    assert a.shape==v.shape==(STEPS,4) and np.array_equal(a,b) and np.array_equal(v,w)
    assert set(v.flatten())=={0,1}
    for row in a:
        assert len({rows[i]['run_id'] for i in row})==4
    for k in range(0,STEPS,4):assert len(set(a[k:k+4].flatten()))==16
    assert not np.array_equal(a,paired_schedule(rows,idx,STEPS,SEED+1)[0])
    with pytest.raises(ValueError):paired_schedule(rows,idx[:-1],STEPS,SEED)


def test_photometric_view_fixed_and_only_copy():
    rgb=torch.arange(2*6*7*3,dtype=torch.int64).remainder(256).to(torch.uint8).reshape(2,6,7,3)
    old=rgb.clone()
    a=photometric_view(rgb);b=photometric_view(rgb)
    assert torch.equal(a,b) and torch.equal(rgb,old) and a.dtype==torch.uint8 and a.shape==rgb.shape
    assert not torch.equal(a,rgb)


def labels(n=4):
    t=len(TARGETS);pres=torch.zeros(n,t,dtype=torch.bool);xy=torch.full((n,t,2),-1.);boxes=torch.zeros(n,t,4)
    for j in range(n):pres[j,j]=True;xy[j,j]=torch.tensor([60.,60.]);boxes[j,j]=torch.tensor([54.,54.,66.,66.])
    fg=torch.arange(n)%len(FOREGROUND_APPS);st=torch.arange(n)%len(STATES)
    return pres,xy,boxes,fg,st


def fake_out(n=4,neg=0.):
    t=len(TARGETS)
    return {'target_logits':torch.full((n,t,GRID_H,GRID_W),neg,requires_grad=True),
            'offsets':torch.zeros(n,t,2,GRID_H,GRID_W,requires_grad=True),
            'fg_logits':torch.zeros(n,len(FOREGROUND_APPS),requires_grad=True),
            'state_logits':torch.zeros(n,len(STATES),requires_grad=True)}


def test_true_absent_hard_negative_loss_and_no_absent_offset_grad():
    lab=labels();pr,xy,boxes,fg,st=lab;w=fit_weights(pr,fg,st)
    out=fake_out(neg=-4.);loss,parts=localizer_loss(out,*lab,w)
    assert torch.isfinite(loss) and all(torch.isfinite(x) for x in parts.values())
    loss.backward();assert torch.isfinite(out['target_logits'].grad).all() and torch.isfinite(out['offsets'].grad).all()
    assert not out['offsets'].grad[~pr].any()
    bad=fake_out(neg=3.);bad_loss,bad_parts=localizer_loss(bad,*lab,w)
    assert bad_parts['hard_negative_focal']>parts['hard_negative_focal'] and torch.isfinite(bad_loss)
    assert (w.target_positive[pr.sum(0)==0]==0).all() and w.target_absent.min()>=.5


def test_offset_and_roi_penalty_reject_wrong_localization():
    lab=labels();pr,xy,boxes,fg,st=lab;w=fit_weights(pr,fg,st)
    out=fake_out();_,base=localizer_loss(out,*lab,w)
    with torch.no_grad():
        out['offsets'][:, :, 0, :, :]=14
    _,wrong=localizer_loss(out,*lab,w)
    assert wrong['roi']>base['roi'] and wrong['offset']>base['offset']
    heat,_,mask,_,_=build_dense_targets(pr,xy)
    assert (heat.flatten(2).max(2).values[pr]==1).all() and not mask[~pr].any()


def test_frozen_batchnorm_running_stats_and_affine_in_both_head_shapes():
    fake=SimpleNamespace(
       heatmap_head=nn.Sequential(nn.Conv2d(2,2,1),nn.BatchNorm2d(2)),
       offset_head=nn.Sequential(nn.Conv2d(2,2,1),nn.BatchNorm2d(2)),
       summary_proj=nn.Sequential(nn.Linear(4,3),nn.LayerNorm(3)),
       fg_head=nn.Linear(3,9),state_head=nn.Linear(3,5))
    heads=ResearchHeads(fake);heads.train()
    for m in heads.modules():
        if isinstance(m,nn.modules.batchnorm._BatchNorm):
            assert not m.training and not m.weight.requires_grad and not m.bias.requires_grad
    assert heads.fg_head.weight.requires_grad and heads.summary_proj[0].weight.requires_grad
    assert all(name.split('.')[0] in HEAD_NAMES for name,_ in heads.named_parameters())


def test_decode_peak_separation_excludes_local_neighbor_and_coords():
    n=1;t=len(TARGETS);out=fake_out(n,neg=-7.)
    with torch.no_grad():
        out['target_logits'][0,0,3,4]=8
        out['target_logits'][0,0,3,5]=7.9 # local neighbor suppressed
        out['target_logits'][0,0,9,9]=0.0
        out['offsets'][0,0,0,3,4]=2
        out['offsets'][0,0,1,3,4]=-3
        out['fg_logits'][0,0]=6;out['state_logits'][0,0]=6
    p=decode_output(out)
    assert p['margins'][0,0]>.49
    assert p['coords'][0,0].tolist()==[4*STRIDE+HALF_STRIDE+2,3*STRIDE+HALF_STRIDE-3]
    assert p['fg'][0]==0 and p['state'][0]==0


def calibration_fixture():
    n=8;t=len(TARGETS)
    pr=torch.zeros(n,t,dtype=torch.bool);xy=torch.full((n,t,2),-1.);boxes=torch.zeros(n,t,4)
    # target0 correct present in both runs; target1 always present (no true negatives);
    # target2 only first run; target3 absent false positives same confidence.
    pr[[0,1,4,5],0]=True;pr[:,1]=True;pr[:4,2]=True;pr[[0,1,4,5],3]=True
    xy[pr]=torch.tensor([100.,100.]);boxes[pr]=torch.tensor([92.,92.,108.,108.])
    coords=torch.full((n,t,2),100.);scores=torch.zeros(n,t);scores[pr]=.97;scores[:,3]=.97
    margins=torch.full_like(scores,.5)
    fg=torch.tensor([0,0,1,1,0,0,1,1]);st=fg.clone();hi=torch.full((n,),.97);margin=torch.full((n,),.7)
    pred={'coords':coords,'scores':scores,'margins':margins,'fg':fg.clone(),'fg_scores':hi.clone(),'fg_margin':margin.clone(),
          'state':st.clone(),'state_scores':hi.clone(),'state_margin':margin.clone()}
    groups=['r1']*4+['r2']*4
    return pred,pr,xy,boxes,fg,st,groups


def test_group_calibration_uses_true_negatives_and_strict_abstention():
    pred,pr,xy,boxes,fg,st,groups=calibration_fixture()
    gates=calibrate(pred,pr,xy,boxes,fg,st,groups)
    t=gates['targets']
    assert t[TARGETS[0]]['enabled'] and t[TARGETS[0]]['accepted']==4 and t[TARGETS[0]]['accepted_run_groups']==2
    assert t[TARGETS[0]]['one_sided_95_lower']<.5
    for i in (1,2,3):
        assert not t[TARGETS[i]]['enabled'] and t[TARGETS[i]]['threshold']==DISABLED_THRESHOLD
    acc,fa,sa=apply_gate(pred,gates)
    assert int(acc.sum())==4 and fa.all() and sa.all()
    report=score_predictions(pred,pr,xy,boxes,fg,st,gates)
    assert report['calibrated_research']['joint_false_accepted']==0
    assert report['calibrated_research']['joint_accepted']==4 and not report['calibrated_research']['runtime_release']


def test_wrong_roi_or_wrong_state_gate_cannot_claim_success():
    pred,pr,xy,boxes,fg,st,groups=calibration_fixture()
    pred['coords'][0,0]=torch.tensor([500.,500.])
    gates=calibrate(pred,pr,xy,boxes,fg,st,groups)
    assert not gates['targets'][TARGETS[0]]['enabled']
    correct,_,inside=strict_correct(pred,pr,xy,boxes);assert not correct[0,0] and not inside[0,0]
    pred,pr,xy,boxes,fg,st,groups=calibration_fixture();pred['state'][0]=1
    gates=calibrate(pred,pr,xy,boxes,fg,st,groups)
    assert not gates['state'][STATES[1]]['enabled']
    gates['runtime_release']=True
    with pytest.raises(ValueError):apply_gate(pred,gates)


def test_calibration_rejects_one_run_or_partial_and_unfrozen_threshold():
    pred,pr,xy,boxes,fg,st,groups=calibration_fixture()
    with pytest.raises(ValueError):calibrate(pred,pr,xy,boxes,fg,st,['r1']*8)
    gates=calibrate(pred,pr,xy,boxes,fg,st,groups)
    gates['targets'][TARGETS[0]]['threshold']=-1
    with pytest.raises(ValueError):apply_gate(pred,gates)
    assert exact_lower(3,3)==pytest.approx(.05**(1/3),abs=1e-10)
    assert exact_lower(0,4)==0


def fake_dataset():
    rows=rows24();folds=[]
    for i in range(3):
        dev=tuple(range(i*8,i*8+8));fit=tuple(j for j in range(24) if j not in dev)
        folds.append(GroupFold(f'cv{i+1:02d}',fit,dev,tuple(sorted({rows[j]['run_id'] for j in fit})),tuple(sorted({rows[j]['run_id'] for j in dev}))))
    arrays=(np.broadcast_to(np.uint8(0),(24,*ARENA_SHAPE)),np.zeros((24,len(TARGETS)),bool),np.zeros((24,len(TARGETS),2),np.float32),
            np.zeros((24,len(TARGETS),4),np.float32),np.zeros(24,np.int64),np.zeros(24,np.int64))
    pr={'registry_sha256':entry.REGISTRY_SHA,'source_bundle_sha256':entry.SOURCE_BUNDLE_SHA,'helper_sha256':entry.HELPER_SHA,
        'group_plan_sha256':entry.GROUP_PLAN_SHA,'heldout_accessed':False,'heldout_files_opened':0,'heldout_used_for_selection':False,
        'training_authorized':False,'heldout_records_committed':24,'train_records':24,'train_runs':6,
        'causal_action_pairs':0,'causal_receipt_pairs':0,'passive_localization_only':True}
    return SimpleNamespace(arrays=arrays,rows=rows,folds=tuple(folds),provenance=pr)


@pytest.mark.parametrize('mutation',['valid','heldout','leak','duplicate','wrong_group','incomplete'])
def test_train_only_metadata_gate_before_any_cuda(mutation,monkeypatch,tmp_path):
    data=fake_dataset()
    if mutation=='heldout':data.provenance['heldout_files_opened']=1
    elif mutation=='leak':data.rows[0]['fold']='val'
    elif mutation=='duplicate':data.rows[1]['rgb_sha256']=data.rows[0]['rgb_sha256']
    elif mutation=='wrong_group':data.folds=tuple(reversed(data.folds))
    elif mutation=='incomplete':data.provenance['train_records']=8
    if mutation=='valid':
        entry.ensure_train_only(data);return
    monkeypatch.setattr(torch.cuda,'is_available',lambda:(_ for _ in ()).throw(AssertionError('CUDA probe on invalid data')))
    with pytest.raises(ValueError):entry._fit_authorized_dataset(data,tmp_path/'unused','a'*64,worker_authority=entry._WORKER_AUTHORITY)
    assert not (tmp_path/'unused').exists()


def test_frozen_research_heads_file_no_overwrite_and_oof_duplicate_rejected(tmp_path):
    p=tmp_path/'candidate.pt';pin=entry.save_heads(p,{'heatmap_head.foo':torch.tensor([1.])},{'runtime_release':False})
    assert pin==digest(p)
    c=torch.load(p,map_location='cpu',weights_only=True)
    assert c['metadata']['runtime_release'] is False and len(c['heads'])==1
    with pytest.raises(FileExistsError):entry.save_heads(p,{}, {})
    pieces={};used=set();entry._oof_scatter(pieces,used,(0,),{'a':torch.tensor([1.])})
    with pytest.raises(ValueError):entry._oof_scatter(pieces,used,(0,),{'a':torch.tensor([2.])})



def test_public_fit_requires_external_aggregate_before_optimizer(monkeypatch,tmp_path):
    calls=[]
    def fake_protocol(pin):calls.append(('protocol',pin))
    def reject_aggregate(path,pin):calls.append(('aggregate',pin));raise ValueError('incomplete independent registry')
    monkeypatch.setattr(entry,'validate_protocol',fake_protocol);monkeypatch.setattr(entry,'train_data',reject_aggregate)
    monkeypatch.setattr(entry,'_fit_authorized_dataset',lambda *a:(_ for _ in ()).throw(AssertionError('fit attempted')))
    out=tmp_path/'unused'
    with pytest.raises(ValueError):entry.fit_research(tmp_path/'aggregate.json','b'*64,out,'a'*64)
    assert not calls
    with pytest.raises(ValueError,match='incomplete independent registry'):entry.fit_research(tmp_path/'aggregate.json','b'*64,out,'a'*64,execute=True)
    assert calls==[('protocol','a'*64),('aggregate','b'*64)] and not out.exists()



def test_mock_paired_optimizer_schedule_checkpoint_and_no_actual_model(tmp_path,monkeypatch):
    """Four optimizer updates on artificial parameter tensors only."""
    class FakeHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.heat=nn.Parameter(torch.zeros(1,len(TARGETS),GRID_H,GRID_W))
            self.off=nn.Parameter(torch.zeros(1,len(TARGETS),2,GRID_H,GRID_W))
            self.fg=nn.Parameter(torch.zeros(1,len(FOREGROUND_APPS)))
            self.st=nn.Parameter(torch.zeros(1,len(STATES)))
        def forward(self,feat):
            b=len(feat)
            return {'target_logits':self.heat.expand(b,-1,-1,-1),
                    'offsets':self.off.expand(b,-1,-1,-1,-1),
                    'fg_logits':self.fg.expand(b,-1),'state_logits':self.st.expand(b,-1)}
    monkeypatch.setattr(entry,'new_heads',lambda *a:FakeHead())
    monkeypatch.setattr(entry,'STEPS',4);monkeypatch.setattr(entry,'CHECKPOINT_EVERY',2)
    monkeypatch.setattr(entry,'health',lambda:{'fake_cpu_fixture':True})
    dataset=fake_dataset();group=dataset.folds[0];features=torch.zeros(24,2,1,1,1)
    pr,xy,boxes,fg,st=labels(24)
    # labels() gives one positive per artificial scene; no real capture data.
    reports=[]
    import time
    for arm in ARMS:
        state,pred,report=entry.fit_fold(None,features,(pr,xy,boxes,fg,st),dataset.rows,group,arm,torch.device('cpu'),tmp_path,'a'*64,time.perf_counter(),[])
        assert len(pred['scores'])==8 and report['steps']==4 and len(report['checkpoints'])==2 and len(report['dev_raw_per_run'])==2
        assert len(state)==4
        reports.append(report)
    assert reports[0]['schedule_sha256']==reports[1]['schedule_sha256'] and reports[0]['trainable_parameters']==reports[1]['trainable_parameters']
    assert len(list(tmp_path.glob('*.pt')))==4


def test_reinit_rng_deterministic_and_no_trunk_trainable_side_effect(monkeypatch):
    import openskydive.duplex.native_whole4_train as module
    class FakeSource(nn.Module):
        def __init__(self):
            super().__init__()
            self.heatmap_head=nn.Sequential(nn.Conv2d(2,2,1),nn.BatchNorm2d(2))
            self.offset_head=nn.Sequential(nn.Conv2d(2,2,1),nn.BatchNorm2d(2))
            self.summary_proj=nn.Sequential(nn.Linear(4,3),nn.LayerNorm(3))
            self.fg_head=nn.Linear(3,9);self.state_head=nn.Linear(3,5);self.trunk=nn.Linear(2,2)
    source=FakeSource().requires_grad_(False)
    monkeypatch.setattr(module,'SpatialBackbone',FakeSource)
    a=module.new_heads(source,'reinit_heads',33);b=module.new_heads(source,'reinit_heads',33)
    t=module.new_heads(source,'transfer_heads',33)
    assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict())
    assert sum(p.numel() for p in a.parameters() if p.requires_grad)==sum(p.numel() for p in t.parameters() if p.requires_grad)
    assert all(not p.requires_grad for p in source.parameters()) and not hasattr(a,'trunk') and not hasattr(t,'trunk')



def test_mock_full_orchestrator_freezes_only_cv01_both_arms_without_holdout_or_gpu(tmp_path,monkeypatch):
    data=fake_dataset();monkeypatch.setattr(entry,'OUT',tmp_path)
    # Every GPU/model operation is replaced by a fake. No real CUDA probe,
    # feature extraction, training array capture or model state is used here.
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'manual_seed_all',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda *a:None)
    monkeypatch.setattr(entry,'health',lambda:{'utilization_percent':0,'memory_used_mib':0,'fake_cpu_only':True})
    class FakeTrunk:
        def to(self,*a,**k):return self
    monkeypatch.setattr(entry,'load_fixed_synthetic',lambda:FakeTrunk())
    monkeypatch.setattr(entry,'cache_train_features',lambda *a:torch.zeros(24,2,1,1,1))
    calls=[]
    def fake_fold(trunk,features,labels,rows,fold,arm,device,outdir,protocol_sha,start,health_log):
        calls.append((fold.fold_id,arm))
        n=len(fold.dev_indices);pred={'coords':torch.zeros(n,len(TARGETS),2),'scores':torch.zeros(n,len(TARGETS)),
             'margins':torch.zeros(n,len(TARGETS)),'fg':torch.zeros(n,dtype=torch.long),'fg_scores':torch.zeros(n),
             'fg_margin':torch.zeros(n),'state':torch.zeros(n,dtype=torch.long),'state_scores':torch.zeros(n),'state_margin':torch.zeros(n)}
        return {'mock_head':torch.tensor([1.])},pred,{'fold':fold.fold_id,'arm':arm,'schedule_sha256':fold.fold_id,
             'trainable_parameters':1,'steps':120}
    monkeypatch.setattr(entry,'fit_fold',fake_fold)
    out=tmp_path/'native_whole4_localizer_mock'
    report=entry._fit_authorized_dataset(data,out,'a'*64,worker_authority=entry._WORKER_AUTHORITY)
    assert calls==[(f,arm) for f in ('cv01','cv02','cv03') for arm in ARMS]
    assert report['complete'] and report['primary_arm']=='transfer_heads' and report['final_fit_fold']=='cv01'
    assert report['heldout_accessed'] is False and report['oof_used_for_selection'] is False and report['refit_after_calibration'] is False
    assert report['runtime_release'] is False and set(report['pooled_oof_descriptive'])==set(ARMS)
    assert len(report['frozen_candidates'])==2
    for x in report['frozen_candidates']:
        cp=torch.load(out/x['file'],map_location='cpu',weights_only=True)
        assert cp['metadata']['fit_run_ids']==list(data.folds[0].fit_run_ids)
        assert cp['metadata']['calibration_run_ids']==list(data.folds[0].dev_run_ids)
        assert cp['metadata']['heldout_accessed'] is False and cp['metadata']['runtime_release'] is False
        assert digest(out/x['file'])==x['sha256'] and cp['metadata']['calibration_gates']['runtime_release'] is False
    assert (out/'frozen_fit_report.json').is_file() and (out/'fit_attempt.json').is_file()
    with pytest.raises(ValueError):entry._fit_authorized_dataset(data,out,'a'*64,worker_authority=entry._WORKER_AUTHORITY)



@pytest.mark.parametrize('mode',['success','timeout','job_denied','missing_report','wrong_flags','too_late','wrong_rc'])
@pytest.mark.skipif(__import__('os').name!='nt',reason='Windows training supervisor fake handles')
def test_exact_training_supervisor_start_after_job_and_receipt_only_clean(tmp_path,monkeypatch,mode):
    import subprocess
    events=[];out=tmp_path/'native_whole4_localizer_supervised';aggregate=tmp_path/'aggregate.json';aggregate.write_text('{}')
    monkeypatch.setattr(entry,'OUT',tmp_path)
    monkeypatch.setattr(entry,'validate_protocol',lambda _:events.append('protocol'))
    monkeypatch.setattr(entry,'train_data',lambda *a:events.append('complete_aggregate') or object())
    class Pipe:
        closed=False
        def write(self,v):events.append(('START',v))
        def flush(self):events.append('flush')
        def close(self):self.closed=True;events.append('pipe_close')
    class Process:
        def __init__(self):self.stdin=Pipe();self.dead=False;self.rc=0
        def poll(self):return self.rc if self.dead else None
        def terminate(self):self.dead=True;events.append('terminate')
        def wait(self,timeout=None):self.dead=True;return 0
    proc=Process()
    def popen(*a,**kw):
        events.append('spawn');return proc
    class Job:
        def close(self):events.append('job_closed')
    def job(p):
        events.append('job_assigned')
        if mode=='job_denied':raise RuntimeError('Job denied')
        return Job()
    def bounded(p,t):
        assert t==entry.MAX_SUPERVISOR_SECONDS
        events.append('wait')
        proc.dead=True;proc.rc=70 if mode=='timeout' else 1 if mode=='wrong_rc' else 0
        if mode=='timeout':return 70,True
        if mode in ('missing_report','wrong_rc'):return 0,False
        out.mkdir()
        candidates=[]
        for arm in ARMS:
            f=out/f'frozen_{arm}.pt';f.write_bytes(arm.encode());candidates.append({'arm':arm,'file':f.name,'sha256':digest(f)})
        provenance=fake_dataset().provenance;provenance['aggregate_report_sha256']='b'*64
        entry.write_new(out/'frozen_fit_report.json',{'schema':entry.SCHEMA,'complete':True,'protocol_sha256':'a'*64,'dataset_provenance':provenance,
            'primary_arm':PRIMARY_ARM,'final_fit_fold':FINAL_FOLD,'heldout_accessed':False,'heldout_used_for_selection':False,'oof_used_for_selection':False,
            'runtime_release':False,'deployment_qualified':False,'causal_verifier_trained':False,'refit_after_calibration':mode=='wrong_flags',
            'seconds':181.0 if mode=='too_late' else 1.0,'frozen_candidates':candidates})
        return 0,False
    monkeypatch.setattr(entry.subprocess,'Popen',popen);monkeypatch.setattr(entry,'_exact_job',job);monkeypatch.setattr(entry,'_bounded_wait',bounded)
    if mode=='job_denied':
        with pytest.raises(RuntimeError,match='Job denied'):entry.fit_research(aggregate,'b'*64,out,'a'*64,execute=True)
        assert not any(isinstance(x,tuple) and x[0]=='START' for x in events) and 'terminate' in events
        assert not out.exists()
    elif mode in ('missing_report','wrong_flags','too_late','wrong_rc'):
        with pytest.raises((RuntimeError,ValueError)):entry.fit_research(aggregate,'b'*64,out,'a'*64,execute=True)
        assert not (out/'supervisor_receipt.json').exists() and 'job_closed' in events
    else:
        result=entry.fit_research(aggregate,'b'*64,out,'a'*64,execute=True)
        start=next(i for i,x in enumerate(events) if isinstance(x,tuple) and x[0]=='START')
        assert events.index('complete_aggregate')<events.index('spawn')<events.index('job_assigned')<start<events.index('wait')<events.index('job_closed')
        receipt=out/'supervisor_receipt.json'
        assert receipt.is_file()==(mode=='success') and result['supervisor_receipt']==(mode=='success')
        if mode=='success':
            saved=json.loads(receipt.read_text(encoding='utf-8'));assert saved['exact_job_closed'] and not saved['outer_timeout'] and saved['fit_report_sha256']==digest(out/'frozen_fit_report.json')
    assert out.with_name(out.name+'.supervisor.log').is_file()
    with pytest.raises((ValueError,FileExistsError)):entry.fit_research(aggregate,'b'*64,out,'a'*64,execute=True)


def test_worker_private_start_before_dataset_or_optimizer(tmp_path,monkeypatch):
    import io,os,sys
    out=tmp_path/'native_whole4_localizer_worker'
    monkeypatch.setattr(entry,'OUT',tmp_path)
    out.with_name(out.name+'.supervisor.log').write_bytes(b'')
    args=SimpleNamespace(execute_native_training=True,worker_parent=os.getppid(),worker_token='private',
        output=out,protocol_sha256='a'*64,aggregate_report=tmp_path/'report.json',aggregate_report_sha256='b'*64)
    calls=[]
    monkeypatch.setattr(entry,'validate_protocol',lambda _:calls.append('protocol'))
    monkeypatch.setattr(entry,'train_data',lambda *a:calls.append('complete_aggregate') or object())
    monkeypatch.setattr(entry,'_fit_authorized_dataset',lambda *a,**k:calls.append('optimizer') or {'complete':True})
    with pytest.raises(ValueError):entry.run_fit_worker(args)
    assert not calls
    monkeypatch.setenv('OPENSKYDIVE_NATIVE_TRAIN_WORKER_TOKEN','private');monkeypatch.setattr(sys,'stdin',io.StringIO('WRONG\n'))
    with pytest.raises(ValueError):entry.run_fit_worker(args)
    assert not calls
    monkeypatch.setenv('OPENSKYDIVE_NATIVE_TRAIN_WORKER_TOKEN','private');monkeypatch.setattr(sys,'stdin',io.StringIO('START private\n'))
    assert entry.run_fit_worker(args)=={'complete':True}
    assert calls==['protocol','complete_aggregate','optimizer']



TRAIN_PROTOCOL_SHA="518cd53f820b4de3b059b36f32d3962bf8c7ce5d0153eb7f102bc29bdb0f687e"


def test_actual_frozen_protocol_source_and_group_binding_cpu_read_only():
    assert len(entry.TRAIN_SOURCE_FILES)==len(set(entry.TRAIN_SOURCE_FILES))==16
    frozen=entry.validate_protocol(TRAIN_PROTOCOL_SHA)
    assert frozen['group_plan_sha256']==entry.GROUP_PLAN_SHA
    assert frozen['registry_sha256']==entry.REGISTRY_SHA and frozen['source_bundle_sha256']==entry.SOURCE_BUNDLE_SHA
    assert frozen['max_actual_fit_wall_seconds']==180. and frozen['outer_supervisor_seconds']==210.
    assert frozen['training_authorized_by_file'] is False and frozen['heldout_read_by_trainer'] is False
    with pytest.raises(ValueError):entry.validate_protocol('a'*64)



def test_direct_private_fit_and_pre_cuda_health_fail_closed(tmp_path,monkeypatch):
    data=fake_dataset();monkeypatch.setattr(entry,'OUT',tmp_path)
    out=tmp_path/'native_whole4_localizer_mock'
    monkeypatch.setattr(torch.cuda,'is_available',lambda:(_ for _ in ()).throw(AssertionError('CUDA probed too soon')))
    with pytest.raises(ValueError,match='Dedicated authorized worker'):entry._fit_authorized_dataset(data,out,'a'*64)
    monkeypatch.setattr(entry,'health',lambda:(_ for _ in ()).throw(RuntimeError('mock telemetry warning')))
    with pytest.raises(RuntimeError,match='mock telemetry warning'):
        entry._fit_authorized_dataset(data,out,'a'*64,worker_authority=entry._WORKER_AUTHORITY)
    assert not out.exists()
