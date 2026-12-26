"""Prospective schema3 passive localizer research (no actions or default model).

Pure scoring/loss/head helpers. The separate CLI is the only actual fit
entrypoint and requires a complete independently audited whole-run corpus.
No model or data is loaded on import. No causal/action/verifier training.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import ARENA_H,ARENA_W,TARGETS,FOREGROUND_APPS,STATES,OUT
from .model import SpatialBackbone,GRID_H,GRID_W,STRIDE,HALF_STRIDE,OFFSET_SCALE

SCHEMA='duplex_wgc_schema3_localizer_research_v1'
SYNTHETIC_DOMAIN='synthetic_canvas_domain_randomized_v1'
SYNTHETIC_CHECKPOINT=OUT/'passive_synthetic_canvas_v1_candidate'/'candidate_step_120.pt'
SYNTHETIC_SHA256='9bdd7ab3889c16c671e7aafdc8eb7395f7eb55e1ff996b555522c19d7df16db6'
SYNTHETIC_PROTOCOL_SHA256='87a252cfc791df6791fa8348b36902cbdebb225d2ddb69ecc547a54e787a630b'
ARMS=('transfer_heads','reinit_heads')
PRIMARY_ARM='transfer_heads'
FINAL_FOLD='cv01'  # predeclared train03..06 fit, train01..02 calibration
SEED=151640
STEPS=120
CHECKPOINT_EVERY=40
VIEW_COUNT=2
THRESHOLDS=(.35,.45,.55,.65,.75,.85,.90,.95,.98)
DISABLED_THRESHOLD=1.01
TARGET_MARGIN=.05
STATE_MARGIN=.10
MIN_TARGET_VISIBLE=3
MIN_TARGET_ABSENT=3
MIN_TARGET_CORRECT_ACCEPT=3
MIN_CONTEXT_CLASS=2
MIN_CONTEXT_CORRECT_ACCEPT=2
MIN_RECALL=.50
HEAD_NAMES=('heatmap_head','offset_head','summary_proj','fg_head','state_head')
SLIDER_MASK=tuple(name.startswith('slider_') for name in TARGETS)


def digest(path:Path)->str:
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def policy()->dict:
    return {'schema':SCHEMA,'arms':list(ARMS),'primary_arm':PRIMARY_ARM,'final_calibration_fold':FINAL_FOLD,
      'seed':SEED,'steps_per_arm_fold':STEPS,'checkpoint_every':CHECKPOINT_EVERY,'views_per_fit_scene':VIEW_COUNT,
      'fit_schedule':'one sample per fit run per step; fixed identical seed/permutation/photometric views',
      'fit_scope':'frozen exact synthetic trunk, BatchNorm buffers and affine frozen; only five prediction heads',
      'comparison_scope':'transfer vs reinitialized heads on identical frozen features, not full-backbone scratch',
      'selection_scope':'all three grouped OOF folds descriptive only; no model selection on calibration or val; final cv01 fit frozen before its calibration; no refit',
      'hard_negative_cells_per_class':16,'weight_clip':[.5,3.0],
      'loss_coefficients':{'positive_focal':1.,'hard_negative_focal':.7,'offset':.45,'roi':.25,'foreground':.75,'state':.75},
      'optimizer':{'name':'AdamW','lr':.0012,'weight_decay':.0001,'cosine_min_lr':.0001,'clip_grad_norm':2.5},
      'calibration':{'candidate_thresholds':list(THRESHOLDS),'disabled_threshold':DISABLED_THRESHOLD,'target_margin':TARGET_MARGIN,
          'context_margin':STATE_MARGIN,'min_visible':MIN_TARGET_VISIBLE,'min_absent':MIN_TARGET_ABSENT,
          'min_correct_target_accept':MIN_TARGET_CORRECT_ACCEPT,'min_context_class_examples':MIN_CONTEXT_CLASS,
          'min_context_correct_accept':MIN_CONTEXT_CORRECT_ACCEPT,'min_positive_negative_and_accepted_run_groups':2,'min_recall':MIN_RECALL,'false_accepts_allowed':0,
          'localization_correct':'present AND in box AND center error <= min(24,max(8,.25*min(w,h))); slider<=8px',
          'training_release':False,'runtime_release':False},
      'holdout_scope':'trainer never loads val pixels/labels; freeze both candidate heads and calibration thresholds before independent one-time val evaluator',
      'causal_verifier_trained':False,'runtime_default_promoted':False}


def load_fixed_synthetic(path:Path=SYNTHETIC_CHECKPOINT)->SpatialBackbone:
    if path.resolve()!=SYNTHETIC_CHECKPOINT.resolve() or not path.is_file() or digest(path)!=SYNTHETIC_SHA256:
        raise ValueError('Synthetic initialization is not the exact frozen candidate')
    cp=torch.load(path,map_location='cpu',weights_only=True)
    if (cp.get('domain')!=SYNTHETIC_DOMAIN or cp.get('native_scope')!='none_synthetic_research_only' or
        cp.get('causal_verifier_trained') is not False or cp.get('step')!=120 or cp.get('protocol_sha256')!=SYNTHETIC_PROTOCOL_SHA256):
        raise ValueError('Synthetic checkpoint scope/provenance mismatch')
    model=SpatialBackbone();model.load_state_dict(cp['backbone'],strict=True)
    model.requires_grad_(False);model.eval()
    return model


class ResearchHeads(nn.Module):
    """Only five localizer/classification heads. No recall/effect/action head."""
    def __init__(self,source:SpatialBackbone):
        super().__init__()
        for name in HEAD_NAMES:setattr(self,name,deepcopy(getattr(source,name)))
        self.requires_grad_(True)
        self._freeze_batchnorm()

    def _freeze_batchnorm(self):
        for m in self.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):
                m.eval()
                if m.affine:
                    m.weight.requires_grad_(False);m.bias.requires_grad_(False)

    def train(self,mode:bool=True):
        super().train(mode);self._freeze_batchnorm();return self

    def forward(self,feat:torch.Tensor)->dict[str,torch.Tensor]:
        b=feat.shape[0]
        h=self.heatmap_head(feat)
        raw=self.offset_head(feat).reshape(b,len(TARGETS),2,GRID_H,GRID_W)
        offsets=torch.tanh(raw)*OFFSET_SCALE
        summary=self.summary_proj(torch.cat((feat.mean((2,3)),feat.amax((2,3))),dim=-1))
        return {'target_logits':h,'offsets':offsets,'fg_logits':self.fg_head(summary),'state_logits':self.state_head(summary)}


def new_heads(trunk:SpatialBackbone,arm:str,seed:int=SEED)->ResearchHeads:
    if arm not in ARMS:raise ValueError('Unknown paired research arm')
    if arm=='transfer_heads':return ResearchHeads(trunk)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fresh=SpatialBackbone()
    return ResearchHeads(fresh)


def _indices(rows:Sequence[dict],indices:Sequence[int])->dict[str,list[int]]:
    groups={}
    for i in indices:
        if type(i) is not int or not 0<=i<len(rows):raise ValueError('Invalid grouped fit index')
        rid=rows[i].get('run_id')
        if not isinstance(rid,str) or not rid:raise ValueError('Missing fit run identity')
        groups.setdefault(rid,[]).append(i)
    if len(groups)!=4 or any(len(v)!=4 or len(set(v))!=4 for v in groups.values()) or len(set(indices))!=16:
        raise ValueError('Fit requires four complete distinct four-scene train runs')
    return groups


def paired_schedule(rows:Sequence[dict],indices:Sequence[int],steps:int=STEPS,seed:int=SEED)->tuple[np.ndarray,np.ndarray]:
    if type(steps) is not int or steps<1:raise ValueError('Positive bounded paired schedule')
    groups=_indices(rows,list(indices))
    rng=np.random.default_rng(seed);ids=[];views=[];pools={}
    for i in range(steps):
        row=[]
        for rid,group in sorted(groups.items()):
            if i%4==0:pools[rid]=rng.permutation(group)
            row.append(int(pools[rid][i%4]))
        ids.append(row);views.append(rng.integers(0,VIEW_COUNT,size=len(row)).tolist())
    return np.asarray(ids,dtype=np.int64),np.asarray(views,dtype=np.int64)


def photometric_view(rgb:torch.Tensor,seed:int=SEED)->torch.Tensor:
    """Fixed mild color-only view, no target/box geometry changes."""
    if rgb.device.type!='cpu' or rgb.dtype!=torch.uint8 or rgb.ndim!=4:raise ValueError('Expected CPU uint8 native RGB')
    gen=torch.Generator(device='cpu').manual_seed(seed)
    shape=(len(rgb),1,1,1)
    scale=torch.rand(shape,generator=gen)*.12+.94
    bias=torch.rand(shape,generator=gen)*12.-6.
    return (rgb.float()*scale+bias).round().clamp_(0,255).to(torch.uint8)


def cache_train_features(model:SpatialBackbone,rgb:np.ndarray,device:torch.device)->torch.Tensor:
    """No fit/adaptation of trunk; per-frame frozen BN and deterministic two views."""
    if rgb.shape!=(24,ARENA_H,ARENA_W,3) or rgb.dtype!=np.uint8:raise ValueError('Exact train-only 24 RGB contract')
    images=torch.from_numpy(np.ascontiguousarray(rgb).copy())
    views=(images,photometric_view(images))
    model.eval();result=[]
    with torch.inference_mode():
        for view in views:
            parts=[]
            for batch in view.split(4):
                feat=model.extract_features(batch.to(device))
                if not torch.isfinite(feat).all():raise ValueError('Nonfinite frozen feature grid')
                parts.append(feat.cpu().contiguous())
            result.append(torch.cat(parts))
    # Construct a normal detached tensor outside inference_mode so optimizer
    # backward may save fixed feature inputs without autograd inference errors.
    return torch.stack(result,dim=1).clone() # sample, view, channels, grid_h, grid_w


def _weights(counts:torch.Tensor)->torch.Tensor:
    counts=counts.float()
    if not torch.isfinite(counts).all() or (counts<0).any():raise ValueError('Invalid class counts')
    nz=counts[counts>0]
    if not len(nz):return torch.zeros_like(counts)
    med=nz.median()
    return torch.where(counts>0,(med/counts.clamp_min(1)).sqrt().clamp(.5,3.),torch.zeros_like(counts))


@dataclass(frozen=True)
class FitWeights:
    target_positive:torch.Tensor
    target_absent:torch.Tensor
    foreground:torch.Tensor
    state:torch.Tensor

    def to(self,device):return FitWeights(*(x.to(device) for x in (self.target_positive,self.target_absent,self.foreground,self.state)))


def fit_weights(present:torch.Tensor,fg:torch.Tensor,state:torch.Tensor)->FitWeights:
    pos=present.bool().sum(0);neg=len(present)-pos
    return FitWeights(_weights(pos),_weights(neg),_weights(torch.bincount(fg.long(),minlength=len(FOREGROUND_APPS))),
                      _weights(torch.bincount(state.long(),minlength=len(STATES))))


def build_dense_targets(present:torch.Tensor,xy:torch.Tensor):
    if xy.shape!=(len(present),len(TARGETS),2) or present.shape!=(len(xy),len(TARGETS)):
        raise ValueError('Malformed target tensors')
    device=xy.device
    gy=torch.arange(GRID_H,device=device,dtype=torch.float32);gx=torch.arange(GRID_W,device=device,dtype=torch.float32)
    yy,xx=torch.meshgrid(gy,gx,indexing='ij');dx=xy[:,:,0,None,None]-(xx*STRIDE+HALF_STRIDE);dy=xy[:,:,1,None,None]-(yy*STRIDE+HALF_STRIDE)
    mask=present.bool().unsqueeze(-1).unsqueeze(-1)
    heat=torch.where(mask,torch.exp(-((dx/STRIDE).square()+(dy/STRIDE).square())/(2*.75**2)),torch.zeros_like(dx))
    col=(xy[:,:,0]/STRIDE).long().clamp(0,GRID_W-1);row=(xy[:,:,1]/STRIDE).long().clamp(0,GRID_H-1)
    bi,ti=torch.where(present.bool())
    heat[bi,ti,row[bi,ti],col[bi,ti]]=1.
    offmask=mask&(dx.abs()<=OFFSET_SCALE-1)&(dy.abs()<=OFFSET_SCALE-1)
    offmask[bi,ti,row[bi,ti],col[bi,ti]]=True
    off=torch.stack((dx.clamp(-OFFSET_SCALE,OFFSET_SCALE),dy.clamp(-OFFSET_SCALE,OFFSET_SCALE)),dim=2)
    return heat,off,offmask,row,col


def _weighted(values:torch.Tensor,weights:torch.Tensor)->torch.Tensor:
    return (values*weights).sum()/weights.sum().clamp_min(1.)


def localizer_loss(out:dict[str,torch.Tensor],present:torch.Tensor,xy:torch.Tensor,boxes:torch.Tensor,
                   fg:torch.Tensor,state:torch.Tensor,w:FitWeights)->tuple[torch.Tensor,dict]:
    present=present.bool()
    heat,off,offmask,row,col=build_dense_targets(present,xy.float())
    logits=out['target_logits'].float()
    prob=logits.sigmoid().clamp(1e-6,1-1e-6)
    positive=heat>=.999
    pl=(-((1-prob).square()*prob.log())*positive).sum((2,3))
    nl=-(prob.square()*torch.log1p(-prob))*(1-heat).pow(4)*(~positive)
    hard=nl.flatten(2).topk(min(16,GRID_H*GRID_W),dim=2,sorted=False).values.mean(2)
    pw=present*w.target_positive;aw=(~present)*w.target_absent
    pos=_weighted(pl,pw)
    # Explicit absent-target hard negatives, separate from within-visible map negatives.
    neg=0.5*_weighted(hard,aw)+0.5*_weighted(hard,pw)
    raw=F.smooth_l1_loss(out['offsets'].float(),off,reduction='none',beta=1.5).sum(2)
    loc=(raw*offmask).sum((2,3))/offmask.sum((2,3)).clamp_min(1)
    offset=_weighted(loc,pw)
    bi=torch.arange(len(present),device=present.device)[:,None];ti=torch.arange(len(TARGETS),device=present.device)[None,:]
    pred=out['offsets'].float().permute(0,1,3,4,2)[bi,ti,row,col]
    center=torch.stack((col*STRIDE+HALF_STRIDE,row*STRIDE+HALF_STRIDE),dim=-1)
    point=center+pred
    outside=(F.relu(boxes[:,:,:2]-point)+F.relu(point-boxes[:,:,2:])).sum(-1)/OFFSET_SCALE
    roi=_weighted(outside,pw)
    fc=F.cross_entropy(out['fg_logits'].float(),fg.long(),reduction='none');sc=F.cross_entropy(out['state_logits'].float(),state.long(),reduction='none')
    fg_loss=_weighted(fc,w.foreground[fg.long()]);state_loss=_weighted(sc,w.state[state.long()])
    losses={'positive_focal':pos,'hard_negative_focal':neg,'offset':offset,'roi':roi,'foreground':fg_loss,'state':state_loss}
    coeff=policy()['loss_coefficients']
    loss=sum(coeff[k]*v for k,v in losses.items())
    return loss,losses


def decode_output(out:dict[str,torch.Tensor])->dict[str,torch.Tensor]:
    logits=out['target_logits'].float();flat=logits.flatten(2)
    top,idx=flat.max(2);row=idx//GRID_W;col=idx%GRID_W
    yy=torch.arange(GRID_H,device=logits.device).view(1,1,-1,1)
    xx=torch.arange(GRID_W,device=logits.device).view(1,1,1,-1)
    neighbor=((yy-row[:,:,None,None]).abs()<=1)&((xx-col[:,:,None,None]).abs()<=1)
    second=logits.masked_fill(neighbor,-torch.inf).flatten(2).max(2).values
    score=top.sigmoid();margin=score-second.sigmoid()
    off=out['offsets'].float().flatten(3).gather(3,idx[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
    coarse=torch.stack((col*STRIDE+HALF_STRIDE,row*STRIDE+HALF_STRIDE),dim=2)
    coords=coarse+off
    fg=out['fg_logits'].float().softmax(1).topk(2,dim=1);st=out['state_logits'].float().softmax(1).topk(2,dim=1)
    return {'scores':score,'margins':margin,'coords':coords,'fg':fg.indices[:,0],'fg_scores':fg.values[:,0],'fg_margin':fg.values[:,0]-fg.values[:,1],
            'state':st.indices[:,0],'state_scores':st.values[:,0],'state_margin':st.values[:,0]-st.values[:,1]}


def _inside_arena(coords:torch.Tensor)->torch.Tensor:
    return torch.isfinite(coords).all(-1)&(coords[:,:,0]>=0)&(coords[:,:,0]<ARENA_W)&(coords[:,:,1]>=0)&(coords[:,:,1]<ARENA_H)


def strict_correct(pred:dict,present:torch.Tensor,xy:torch.Tensor,boxes:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    coords=pred['coords'];err=(coords-xy.float()).norm(dim=-1)
    size=boxes[:,:,2:]-boxes[:,:,:2]
    inside=(coords>=boxes[:,:,:2]).all(-1)&(coords<=boxes[:,:,2:]).all(-1)&(size>0).all(-1)
    tol=(size.min(-1).values*.25).clamp(8,24)
    sliders=torch.tensor(SLIDER_MASK,dtype=torch.bool,device=coords.device)[None,:]
    tol=torch.where(sliders,torch.full_like(tol,8.),tol)
    correct=present.bool()&_inside_arena(coords)&inside&(err<=tol)
    return correct,err,inside


def exact_lower(correct:int,total:int,alpha:float=.05)->float:
    """One-sided exact binomial lower bound; tiny groups are not release evidence."""
    if type(correct) is not int or type(total) is not int or not 0<=correct<=total or not 0<alpha<1:raise ValueError('Invalid binomial counts')
    if correct==0 or total==0:return 0.
    lo,hi=0.,1.
    for _ in range(48):
        mid=(lo+hi)/2
        tail=sum(math.comb(total,k)*mid**k*(1-mid)**(total-k) for k in range(correct,total+1))
        if tail<alpha:lo=mid
        else:hi=mid
    return (lo+hi)/2


def _run_support(mask:torch.Tensor,run_ids:Sequence[str])->int:
    return len({rid for rid,yes in zip(run_ids,mask.detach().cpu().tolist()) if yes})


def _best(scores,valid,correct,positive_count:int,min_accept:int,run_ids:Sequence[str]):
    best=None
    for tau in THRESHOLDS:
        accept=valid&(scores>=tau)
        n=int(accept.sum());good=int((accept&correct).sum());bad=n-good
        if bad==0 and good>=min_accept and good/max(1,positive_count)>=MIN_RECALL and _run_support(accept,run_ids)>=2:
            key=(good,tau)
            if best is None or key>best[0]:best=(key,n,good)
    if best is None:return {'threshold':DISABLED_THRESHOLD,'enabled':False,'accepted':0,'correct':0,'false_accepted':0,'accepted_run_groups':0,'one_sided_95_lower':0.}
    (_,tau),n,good=best
    return {'threshold':tau,'enabled':True,'accepted':n,'correct':good,'false_accepted':n-good,
            'accepted_run_groups':_run_support(valid&(scores>=tau),run_ids),'one_sided_95_lower':exact_lower(good,n)}


def calibrate(pred:dict,present:torch.Tensor,xy:torch.Tensor,boxes:torch.Tensor,fg:torch.Tensor,state:torch.Tensor,run_ids:Sequence[str])->dict:
    """Fit gates only on predeclared isolated train calibration runs."""
    if len(run_ids)!=len(present) or len(present)!=8 or len(set(run_ids))!=2 or any(run_ids.count(rid)!=4 for rid in set(run_ids)):
        raise ValueError('Calibration requires exactly two complete four-scene run groups')
    correct,_,_=strict_correct(pred,present,xy,boxes)
    valid=_inside_arena(pred['coords'])&torch.isfinite(pred['scores'])&torch.isfinite(pred['margins'])&(pred['margins']>=TARGET_MARGIN)
    targets={}
    for i,name in enumerate(TARGETS):
        n=int(present[:,i].sum());neg=len(present)-n
        row={'threshold':DISABLED_THRESHOLD,'enabled':False,'accepted':0,'correct':0,'false_accepted':0,'accepted_run_groups':0,'one_sided_95_lower':0.}
        pos_runs=_run_support(present[:,i].bool(),run_ids);neg_runs=_run_support(~present[:,i].bool(),run_ids)
        if n>=MIN_TARGET_VISIBLE and neg>=MIN_TARGET_ABSENT and pos_runs>=2 and neg_runs>=2:
            row=_best(pred['scores'][:,i],valid[:,i],correct[:,i],n,MIN_TARGET_CORRECT_ACCEPT,run_ids)
        targets[name]={**row,'visible':n,'true_absent':neg,'positive_runs':pos_runs,'absent_runs':neg_runs}
    def ctx(names,truth,p_label,scores,margin):
        out={}
        true=truth.long()
        for i,name in enumerate(names):
            n=int((true==i).sum());nneg=len(true)-n
            row={'threshold':DISABLED_THRESHOLD,'enabled':False,'accepted':0,'correct':0,'false_accepted':0,'accepted_run_groups':0,'one_sided_95_lower':0.}
            true_runs=_run_support(true==i,run_ids);other_runs=_run_support(true!=i,run_ids)
            if n>=MIN_CONTEXT_CLASS and nneg>=MIN_CONTEXT_CLASS and true_runs>=2 and other_runs>=2:
                row=_best(scores,(p_label==i)&torch.isfinite(scores)&torch.isfinite(margin)&(margin>=STATE_MARGIN),true==i,n,MIN_CONTEXT_CORRECT_ACCEPT,run_ids)
            out[name]={**row,'true_examples':n,'other_examples':nneg,'true_runs':true_runs,'other_runs':other_runs}
        return out
    return {'targets':targets,'foreground':ctx(FOREGROUND_APPS,fg,pred['fg'],pred['fg_scores'],pred['fg_margin']),
            'state':ctx(STATES,state,pred['state'],pred['state_scores'],pred['state_margin']),
            'scope':'tiny train-only calibration research; no deployment release','confidence_bound_caveat':'frame-level bound is not a run-independent guarantee','runtime_release':False}


def apply_gate(pred:dict,gates:dict)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    if gates.get('runtime_release') is not False:raise ValueError('Research gate cannot be promoted')
    device=pred['scores'].device
    def threshold(names,section):
        values=[]
        if set(gates[section])!=set(names):raise ValueError('Unrecognized research gate inventory')
        for name in names:
            row=gates[section][name];enabled=row['enabled'];t=row['threshold']
            if type(enabled) is not bool or (enabled and t not in THRESHOLDS) or (not enabled and t!=DISABLED_THRESHOLD):
                raise ValueError('Unfrozen research gate threshold')
            values.append(t if enabled else DISABLED_THRESHOLD)
        return torch.tensor(values,device=device)
    tar=threshold(TARGETS,'targets')
    acc=_inside_arena(pred['coords'])&torch.isfinite(pred['scores'])&torch.isfinite(pred['margins'])&(pred['scores']>=tar)&(pred['margins']>=TARGET_MARGIN)
    def cls(names,section,label,score,margin):
        t=threshold(names,section)[label.long()]
        return torch.isfinite(score)&torch.isfinite(margin)&(score>=t)&(margin>=STATE_MARGIN)
    fa=cls(FOREGROUND_APPS,'foreground',pred['fg'],pred['fg_scores'],pred['fg_margin'])
    sa=cls(STATES,'state',pred['state'],pred['state_scores'],pred['state_margin'])
    return acc,fa,sa


def score_predictions(pred:dict,present:torch.Tensor,xy:torch.Tensor,boxes:torch.Tensor,fg:torch.Tensor,state:torch.Tensor,gates:dict|None=None)->dict:
    correct,err,inside=strict_correct(pred,present,xy,boxes);pres=present.bool()
    raw=pred['scores']>=.45;fgok=pred['fg']==fg;stok=pred['state']==state
    report={'frames':len(pres),'visible_targets':int(pres.sum()),'raw_detected_visible':int((raw&pres).sum()),'raw_false_present':int((raw&~pres).sum()),
            'strict_correct_visible_any_score':int(correct.sum()),'strict_correct_detected':int((raw&correct).sum()),
            'mean_center_error_px':float(err[pres].mean()) if pres.any() else None,
            'median_center_error_px':float(torch.quantile(err[pres],.50)) if pres.any() else None,
            'p95_center_error_px':float(torch.quantile(err[pres],.95)) if pres.any() else None,
            'foreground_accuracy':float(fgok.float().mean()),'state_accuracy':float(stok.float().mean()),'per_target':{}}
    for i,name in enumerate(TARGETS):
        report['per_target'][name]={'visible':int(pres[:,i].sum()),'absent':int((~pres[:,i]).sum()),
             'strict_correct_any_score':int(correct[:,i].sum()),'detected_strict_correct':int((raw[:,i]&correct[:,i]).sum()),
             'wrong_detected':int((raw[:,i]&~correct[:,i]).sum())}
    if gates is not None:
        ta,fa,sa=apply_gate(pred,gates)
        joint=ta&fa[:,None]&sa[:,None]
        joint_correct=correct&fgok[:,None]&stok[:,None]
        total=int(ta.sum());good=int((ta&correct).sum())
        report['calibrated_research']={'target_accepted':total,'target_correct':good,'target_false_accepted':int((ta&~correct).sum()),
            'target_precision_lower_95':exact_lower(good,total),'foreground_accepted':int(fa.sum()),'foreground_false_accepted':int((fa&~fgok).sum()),
            'state_accepted':int(sa.sum()),'state_false_accepted':int((sa&~stok).sum()),'joint_accepted':int(joint.sum()),
            'joint_false_accepted':int((joint&~joint_correct).sum()),'runtime_release':False}
    return report
