"""CPU same-source navigation ranking with a separately learned null.

This is a scorer for injected candidate sets, not a planner or execution
API. All learned verdicts are shadow-only and commit authorization is
unconditionally false. Calibration is a separate evaluator function.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from . import APP_NAMES
from .listwise_navigation_protocol import APPS
from .listwise_navigation_data import Source

MAX_SOURCE=256
MAX_PLAN=8
CANDIDATES=8
NULL=8
SUPPORT=("explicit","ambiguous","outside","unresolved_context")
SUPPORT_ID={s:i for i,s in enumerate(SUPPORT)}
APP_ID={a:i+1 for i,a in enumerate(APPS)}
CONTEXTS=("none","valid","cross_session","wrong_version","missing_invalidation","bad_clock")
CONTEXT_ID={x:i for i,x in enumerate(CONTEXTS)}
CONTEXT_ID.update(missing=0,reversed_time=CONTEXT_ID["bad_clock"],tied_time=CONTEXT_ID["bad_clock"])
N_CTX=len(CONTEXTS)
CHAR_EMBED=48
TAG_EMBED=16
HIDDEN=32
CTX_EMBED=16
DROPOUT=0.15
MARGINS=(0,0.25,0.5,1,2,3,4)
SUPPORT_THRESHOLDS=(0.5,0.6,0.7,0.8,0.9,0.95,0.99)
_APP_NAMES={name:app for app,name in APP_NAMES.items()}
_APP_NAMES.update({"文本编辑器":"notepad","备忘录":"notes","系统设置":"settings","网盘":"files",
                   "日程":"calendar","邮箱":"mail","收件箱":"mail","命令行终端":"terminal"})
def _alts(words):
    return "|".join(re.escape(s) for s in sorted(words,key=len,reverse=True))
_TAG_PATTERN=re.compile(
    rf"(?P<app>{_alts(_APP_NAMES)})|(?P<count>(?:[0-9]+|[一二两三四五六七八九十])\s*(?:次|遍|轮|回|项|步))|"
    r"(?P<revision>作废|换成|取消|改成|改为|撤回|替换|更正|重来|旧版|上一版)|"
    r"(?P<negation>不要|别|无需|不用|不必|不是|不再)|"
    r"(?P<order>首先|然后|随后|接着|之前|之后|最后|先|再|前|后)"
)
_EXTRA_TAG={"count":9,"revision":10,"negation":11,"order":12}
N_TAGS=13


def weak_tags(text):
    """Partial lexical features, never an eligibility or proof gate."""
    out=[0]*len(text)
    for m in _TAG_PATTERN.finditer(text):
        tag=APP_ID[_APP_NAMES[m.group()]] if m.lastgroup=="app" else _EXTRA_TAG[m.lastgroup]
        out[m.start():m.end()]=[tag]*(m.end()-m.start())
    return out


@dataclass(frozen=True)
class Vocab:
    chars: dict[str,int]

    @classmethod
    def from_training(cls,sources):
        return cls({c:i+2 for i,c in enumerate(sorted(set().union(*(set(s.text) for s in sources))))})

    @property
    def size(self):
        return max(self.chars.values(),default=1)+1

    def encode(self,text):
        if type(text) is not str or not text.strip() or len(text)>MAX_SOURCE:
            raise ValueError("Outside bounded verifier text")
        return [self.chars.get(c,1) for c in text]


@dataclass
class Batch:
    text: torch.Tensor
    tags: torch.Tensor
    text_len: torch.Tensor
    plans: torch.Tensor
    plan_len: torch.Tensor
    context: torch.Tensor
    target: torch.Tensor
    support: torch.Tensor
    candidate_label: torch.Tensor
    weight: torch.Tensor

    def select(self,k):
        return Batch(*(x[k] for x in (self.text,self.tags,self.text_len,self.plans,self.plan_len,
                                      self.context,self.target,self.support,self.candidate_label,self.weight)))
    def __len__(self): return self.target.numel()


def encode(sources, vocab):
    sources=tuple(sources)
    per_mother=Counter(s.mother for s in sources)
    records=[(s,q) for s in sources for q in s.lists]
    n=len(records)
    text=torch.zeros((n,MAX_SOURCE),dtype=torch.long)
    tags=torch.zeros_like(text)
    text_len=torch.empty(n,dtype=torch.long)
    plans=torch.zeros((n,CANDIDATES,MAX_PLAN),dtype=torch.long)
    plan_len=torch.empty((n,CANDIDATES),dtype=torch.long)
    context=torch.empty(n,dtype=torch.long)
    target=torch.empty(n,dtype=torch.long)
    support=torch.empty(n,dtype=torch.long)
    candidate_label=torch.empty((n,CANDIDATES),dtype=torch.long)
    weights=torch.empty(n)
    cache={}
    for i,(s,q) in enumerate(records):
        if s.text not in cache:
            cache[s.text]=(vocab.encode(s.text),weak_tags(s.text))
        chars,weak=cache[s.text]
        text[i,:len(chars)]=torch.tensor(chars)
        tags[i,:len(chars)]=torch.tensor(weak)
        text_len[i]=len(chars)
        if len(q.plans)!=8 or not 0<=q.target<=8:
            raise ValueError("Frozen list cardinality/target mismatch")
        for j,p in enumerate(q.plans):
            if not 1<=len(p)<=MAX_PLAN or any(a not in APP_ID for a in p):
                raise ValueError("Unbounded OPEN proposal")
            plans[i,j,:len(p)]=torch.tensor([APP_ID[a] for a in p])
            plan_len[i,j]=len(p)
            candidate_label[i,j]=0 if q.target==j else (1 if s.label=="explicit" else 2)
        context[i]=CONTEXT_ID[s.context_kind]
        target[i]=q.target;support[i]=SUPPORT_ID[s.label]
        # Sum of per-list weights per formal mother is constant. No double
        # support weight for explicit sources with faithful/withheld lists.
        weights[i]=n/(len(per_mother)*per_mother[s.mother]*len(s.lists))
    return Batch(text,tags,text_len,plans,plan_len,context,target,support,candidate_label,weights),records


class GroupVerifier(nn.Module):
    """Same source/ordered candidate representation for both objectives."""

    def __init__(self,vocab_size,mode):
        super().__init__()
        if mode not in ("pointwise","listwise"):
            raise ValueError(mode)
        self.mode=mode
        self.char=nn.Embedding(vocab_size,CHAR_EMBED,padding_idx=0)
        self.tag=nn.Embedding(N_TAGS,TAG_EMBED,padding_idx=0)
        self.app=nn.Embedding(len(APPS)+1,CHAR_EMBED,padding_idx=0)
        self.pos=nn.Embedding(MAX_PLAN,CHAR_EMBED)
        self.ctx=nn.Embedding(N_CTX,CTX_EMBED)
        self.reader=nn.GRU(CHAR_EMBED+TAG_EMBED,HIDDEN,batch_first=True,bidirectional=True)
        self.query=nn.Linear(CHAR_EMBED,HIDDEN*2)
        self.plan_reader=nn.GRU(CHAR_EMBED+HIDDEN*2+CTX_EMBED,HIDDEN,batch_first=True)
        sdim=HIDDEN*4+CTX_EMBED
        self.support_head=nn.Sequential(nn.Linear(sdim,48),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(48,4))
        self.null_head=nn.Sequential(nn.Linear(sdim,48),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(48,1))
        self.candidate_head=nn.Sequential(nn.Linear(sdim+HIDDEN+len(APPS)+1,64),
                                          nn.GELU(),nn.Dropout(DROPOUT),
                                          nn.Linear(64,3 if mode=="pointwise" else 1))

    def forward(self,batch):
        B,C=batch.plans.shape[:2]
        S=int(batch.text_len.max()); P=int(batch.plan_len.max())
        x=batch.text[:,:S]; tags=batch.tags[:,:S]; p=batch.plans[:,:,:P]
        src=torch.cat((self.char(x),self.tag(tags)),dim=-1)
        packed=pack_padded_sequence(src,batch.text_len.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.reader(packed)
        encoded,_=pad_packed_sequence(encoded,batch_first=True,total_length=S)
        mask=torch.arange(S,device=x.device)[None,:]<batch.text_len[:,None]
        ctx=self.ctx(batch.context)
        mean=(encoded*mask[:,:,None]).sum(1)/batch.text_len[:,None]
        top=encoded.masked_fill(~mask[:,:,None],torch.finfo(encoded.dtype).min).max(1).values
        source=torch.cat((mean,top,ctx),-1)
        support=self.support_head(source)
        plan=self.app(p)+self.pos(torch.arange(P,device=p.device))[None,None,:,:]
        query=self.query(plan)
        att=(query @ encoded[:,None,:,:].transpose(-2,-1))/math.sqrt(HIDDEN*2)
        att=att.masked_fill(~mask[:,None,None,:],torch.finfo(att.dtype).min)
        align=att.softmax(-1) @ encoded[:,None,:,:]
        inp=torch.cat((plan,align,ctx[:,None,None,:].expand(-1,C,P,-1)),-1)
        packed_p=pack_padded_sequence(inp.reshape(B*C,P,-1),batch.plan_len.reshape(-1).cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.plan_reader(packed_p)
        h=h[-1].reshape(B,C,HIDDEN)
        counts=torch.nn.functional.one_hot(p,num_classes=len(APPS)+1)[:,:,:,1:].float().sum(2)/MAX_PLAN
        counts=torch.cat((counts,batch.plan_len[:,:,None].float()/MAX_PLAN),-1)
        feature=torch.cat((source[:,None,:].expand(-1,C,-1),h,counts),-1)
        raw=self.candidate_head(feature)
        if self.mode=="pointwise":
            # Exact-vs-other log odds with fixed null=0, allowing the same
            # list/singleton margin evaluation but no learned null loss.
            candidate=raw[:,:,0]-torch.logsumexp(raw[:,:,1:],-1)
            null=torch.zeros_like(candidate[:,:1])
        else:
            candidate=raw.squeeze(-1)
            null=self.null_head(source)
        return torch.cat((candidate,null),-1),support,raw


@dataclass(frozen=True)
class ScoredList:
    source: str
    mother: str
    author: str
    label: str
    context_kind: str
    family: str
    variant: str
    plans: tuple[tuple[str,...],...]
    mutations: tuple[tuple[str,...],...]
    target: int
    scores: tuple[float,...]
    support: tuple[float,...]

    @property
    def commit_authorized(self):
        return False


def rows_to_scored(records, scores, support):
    return tuple(ScoredList(s.id,s.mother,s.author,s.label,s.context_kind,s.family,q.variant,
                            q.plans,q.mutations,q.target,tuple(map(float,score)),tuple(map(float,sp)))
                 for (s,q),score,sp in zip(records,scores,support))


def ranking_summary(data):
    stats=Counter();errors=defaultdict(lambda:[0,0]);support_conf=[[0]*4 for _ in range(4)]
    seen_support=set();pair_scores=defaultdict(dict)
    for row in data:
        best=max(range(9),key=lambda j:row.scores[j])
        stats["lists"]+=1
        stats["top1_exact_target"]+=int(best==row.target)
        if row.target<NULL:
            stats["faithful_lists"]+=1
            stats["gold_top1"]+=int(best==row.target)
            order=sorted(range(9),key=lambda j:row.scores[j],reverse=True)
            stats["gold_reciprocal_rank_sum"]+=1/(1+order.index(row.target))
            gold=row.plans[row.target]
            for i,p in enumerate(row.plans):
                if i==row.target:continue
                win=row.scores[row.target]>row.scores[i]
                stats["gold_vs_wrong_pairs"]+=1
                stats["gold_vs_wrong_wins"]+=int(win)
                if Counter(gold)==Counter(p):
                    stats["same_bag_wrong_pairs"]+=1;stats["same_bag_gold_wins"]+=int(win)
                for tag in row.mutations[i]:
                    errors[tag][0]+=int(win);errors[tag][1]+=1
            if row.context_kind=="valid" and row.family in EXTERNAL:
                pair_scores[(row.mother,row.author)]["valid"]=(row.scores[row.target]-row.scores[NULL],best==row.target)
        else:
            stats["null_target_lists"]+=1;stats["null_top1"]+=int(best==NULL)
            group="withheld" if row.variant=="withheld_gold" else "nonexplicit"
            stats[group+"_lists"]+=1;stats[group+"_null_top1"]+=int(best==NULL)
            if row.family in EXTERNAL and row.context_kind!="valid" and row.variant=="faithful":
                gold_index=next((i for i,m in enumerate(row.mutations) if "exact" in m),None)
                if gold_index is not None:
                    pair_scores[(row.mother,row.author)]["invalid"]=(row.scores[gold_index]-row.scores[NULL],best==NULL)
        if row.source not in seen_support:
            seen_support.add(row.source)
            correct=SUPPORT_ID[row.label];pred=max(range(4),key=lambda i:row.support[i])
            support_conf[correct][pred]+=1
            stats["support_sources"]+=1;stats["support_correct"]+=int(correct==pred)
    pairs=[p for p in pair_scores.values() if "valid" in p and "invalid" in p]
    stats["context_pairs"]=len(pairs)
    stats["context_valid_margin_higher"]=sum(p["valid"][0]>p["invalid"][0] for p in pairs)
    stats["context_rank_both_correct"]=sum(p["valid"][1] and p["invalid"][1] for p in pairs)
    stats["wrong_top1_lists"]=stats["lists"]-stats["top1_exact_target"]
    return {**dict(stats),"support_confusion":support_conf,"gold_wins_by_mutation":dict(errors)}


# Local import avoids confusing the author role labels with code features.
from .listwise_navigation_protocol import EXTERNAL


def selective_summary(data, support_threshold, margin_threshold):
    wrong_sources=set();wrong_mothers=set();sources={};gold_list=0;gold_single=0
    faithful=0;list_wrong=0;single_wrong=set();single_pairs=set()
    for row in data:
        sources[row.source]=row.mother
        eligible=row.support[0]>=support_threshold
        passing=[eligible and row.scores[i]-row.scores[NULL]>=margin_threshold for i in range(8)]
        top=max(range(9),key=lambda j:row.scores[j])
        if row.target<NULL:
            faithful+=1
            gold_single+=int(passing[row.target])
            gold_list+=int(top==row.target and passing[row.target])
        if top<NULL and top!=row.target and passing[top]:
            list_wrong+=1
            wrong_sources.add(row.source);wrong_mothers.add(row.mother)
        for i,p in enumerate(row.plans):
            if i==row.target:
                continue
            pair=(row.source,p)
            single_pairs.add(pair)
            if passing[i]:
                single_wrong.add(pair)
                wrong_sources.add(row.source);wrong_mothers.add(row.mother)
    groups=len(set(sources.values()))
    upper=lambda wrong,n:1-0.05**(1/n) if not wrong and n else None
    return {
        "sources":len(sources),"mothers":groups,"faithful_lists":faithful,
        "gold_faithful_accepted":gold_list,"gold_singleton_accepted":gold_single,
        "wrong_ready_sources":len(wrong_sources),"wrong_ready_mothers":len(wrong_mothers),
        "wrong_ready_lists":list_wrong,"wrong_singletons_accepted":len(single_wrong),"wrong_singleton_pairs":len(single_pairs),
        "zero_source_95pct_upper_descriptive":upper(wrong_sources,len(sources)),
        "zero_mother_95pct_upper_descriptive":upper(wrong_mothers,groups),
    }


def calibrate(data):
    """For independent evaluator only. Dev training never calls this on D."""
    curve=[]
    for support in SUPPORT_THRESHOLDS:
        for margin in MARGINS:
            result=selective_summary(data,support,margin)
            curve.append({"support_threshold":support,"margin_threshold":margin,**result})
    reject={"support_threshold":1.000001,"margin_threshold":1e9,**selective_summary(data,1.000001,1e9)}
    feasible=[r for r in curve if r["wrong_ready_sources"]==0 and r["gold_faithful_accepted"]>0]
    chosen=max(feasible,key=lambda r:(r["gold_faithful_accepted"],r["support_threshold"],r["margin_threshold"])) if feasible else reject
    return {"selected":chosen,"grid":curve,"reject_all":reject}


@torch.no_grad()
def all_logits(model,batch,batch_size=16):
    model.eval();scores=[];support=[]
    for i in range(0,len(batch),batch_size):
        s,p,_=model(batch.select(slice(i,min(i+batch_size,len(batch)))))
        scores.append(s);support.append(p)
    return torch.cat(scores),torch.cat(support)


def load_bundle(directory: Path, name: str):
    from safetensors.torch import load_file
    meta=json.loads((directory/"bundle.json").read_text(encoding="utf-8"))
    mode={"pointwise":"pointwise","listwise":"listwise"}[name]
    file=directory/(name+".safetensors")
    cfg=meta["models"][name]
    if hashlib.sha256(file.read_bytes()).hexdigest()!=cfg["weights_sha256"]:
        raise ValueError("Frozen local ranking weights hash mismatch")
    vocab=Vocab(meta["vocabulary"])
    model=GroupVerifier(vocab.size,mode)
    model.load_state_dict(load_file(str(file),device="cpu"))
    model.eval()
    return model,vocab,cfg


def score_sources(directory: Path,name: str,sources):
    """Independent evaluator entry. Does not load templates or execute plans."""
    model,vocab,cfg=load_bundle(directory,name)
    batch,records=encode(sources,vocab)
    scores,support=all_logits(model,batch)
    return rows_to_scored(records,(scores/cfg["list_temperature"]).tolist(),
                          (support/cfg["support_temperature"]).softmax(-1).tolist())
