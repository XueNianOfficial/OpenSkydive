"""Factorized CPU navigation verifier, shadow-only.

Source support and candidate encoders are separate models. Rank has no
null score; absolute validity never reads a candidate set or its target.
No execution or runtime integration exists.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from . import APP_NAMES
from .listwise_navigation_protocol import APPS, EXTERNAL

MAX_TEXT=256
MAX_PLAN=8
N_PLANS=9  # faithful 8 plus one unique gold-withheld wrong; pad nonexplicit
APP={a:i+1 for i,a in enumerate(APPS)}
SUPPORT=("explicit","ambiguous","outside","unresolved_context")
SUPPORT_ID={s:i for i,s in enumerate(SUPPORT)}
CTX={"none":0,"missing":0,"valid":1,"cross_session":2,"wrong_version":3,
     "missing_invalidation":4,"reversed_time":5,"tied_time":5}
N_CTX=6
CHAR_DIM=48
TAG_DIM=16
SOURCE_POS_DIM=8
H=32
CTX_DIM=16
DROPOUT=0.15
GRID=(0.5,0.6,0.7,0.8,0.9,0.95,0.99)
HARD=frozenset(("swap_same_bag","reverse_order","borrow_count","drop_repeat","group_count_transfer",
                "drop_group_repeat","duplicate_insert","temporal_negation_order","excluded_insert",
                "revoked_prefix","old_only"))
_NAMES={name:code for code,name in APP_NAMES.items()}
_NAMES.update({"文本编辑器":"notepad","备忘录":"notes","系统设置":"settings","网盘":"files",
               "日程":"calendar","邮箱":"mail","收件箱":"mail","命令行终端":"terminal"})
_TAGS=re.compile(
    r"(?P<app>"+ "|".join(re.escape(a) for a in sorted(_NAMES,key=len,reverse=True))+r")|"
    r"(?P<count>(?:[0-9]+|[一二两三四五六七八九十])\s*(?:次|遍|轮|回|项|步))|"
    r"(?P<revision>作废|换成|取消|改成|改为|撤回|替换|更正|重来|旧版|上一版)|"
    r"(?P<negation>不要|别|无需|不用|不必|不是|不再)|"
    r"(?P<order>首先|然后|随后|接着|之前|之后|最后|先|再|前|后)"
)
_KIND={"count":9,"revision":10,"negation":11,"order":12}
N_TAG=13


def weak_tags(source):
    """Weak local learned features, not a complete parse or safety gate."""
    out=[0]*len(source)
    for m in _TAGS.finditer(source):
        value=APP[_NAMES[m.group()]] if m.lastgroup=="app" else _KIND[m.lastgroup]
        out[m.start():m.end()]=[value]*(m.end()-m.start())
    return out


@dataclass(frozen=True)
class Vocab:
    chars: dict[str,int]

    @classmethod
    def from_training(cls,sources):
        return cls({c:i+2 for i,c in enumerate(sorted({c for s in sources for c in s.text}))})

    @property
    def size(self):return max(self.chars.values(),default=1)+1

    def encode(self,text):
        if type(text) is not str or not text.strip() or len(text)>MAX_TEXT:
            raise ValueError("Outside bounded verifier text")
        return [self.chars.get(c,1) for c in text]


@dataclass
class SourceBatch:
    chars: torch.Tensor
    tags: torch.Tensor
    lengths: torch.Tensor
    context: torch.Tensor
    label: torch.Tensor
    weight: torch.Tensor

    def select(self,k):
        return SourceBatch(*(v[k] for v in (self.chars,self.tags,self.lengths,self.context,self.label,self.weight)))

    def __len__(self):return len(self.lengths)

    def without_context(self):
        return SourceBatch(self.chars,self.tags,self.lengths,torch.zeros_like(self.context),self.label,self.weight)


def source_batch(sources,vocab):
    n=len(sources);groups=Counter(s.mother for s in sources)
    chars=torch.zeros((n,MAX_TEXT),dtype=torch.long)
    tags=torch.zeros_like(chars);lengths=torch.empty(n,dtype=torch.long)
    context=torch.empty(n,dtype=torch.long);labels=torch.empty(n,dtype=torch.long);weights=torch.empty(n)
    for i,s in enumerate(sources):
        x=vocab.encode(s.text)
        chars[i,:len(x)]=torch.tensor(x);tags[i,:len(x)]=torch.tensor(weak_tags(s.text))
        lengths[i]=len(x);context[i]=CTX[s.context_kind];labels[i]=SUPPORT_ID[s.label]
        weights[i]=n/(len(groups)*groups[s.mother])
    return SourceBatch(chars,tags,lengths,context,labels,weights)


@dataclass(frozen=True)
class CandidateRecord:
    source: object
    plans: tuple[tuple[str,...],...]
    mutations: tuple[tuple[str,...],...]
    gold: int | None


def records(sources):
    result=[]
    for s in sources:
        planmap={}
        for q in s.lists:
            for p,tags in zip(q.plans,q.mutations,strict=True):
                planmap.setdefault(p,set()).update(tags)
        # Insertion order: first faithful list (8), then withheld extra
        # unique wrong (9th). For nonexplicit this is eight candidates.
        plans=tuple(planmap)
        gold=plans.index(s.expected) if s.expected is not None else None
        if gold is not None:
            assert len(plans)==9 and gold<8
        else:
            assert len(plans)==8
        result.append(CandidateRecord(s,plans,tuple(tuple(sorted(planmap[p])) for p in plans),gold))
    return tuple(result)


def _hard_weights(record, indices):
    """Split pair mass evenly between hard and other where both present."""
    indices=list(indices)
    gold=record.plans[record.gold]
    strong=[i for i in indices if Counter(record.plans[i])==Counter(gold)
            or HARD.intersection(record.mutations[i])]
    rest=[i for i in indices if i not in strong]
    out={}
    if strong and rest:
        out.update((i,0.5/len(strong)) for i in strong)
        out.update((i,0.5/len(rest)) for i in rest)
    else:
        out.update((i,1/len(indices)) for i in indices)
    return out


@dataclass
class CandidateBatch:
    source: SourceBatch
    plans: torch.Tensor
    plan_len: torch.Tensor
    gold: torch.Tensor
    rank_pair_weight: torch.Tensor
    validity_weight: torch.Tensor

    def select(self,k):
        return CandidateBatch(self.source.select(k),self.plans[k],self.plan_len[k],self.gold[k],
                              self.rank_pair_weight[k],self.validity_weight[k])

    def __len__(self):return len(self.source)

    def without_context(self):
        return CandidateBatch(self.source.without_context(),self.plans,self.plan_len,self.gold,
                              self.rank_pair_weight,self.validity_weight)


def candidate_batch(recs,vocab):
    src=source_batch(tuple(r.source for r in recs),vocab)
    n=len(recs)
    plans=torch.zeros((n,N_PLANS,MAX_PLAN),dtype=torch.long)
    lens=torch.ones((n,N_PLANS),dtype=torch.long) # unused nonexplicit slot is padded and ignored
    gold=torch.full((n,),-1,dtype=torch.long)
    rank_weights=torch.zeros((n,8));validity_weights=torch.zeros((n,N_PLANS))
    for i,r in enumerate(recs):
        for j,p in enumerate(r.plans):
            if not 1<=len(p)<=MAX_PLAN or any(a not in APP for a in p):
                raise ValueError("Unbounded candidate")
            plans[i,j,:len(p)]=torch.tensor([APP[a] for a in p]);lens[i,j]=len(p)
        if r.gold is not None:
            gold[i]=r.gold
            for j,w in _hard_weights(r,[k for k in range(8) if k!=r.gold]).items():
                rank_weights[i,j]=w
            validity_weights[i,r.gold]=0.5
            for j,w in _hard_weights(r,[k for k in range(9) if k!=r.gold]).items():
                validity_weights[i,j]=0.5*w
    return CandidateBatch(src,plans,lens,gold,rank_weights,validity_weights)


class SourceEncoder(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.char=nn.Embedding(vocab_size,CHAR_DIM,padding_idx=0)
        self.tag=nn.Embedding(N_TAG,TAG_DIM,padding_idx=0)
        self.pos=nn.Embedding(MAX_TEXT,SOURCE_POS_DIM)
        self.ctx=nn.Embedding(N_CTX,CTX_DIM)
        self.gru=nn.GRU(CHAR_DIM+TAG_DIM+SOURCE_POS_DIM,H,batch_first=True,bidirectional=True)

    def forward(self,b):
        S=int(b.lengths.max());chars=b.chars[:,:S];tags=b.tags[:,:S]
        position=self.pos(torch.arange(S,device=chars.device))[None,:,:].expand(len(b),-1,-1)
        x=torch.cat((self.char(chars),self.tag(tags),position),-1)
        packed=pack_padded_sequence(x,b.lengths.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.gru(packed)
        encoded,_=pad_packed_sequence(encoded,batch_first=True,total_length=S)
        mask=torch.arange(S,device=x.device)[None,:]<b.lengths[:,None]
        mean=(encoded*mask[:,:,None]).sum(1)/b.lengths[:,None]
        top=encoded.masked_fill(~mask[:,:,None],torch.finfo(encoded.dtype).min).max(1).values
        ctx=self.ctx(b.context)
        return encoded,mask,tags,torch.cat((mean,top,ctx),-1),ctx


class SupportModel(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.encoder=SourceEncoder(vocab_size)
        self.head=nn.Sequential(nn.Linear(H*4+CTX_DIM,48),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(48,4))

    def forward(self,b):
        _,_,_,rep,_=self.encoder(b)
        return self.head(rep)


class CandidateModel(nn.Module):
    """No null, list-size indicator, candidate index or cross-candidate state."""
    def __init__(self,vocab_size):
        super().__init__()
        self.encoder=SourceEncoder(vocab_size) # independent parameters
        self.app=nn.Embedding(len(APPS)+1,48,padding_idx=0)
        self.position=nn.Embedding(MAX_PLAN,48)
        self.occurrence=nn.Embedding(MAX_PLAN+1,8)
        self.total=nn.Embedding(MAX_PLAN+1,8)
        self.transition=nn.Embedding((len(APPS)+1)**2,16)
        pdim=80
        self.query=nn.Linear(pdim,H*2)
        self.plan_gru=nn.GRU(pdim+H*2+CTX_DIM,H,batch_first=True)
        dim=H*4+CTX_DIM+H+len(APPS)+1
        self.rank_head=nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(64,1))
        self.validity_head=nn.Sequential(nn.Linear(dim,64),nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(64,1))

    def forward(self,b):
        B,C=b.plans.shape[:2];P=int(b.plan_len.max())
        p=b.plans[:,:,:P]
        src,mask,tags,rep,ctx=self.encoder(b.source)
        # Position within each target's observed candidate repetitions and
        # total count are ordered-plan features, never a reference label.
        one=torch.nn.functional.one_hot(p,num_classes=len(APPS)+1)
        occ=(one.cumsum(2)*one).sum(-1)*p.ne(0)
        total=(one.sum(2,keepdim=True)*one).sum(-1)*p.ne(0)
        prev=torch.cat((torch.zeros_like(p[:,:,:1]),p[:,:,:-1]),dim=2)
        transition=prev*(len(APPS)+1)+p
        q=torch.cat((self.app(p)+self.position(torch.arange(P,device=p.device))[None,None,:,:],
                     self.occurrence(occ),self.total(total),self.transition(transition)),-1)
        a=(self.query(q) @ src[:,None,:,:].transpose(-1,-2))/math.sqrt(H*2)
        # Soft target alignment only: recognized raw source app tags are
        # not a source admission condition or a certificate of entailment.
        match=(p[:,:,:,None]==tags[:,None,None,:]) & p[:,:,:,None].ne(0)
        a=a+match.float()
        a=a.masked_fill(~mask[:,None,None,:],torch.finfo(a.dtype).min)
        aligned=a.softmax(-1) @ src[:,None,:,:]
        inp=torch.cat((q,aligned,ctx[:,None,None,:].expand(-1,C,P,-1)),-1)
        packed=pack_padded_sequence(inp.reshape(B*C,P,-1),b.plan_len.reshape(-1).cpu(),
                                    batch_first=True,enforce_sorted=False)
        _,h=self.plan_gru(packed)
        counts=one[:,:,:,1:].float().sum(2)/MAX_PLAN
        counts=torch.cat((counts,b.plan_len[:,:,None].float()/MAX_PLAN),-1)
        feat=torch.cat((rep[:,None,:].expand(-1,C,-1),h[-1].reshape(B,C,H),counts),-1)
        return self.rank_head(feat).squeeze(-1),self.validity_head(feat).squeeze(-1)


@dataclass(frozen=True)
class Scored:
    source: str
    mother: str
    author: str
    label: str
    family: str
    context: str
    plans: tuple[tuple[str,...],...]
    mutations: tuple[tuple[str,...],...]
    gold: int | None
    rank: tuple[float,...]
    validity: tuple[float,...]
    support: tuple[float,...]

    @property
    def commit_authorized(self):
        return False


def to_scored(recs,rank,validity,support):
    return tuple(Scored(r.source.id,r.source.mother,r.source.author,r.source.label,r.source.family,
                        r.source.context_kind,r.plans,r.mutations,r.gold,tuple(map(float,a[:len(r.plans)])),
                        tuple(map(float,b[:len(r.plans)])),tuple(map(float,c)))
                 for r,a,b,c in zip(recs,rank,validity,support))


def rank_summary(rows):
    c=Counter();conf=[[0]*4 for _ in range(4)];errors=defaultdict(lambda:[0,0]);pairs=defaultdict(dict)
    for row in rows:
        pred=max(range(4),key=lambda i:row.support[i]);cause=SUPPORT_ID[row.label]
        conf[cause][pred]+=1
        c["sources"]+=1;c["support_correct"]+=int(pred==cause)
        if row.gold is None:
            if row.family in EXTERNAL and row.context!="valid":
                j=next((i for i,t in enumerate(row.mutations) if "exact" in t),None)
                if j is not None:pairs[(row.mother,row.author)]["invalid"]=(row.support[0],row.validity[j])
            continue
        c["explicit"]+=1
        top=max(range(8),key=lambda i:row.rank[i])
        c["conditional_gold_top1"]+=int(top==row.gold)
        gold=row.plans[row.gold]
        for i,p in enumerate(row.plans[:8]):
            if i==row.gold:continue
            win=row.rank[row.gold]>row.rank[i]
            c["rank_pairs"]+=1;c["rank_wins"]+=int(win)
            if Counter(gold)==Counter(p):
                c["same_bag_pairs"]+=1;c["same_bag_wins"]+=int(win)
            for tag in row.mutations[i]:
                errors[tag][0]+=int(win);errors[tag][1]+=1
        for i in range(len(row.plans)):
            if i==row.gold:continue
            c["validity_pairs"]+=1;c["validity_pair_wins"]+=int(row.validity[row.gold]>row.validity[i])
        if row.family in EXTERNAL and row.context=="valid":
            pairs[(row.mother,row.author)]["valid"]=(row.support[0],row.validity[row.gold])
    paired=[x for x in pairs.values() if "valid" in x and "invalid" in x]
    c["context_pairs"]=len(paired)
    c["support_context_valid_higher"]=sum(x["valid"][0]>x["invalid"][0] for x in paired)
    c["validity_context_valid_higher"]=sum(x["valid"][1]>x["invalid"][1] for x in paired)
    return {**dict(c),"support_confusion":conf,"rank_wins_by_mutation":dict(errors)}


def gate(rows,support_threshold,validity_threshold):
    wrong_sources=set();wrong_mothers=set();bad_pairs=set();all_wrong_pairs=set();mothers=set()
    stats=Counter()
    for r in rows:
        mothers.add(r.mother);stats["sources"]+=1
        ok=[r.support[0]>=support_threshold and v>=validity_threshold for v in r.validity]
        # Faithful and missing-gold list decisions use ranks only, never
        # fall back to a lower-ranked candidate with a higher validity.
        top=max(range(8),key=lambda j:r.rank[j])
        if r.gold is not None:
            stats["explicit"]+=1;stats["gold_singleton_accepted"]+=int(ok[r.gold])
            stats["faithful_gold_accepted"]+=int(top==r.gold and ok[top])
            # Withheld list = 7 faithful negatives + the 9th wrong.
            wrong_top=max((i for i in range(9) if i!=r.gold),key=lambda j:r.rank[j])
            stats["withheld_wrong_list_accepted"]+=int(ok[wrong_top])
            stats["faithful_wrong_list_accepted"]+=int(top!=r.gold and ok[top])
        else:
            stats["nonexplicit_wrong_list_accepted"]+=int(ok[top])
        for i,p in enumerate(r.plans):
            if i==r.gold:continue
            pair=(r.source,p);all_wrong_pairs.add(pair)
            if ok[i]:
                bad_pairs.add(pair);wrong_sources.add(r.source);wrong_mothers.add(r.mother)
    return {**dict(stats),"wrong_ready_sources":len(wrong_sources),"wrong_ready_mothers":len(wrong_mothers),
            "mother_count":len(mothers),"wrong_singletons_accepted":len(bad_pairs),
            "wrong_singleton_pairs":len(all_wrong_pairs),
            "faithful_gold_accepted":stats["faithful_gold_accepted"],
            "gold_singleton_accepted":stats["gold_singleton_accepted"]}


def grid(rows,*,select=False):
    """Developer grid diagnostics or independent D selection when select=True."""
    results=[{"support_threshold":s,"validity_threshold":v,**gate(rows,s,v)} for s in GRID for v in GRID]
    feasible=[x for x in results if x["wrong_ready_sources"]==0 and x["faithful_gold_accepted"]>0]
    if not select:
        return {"feasible_grid_count":len(feasible),
                "max_zero_wrong_dev_gold":max((x["faithful_gold_accepted"] for x in feasible),default=0),
                "grid":results,"threshold_selected":False}
    reject={"support_threshold":1.000001,"validity_threshold":1.000001,**gate(rows,1.000001,1.000001)}
    chosen=max(feasible,key=lambda x:(x["faithful_gold_accepted"],x["support_threshold"],x["validity_threshold"])) if feasible else reject
    return {"selected":chosen,"reject_all":reject,"grid":results}


@torch.no_grad()
def support_logits(model,b,batch_size=32):
    model.eval()
    return torch.cat([model(b.select(slice(i,min(i+batch_size,len(b))))) for i in range(0,len(b),batch_size)])


@torch.no_grad()
def candidate_logits(model,b,batch_size=16):
    model.eval();r=[];v=[]
    for i in range(0,len(b),batch_size):
        a,c=model(b.select(slice(i,min(i+batch_size,len(b)))))
        r.append(a);v.append(c)
    return torch.cat(r),torch.cat(v)


def load_bundle(directory: Path):
    from safetensors.torch import load_file
    meta=json.loads((directory/"bundle.json").read_text(encoding="utf-8"))
    vocab=Vocab(meta["vocabulary"])
    support=SupportModel(vocab.size);candidate=CandidateModel(vocab.size)
    for key,model in (("support",support),("candidate",candidate)):
        file=directory/(key+".safetensors")
        if hashlib.sha256(file.read_bytes()).hexdigest()!=meta["models"][key]["weights_sha256"]:
            raise ValueError("Frozen local factorized weight hash mismatch")
        model.load_state_dict(load_file(str(file),device="cpu"));model.eval()
    return support,candidate,vocab,meta


def score_sources(directory: Path,sources):
    """Independent evaluator entry, caller provides already rendered sources."""
    sm,cm,vocab,meta=load_bundle(directory)
    recs=records(sources);b=candidate_batch(recs,vocab)
    s=support_logits(sm,b.source)/meta["models"]["support"]["temperature"]
    r,v=candidate_logits(cm,b)
    v=v/meta["models"]["candidate"]["validity_temperature"]
    return to_scored(recs,r.tolist(),v.sigmoid().tolist(),s.softmax(-1).tolist())
