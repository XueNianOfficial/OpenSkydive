"""Small CPU shadow-only learned semantic plan verifier.

The verifier scores a bounded proposed ordered OPEN sequence. It never
generates, returns or dispatches motor actions, and no runtime mode imports
it. Learned scores are not authorization. Synthetic data and calibration
are separate from any real Qwen inference.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .learned_navigation_data import APPS, CONTEXTS, LABELS, MAX_PLAN, candidates

MAX_TEXT = 160
BAG_SIZE = 1024
CHAR_EMBED = 48
HIDDEN = 32
CONTEXT_EMBED = 16
DROPOUT = 0.15
PAD, UNK = 0, 1
APP_ID = {a: i+1 for i, a in enumerate(APPS)}
# No metadata versus an explicitly missing predecessor receives the same
# feature, rather than an oracle label supplied by the evaluator.
_CONTEXT_FEATURES = tuple(c for c in CONTEXTS if c != "missing")
CONTEXT_ID = {c: i for i, c in enumerate(_CONTEXT_FEATURES)}
CONTEXT_ID["missing"] = CONTEXT_ID["none"]
N_CONTEXT = len(_CONTEXT_FEATURES)
BAG_DIM = BAG_SIZE + len(APPS) + 1 + N_CONTEXT
LABEL_ID = {label: i for i, label in enumerate(LABELS)}
EXACT_ID = LABEL_ID["exact"]


@dataclass(frozen=True)
class Vocab:
    chars: dict[str, int]

    @classmethod
    def from_training(cls, sources):
        return cls({c: i+2 for i, c in enumerate(sorted(set().union(*(set(s.text) for s in sources))))})

    @property
    def size(self):
        return max(self.chars.values(), default=1) + 1

    def encode(self, text: str):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise ValueError("Text outside the bounded CPU verifier")
        return [self.chars.get(c, UNK) for c in text]


def context_category(metadata: dict | None) -> str:
    """Map independently supplied context fields, not text, to features.

    This categorization is not execution permission. Coarse tied clock or
    malformed values are invalid; the actual runtime must own its epoch.
    """
    if metadata is None:
        return "none"
    required = {
        "current_session", "predecessor_session", "current_version", "predecessor_version",
        "submitted_at", "invalidated_at", "observed_at",
    }
    if not isinstance(metadata, dict) or set(metadata) != required:
        return "missing"
    a, b = metadata["current_session"], metadata["predecessor_session"]
    if type(a) is not str or type(b) is not str or not a.strip() or a != b:
        return "cross_session"
    v, p = metadata["current_version"], metadata["predecessor_version"]
    if type(v) is not int or type(p) is not int or p <= 0 or v != p + 1:
        return "wrong_version"
    start, stop, seen = (metadata["submitted_at"], metadata["invalidated_at"], metadata["observed_at"])
    if stop is None:
        return "missing_invalidation"
    if not all(type(x) in (int, float) and 0 <= x <= 2**53 and math.isfinite(x) for x in (start,stop,seen)):
        return "bad_clock"
    return "valid" if start <= stop < seen else "bad_clock"


def _hashed_bag(text: str):
    feats = torch.zeros(BAG_SIZE, dtype=torch.float32)
    tokens = list(text) + [text[i:i+2] for i in range(len(text)-1)]
    for token, count in Counter(tokens).items():
        bucket = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big") % BAG_SIZE
        feats[bucket] += math.log1p(count)
    denom = feats.norm().clamp_min(1.0)
    return feats / denom


@dataclass
class Batch:
    source: torch.Tensor
    source_len: torch.Tensor
    plan: torch.Tensor
    plan_len: torch.Tensor
    context: torch.Tensor
    bag: torch.Tensor
    labels: torch.Tensor

    def select(self, indices):
        return Batch(*(arr[indices] for arr in (self.source,self.source_len,self.plan,
                                                self.plan_len,self.context,self.bag,self.labels)))

    def __len__(self):
        return self.labels.numel()


def encode_rows(rows, vocab: Vocab) -> Batch:
    """Rows: (text, ordered app tuple, context category, label-or-None)."""
    n = len(rows)
    source = torch.zeros((n,MAX_TEXT), dtype=torch.long)
    plan = torch.zeros((n,MAX_PLAN), dtype=torch.long)
    source_len = torch.empty(n,dtype=torch.long)
    plan_len = torch.empty(n,dtype=torch.long)
    context = torch.empty(n,dtype=torch.long)
    labels = torch.empty(n,dtype=torch.long)
    bag = torch.zeros((n,BAG_DIM),dtype=torch.float32)
    source_cache = {}
    for i,(text, actions, ctx, label) in enumerate(rows):
        if not 1 <= len(actions) <= MAX_PLAN or any(a not in APP_ID for a in actions):
            raise ValueError("Candidate outside bounded OPEN-only vocabulary")
        if ctx not in CONTEXT_ID:
            raise ValueError("Unknown context category")
        if text not in source_cache:
            source_cache[text] = (vocab.encode(text), _hashed_bag(text))
        chars, feats = source_cache[text]
        ids = [APP_ID[a] for a in actions]
        source[i,:len(chars)] = torch.tensor(chars)
        plan[i,:len(ids)] = torch.tensor(ids)
        source_len[i], plan_len[i], context[i] = len(chars),len(ids),CONTEXT_ID[ctx]
        labels[i] = -1 if label is None else LABEL_ID[label]
        bag[i,:BAG_SIZE] = feats
        for app,count in Counter(ids).items():
            bag[i,BAG_SIZE+app-1] = count/MAX_PLAN
        bag[i,BAG_SIZE+len(APPS)] = len(ids)/MAX_PLAN
        bag[i,BAG_SIZE+len(APPS)+1+CONTEXT_ID[ctx]] = 1
    return Batch(source,source_len,plan,plan_len,context,bag,labels)


def dataset(sources, vocab):
    records = [(s,p) for s in sources for p in candidates(s)]
    rows = [(s.text,p.plan,s.context,p.label) for s,p in records]
    return encode_rows(rows,vocab), records


class BagVerifier(nn.Module):
    """No candidate order. Same source/context and same plan bag => same input."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(BAG_DIM,len(LABELS))

    def forward(self,batch):
        return self.linear(batch.bag)


class SequenceVerifier(nn.Module):
    """Ordered plan attends to a bidirectional source character encoder."""

    def __init__(self,vocab_size):
        super().__init__()
        self.char = nn.Embedding(vocab_size,CHAR_EMBED,padding_idx=PAD)
        self.app = nn.Embedding(len(APPS)+1,CHAR_EMBED,padding_idx=PAD)
        self.position = nn.Embedding(MAX_PLAN,CHAR_EMBED)
        self.ctx = nn.Embedding(N_CONTEXT,CONTEXT_EMBED)
        self.reader = nn.GRU(CHAR_EMBED,HIDDEN,batch_first=True,bidirectional=True)
        self.query = nn.Linear(CHAR_EMBED,HIDDEN*2)
        self.plan_reader = nn.GRU(CHAR_EMBED+HIDDEN*2+CONTEXT_EMBED,HIDDEN,batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN*4+HIDDEN+CONTEXT_EMBED+len(APPS)+1,64),
            nn.GELU(),nn.Dropout(DROPOUT),nn.Linear(64,len(LABELS)),
        )

    def forward(self,batch):
        # Trim padding inside this batch, retaining exact lengths.
        smax = int(batch.source_len.max())
        pmax = int(batch.plan_len.max())
        source = batch.source[:,:smax]
        plan = batch.plan[:,:pmax]
        s = self.char(source)
        packed = pack_padded_sequence(s,batch.source_len.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_ = self.reader(packed)
        encoded,_ = pad_packed_sequence(encoded,batch_first=True,total_length=smax)
        mask = torch.arange(smax,device=source.device)[None,:] < batch.source_len[:,None]
        context = self.ctx(batch.context)
        p = self.app(plan) + self.position(torch.arange(pmax,device=plan.device))[None,:,:]
        query = self.query(p)
        logits = torch.bmm(query,encoded.transpose(1,2)) / math.sqrt(HIDDEN*2)
        logits = logits.masked_fill(~mask[:,None,:],torch.finfo(logits.dtype).min)
        aligned = torch.bmm(logits.softmax(-1),encoded)
        plan_input = torch.cat((p,aligned,context[:,None,:].expand(-1,pmax,-1)),dim=-1)
        packed_plan = pack_padded_sequence(plan_input,batch.plan_len.cpu(),batch_first=True,enforce_sorted=False)
        _,h = self.plan_reader(packed_plan)
        mean = (encoded*mask[:,:,None]).sum(1)/batch.source_len[:,None]
        top = encoded.masked_fill(~mask[:,:,None],torch.finfo(encoded.dtype).min).max(1).values
        counts = batch.bag[:,BAG_SIZE:BAG_SIZE+len(APPS)+1]
        return self.head(torch.cat((mean,top,h[-1],context,counts),dim=-1))


@dataclass(frozen=True)
class ShadowVerdict:
    status: str
    probabilities: tuple[float,...] | None
    reason: str

    @property
    def commit_authorized(self):
        return False


@dataclass
class VerifierBundle:
    model: nn.Module
    vocab: Vocab
    temperature: float
    threshold: float

    @torch.no_grad()
    def score(self, text: str, plan: tuple[str,...], context: str = "none") -> ShadowVerdict:
        try:
            batch = encode_rows([(text,plan,context,None)],self.vocab)
            self.model.eval()
            p = (self.model(batch)/self.temperature).softmax(-1)[0]
            values = tuple(float(v) for v in p)
            if not all(math.isfinite(x) for x in values):
                raise ValueError("Nonfinite score")
        except (ValueError, TypeError, RuntimeError, UnicodeError):
            return ShadowVerdict("abstain",None,"Unsupported verifier input")
        return ShadowVerdict("exact_shadow" if values[EXACT_ID] >= self.threshold else "abstain",
                             values,"Learned audit score only; never dispatch")


def load_bundle(directory: Path, *, model_name: str = "sequence") -> VerifierBundle:
    """Load verified local researcher weights, not an arbitrary remote model."""
    from safetensors.torch import load_file
    meta = json.loads((directory/"bundle.json").read_text(encoding="utf-8"))
    vocab = Vocab(meta["vocab"])
    config = meta["models"][model_name]
    fname = {"sequence":"sequence.safetensors","bag":"bag.safetensors"}[model_name]
    path = directory/fname
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["weights_sha256"]:
        raise ValueError("Local verifier weight digest mismatch")
    model = SequenceVerifier(vocab.size) if model_name=="sequence" else BagVerifier()
    model.load_state_dict(load_file(str(path),device="cpu"))
    model.eval()
    return VerifierBundle(model,vocab,float(config["temperature"]),float(config["threshold"]))
