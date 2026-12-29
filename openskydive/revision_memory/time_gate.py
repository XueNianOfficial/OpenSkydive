"""Score the two retained millisecond references. No image, branch or identity enters the gate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT=Path(__file__).resolve().parents[2]
TRAINED=ROOT/"artifacts/time/train01"
VISUAL=ROOT/"artifacts/memory/robust/79501.pt"
SEEDS=(731351,731352,731353)
METHODS=("learned","nearest","uniform","reply_time")
VERSION="t1-relative-score-v1"


@dataclass(frozen=True)
class Kept:
    images: np.ndarray
    stamps: np.ndarray
    indices: np.ndarray
    first_ms: int
    last_ms: int
    length: int

    def uniform_ms(self):
        return self.first_ms+self.indices.astype(np.float64)*(self.last_ms-self.first_ms)/(self.length-1)


def keep_streams(memory,frames,elapsed,at_fork_ms):
    """Each row is independent. The fork clock is used only after the last frame was written."""
    if elapsed.ndim!=2:
        raise ValueError("Bad clock batch")
    n=len(elapsed)
    length=elapsed.shape[1]
    if length<2 or frames.shape[:2]!=(n,length) or at_fork_ms.shape!=(n,):
        raise ValueError("Bad stream batch")
    writer=memory.new_writer("learned",batch=n)
    for t in range(length):
        writer.push(frames[:,t],elapsed[:,t])
    images,stamps,indices=writer.snapshot()
    out=[]
    for k in range(n):
        first,last=-int(at_fork_ms[k]),int(elapsed[k,-1]-at_fork_ms[k])
        times=stamps[k].astype(np.int64)-at_fork_ms[k]
        if not(first<=times[0]<times[1]<=last<0):
            raise RuntimeError("Invalid retained clock")
        out.append(Kept(images[k].copy(),times,indices[k].copy(),first,last,length))
    return out


def relative_ms(stamps,receipt_tick,delay_ns=0):
    """Reference is one second before text onset. Nonzero delay is the registered negative control."""
    stamps=np.asarray(stamps,dtype=np.float64)
    if stamps.shape[-1]!=2 or not np.isfinite(stamps).all() or not np.all(stamps[...,0]<stamps[...,1]):
        raise ValueError("Expected exactly two finite increasing stamps")
    if receipt_tick not in (2,4) or delay_ns<0 or not np.isfinite(delay_ns):
        raise ValueError("Unexpected request clock")
    return stamps-50*receipt_tick+1000-delay_ns/1e6


class GateNet(nn.Module):
    """A shared scalar score function. Exchange the candidates, and their logits exchange too."""
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,16),nn.SiLU(),
                                 nn.Linear(16,1,bias=False))

    def forward(self,seconds):
        if seconds.ndim!=2 or seconds.size(-1)!=2:
            raise ValueError("Expected candidate pairs")
        return self.score(seconds.unsqueeze(-1)).squeeze(-1)


class TimeGate:
    def __init__(self,models):
        if len(models)!=len(SEEDS):
            raise ValueError("Requires all three seeds")
        self.models=tuple(m.eval().requires_grad_(False) for m in models)

    @torch.inference_mode()
    def votes(self,delta_ms):
        values=np.asarray(delta_ms,dtype=np.float64)
        if values.ndim!=2 or values.shape[1]!=2 or not np.isfinite(values).all():
            raise ValueError("Expected finite paired offsets in ms")
        seconds=torch.as_tensor(values/1000,dtype=torch.float32)
        return torch.stack([m(seconds).softmax(-1) for m in self.models],dim=1).numpy()

    def evaluate(self,kept,receipt_tick,host_ready_ns):
        """Return four candidate decisions plus the three seed votes for each timestamp source."""
        real=relative_ms(np.stack([k.stamps for k in kept]),receipt_tick)
        uniform=relative_ms(np.stack([k.uniform_ms() for k in kept]),receipt_tick)
        reply=relative_ms(np.stack([k.stamps for k in kept]),receipt_tick,host_ready_ns)
        offsets=np.stack([real,real,uniform,reply])
        # Always evaluate all alternatives on the same batch. The direct rule ignores the network.
        estimates=self.votes(np.concatenate([real,uniform,reply])).reshape(3,len(kept),3,2)
        votes=estimates[[0,0,1,2]]
        table=votes.mean(2).argmax(-1)
        table[1]=np.abs(real).argmin(-1)
        return table,offsets,votes


def load_gate(path=TRAINED):
    models=[]
    for seed in SEEDS:
        data=torch.load(Path(path)/f"{seed}.pt",map_location="cpu",weights_only=True)
        if data["seed"]!=seed or data["format"]!=VERSION:
            raise ValueError("Wrong time gate")
        model=GateNet()
        model.load_state_dict(data["weights"],strict=True)
        models.append(model)
    return TimeGate(models)
