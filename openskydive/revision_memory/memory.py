"""Causal two-image memory and a separately supervised common visual reader."""
from __future__ import annotations

import random
from pathlib import Path
import numpy as np
import torch
from torch import nn

SEEDS = (39101, 39102, 39103)
ARMS = ("joint", "pair", "additive", "direct")
METHODS = ("learned", "pair", "additive", "direct", "gap", "recent", "periodic",
           "time", "change", "random", "pixel", "full")
SHAPE = (3, 48, 80)
FEATURES = 64
FORMAT = "openskydive.ordered-pair.v1"


class FrameModel(nn.Module):
    """No batch normalization, recurrence, timestamp or request enters the frame encoder."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.PixelUnshuffle(2), nn.Conv2d(12, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d((3, 2)), nn.Flatten(), nn.Linear(320, FEATURES),
            nn.LayerNorm(FEATURES), nn.SiLU())
        self.single = nn.Linear(FEATURES, 1)
        self.value = nn.Sequential(nn.Linear(3*FEATURES, 48), nn.SiLU(), nn.Linear(48, 1))
        self.direction = nn.Sequential(nn.Linear(3*FEATURES, 48), nn.SiLU(), nn.Linear(48, 2))

    def encode(self, pixels):
        z = pixels.reshape(-1, *SHAPE).float() / 255
        return self.trunk(z).reshape(*pixels.shape[:-3], FEATURES)

    def pair_logits(self, a, b):
        return self.value(torch.cat((a+b, (a-b).abs(), a*b), -1)).squeeze(-1)

    def directions(self, h, current):
        context = current[:, None].expand_as(h)
        return self.direction(torch.cat((h, context, h-context), -1))


def _tensor(array, device):
    x = np.asarray(array)
    if not x.flags.writeable or not x.flags.c_contiguous:
        x = np.array(x, order="C", copy=True)
    return torch.as_tensor(x, device=device)


def _check_batch(frames, times):
    if frames.ndim != 5 or tuple(frames.shape[-3:]) != SHAPE or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB [batch, frames, 3, 48, 80]")
    if frames.shape[1] < 2 or times.shape != frames.shape[:2]:
        raise ValueError("Each batch item needs two or more frame timestamps")
    if times.dtype.kind not in "iu":
        raise ValueError("Use integer display timestamps in milliseconds")


class OnlineWriter:
    """State between arrivals consists of two uncompressed frames, times, indices and a clock."""
    def __init__(self, method, nets, batch, device):
        if method not in METHODS or method == "full":
            raise ValueError("Use a bounded online policy")
        self.method = method
        self.device = torch.device(device)
        which = {"learned": "joint", "gap": "direct"}.get(method, method)
        self.net = nets[which] if which in ARMS else None
        self.images = torch.zeros((batch, 2, *SHAPE), dtype=torch.uint8, device=device)
        self.indices = torch.full((batch, 2), -1, dtype=torch.long, device=device)
        self.stamps = torch.full_like(self.indices, -1)
        self.clock = torch.zeros((batch, 2), dtype=torch.long, device=device)
        self.step_count = 0

    def state_bytes(self):
        return sum(x.numel()*x.element_size() for x in (self.images, self.indices,
                   self.stamps, self.clock))

    def _rank(self, image, ticks):
        method = self.method
        # Candidate order is always (old0, old1), (old0, incoming), (old1, incoming).
        i, j = [0, 0, 1], [1, 2, 2]
        if method == "change":
            return (image[:, i].float()-image[:, j].float()).abs().sum((2, 3, 4))
        if method == "pixel":
            from .scenario import visible_token
            ranks = []
            for row in image.cpu().numpy():
                token = [visible_token(x) for x in row]
                ranks.append([int(token[a] is not None)+int(token[b] is not None)
                              + int(token[a] is not None and token[b] is not None
                                    and token[a][1] != token[b][1]) for a,b in zip(i,j)])
            return torch.tensor(ranks, device=self.device)
        if method == "random":
            # Stateless, shared priorities across worlds. It never receives a rollout seed.
            q = np.vectorize(lambda n: random.Random(81097+int(n)).random(),
                             otypes=[float])(ticks.cpu().numpy())
            return torch.as_tensor(q[:,i]+q[:,j], device=self.device)
        h = self.net.encode(image)
        if method in ("learned", "pair"):
            value = self.net.pair_logits(h[:,i], h[:,j]).sigmoid()
            if method == "pair":
                return value
        quality = self.net.single(h).squeeze(-1).sigmoid()
        potential = quality[:,i]+quality[:,j]
        if method == "learned":
            return value + 0.25*potential
        if method == "gap":
            return potential.masked_fill((ticks[:,j]-ticks[:,i])<2, -torch.inf)
        return potential

    @torch.inference_mode()
    def push(self, frame, time_ms):
        """Process a single new image per batch item. Does not see when queries arrive."""
        frame, time_ms = np.asarray(frame), np.asarray(time_ms)
        batch = self.images.size(0)
        if frame.shape != (batch,*SHAPE) or frame.dtype != np.uint8:
            raise ValueError("Expected one uint8 RGB frame per stream")
        if time_ms.shape != (batch,) or time_ms.dtype.kind not in "iu":
            raise ValueError("Expected integer milliseconds per stream")
        t = self.step_count
        incoming = _tensor(frame, self.device)
        absolute = _tensor(time_ms.astype(np.int64,copy=False), self.device)
        if t == 0:
            self.clock[:,0] = absolute
        elapsed = absolute-self.clock[:,0]
        if t and bool((elapsed<=self.clock[:,1]).any()):
            raise ValueError("Display timestamps must increase")
        if t < 2:
            self.images[:,t].copy_(incoming)
            self.stamps[:,t] = elapsed
            self.indices[:,t] = t
        elif self.method in ("recent","periodic","time"):
            advance = torch.ones_like(elapsed, dtype=torch.bool)
            if self.method == "periodic" and t % 8 != 0:
                advance.fill_(False)
            if self.method == "time":
                advance = (elapsed//400) != (self.clock[:,1]//400)
            self.images[:,0] = torch.where(advance[:,None,None,None], self.images[:,1], self.images[:,0])
            self.images[:,1] = torch.where(advance[:,None,None,None], incoming, self.images[:,1])
            self.indices[:,0] = torch.where(advance, self.indices[:,1], self.indices[:,0])
            self.indices[:,1] = torch.where(advance, t, self.indices[:,1])
            self.stamps[:,0] = torch.where(advance, self.stamps[:,1], self.stamps[:,0])
            self.stamps[:,1] = torch.where(advance, elapsed, self.stamps[:,1])
        else:
            images = torch.cat((self.images, incoming[:,None]),1)
            stamps = torch.cat((self.stamps,elapsed[:,None]),1)
            ticks = torch.cat((self.indices, torch.full_like(elapsed[:,None],t)),1)
            best = self._rank(images,ticks).argmax(1)
            col = torch.stack(((best==2).long(), 1+(best!=0).long()),1)
            row = torch.arange(batch,device=self.device)[:,None]
            self.images.copy_(images[row,col])
            self.indices.copy_(ticks[row,col])
            self.stamps.copy_(stamps[row,col])
        self.clock[:,1] = elapsed
        self.step_count += 1

    def snapshot(self):
        if self.step_count<2:
            raise ValueError("Two inputs are required for a snapshot")
        return tuple(x.detach().cpu().numpy().copy() for x in (self.images,self.stamps,self.indices))


class Memory:
    """A bundle for comparisons. Only the selected scorer and the direct reader are required."""
    def __init__(self,nets,device="cpu"):
        self.device=torch.device(device)
        self.nets={k:v.to(self.device).eval() for k,v in nets.items()}

    def new_writer(self,method="learned",batch=1):
        return OnlineWriter(method,self.nets,batch,self.device)

    def batch_select(self,frames,times_ms,method="learned"):
        frames,times_ms=np.asarray(frames),np.asarray(times_ms)
        _check_batch(frames,times_ms)
        if method=="full":
            return np.tile(np.arange(frames.shape[1],dtype=np.int64),(len(frames),1))
        w=self.new_writer(method,len(frames))
        for t in range(frames.shape[1]):
            w.push(frames[:,t],times_ms[:,t])
        return w.indices.detach().cpu().numpy().copy()

    def select(self,frames,times_ms,method="learned"):
        return self.batch_select(np.asarray(frames)[None],np.asarray(times_ms)[None],method)[0]

    @torch.inference_mode()
    def batch_read(self,cache,times_ms,current):
        cache,times_ms,current=map(np.asarray,(cache,times_ms,current))
        _check_batch(cache,times_ms)
        if current.shape!=(len(cache),*SHAPE) or current.dtype!=np.uint8:
            raise ValueError("Expected uint8 fork image per stream")
        if np.any(times_ms[:,1:]<=times_ms[:,:-1]):
            raise ValueError("Read the cache in chronological order")
        net=self.nets["direct"]
        h=net.encode(_tensor(cache,self.device))
        z=net.encode(_tensor(current,self.device))
        d=net.directions(h,z)
        if cache.shape[1]>2:
            # Strictly ordered pairs. Full history is a larger diagnostic, not a write policy.
            q=net.single(h).squeeze(-1).sigmoid().clamp_min(1e-8)
            weight=(q[:,:,None]*q[:,None,:]).triu(1)
            pair_weights=torch.stack((weight.sum(2),weight.sum(1)),1)
            pair_weights=pair_weights/pair_weights.sum(-1,keepdim=True)
            d=torch.bmm(pair_weights,d)
        result=d.cpu().numpy().copy()
        if not np.isfinite(result).all():raise FloatingPointError("Nonfinite reader output")
        return result

    def read(self,cache,times_ms,current):
        return self.batch_read(np.asarray(cache)[None],np.asarray(times_ms)[None],np.asarray(current)[None])[0]

    def read_details(self,cache,times_ms,current):
        logits=self.read(cache,times_ms,current)
        x=np.exp(logits-logits.max(axis=1,keepdims=True))
        return logits,x.max(axis=1)/x.sum(axis=1)


def load_memory(path: str | Path,device="cpu"):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["format"]!=FORMAT or set(data["nets"])!=set(ARMS):
        raise ValueError("Unsupported memory checkpoint")
    nets={}
    for key,state in data["nets"].items():
        net=FrameModel()
        net.load_state_dict(state,strict=True)
        nets[key]=net
    return Memory(nets,device)


def load_writer(path,device="cpu"):
    return load_memory(path,device).select
