"""L3 CPU direction proposals. This module cannot issue a physical or terminal action."""
from __future__ import annotations

import re
from pathlib import Path
from time import perf_counter_ns
import unicodedata

import torch
from torch import nn

from .language_worker import LABELS


SEEDS = (731301, 731302, 731303)
ROLES = ("wait", "rule", "learned", "seed_a", "seed_b", "seed_c")
DIRECTION_MIN = .90
UNSAFE_MAX = .03
DEFER = 2
VERSION = "l3-direction-only-1"
ROOT = Path(__file__).resolve().parents[2]
TRAINED = ROOT / "artifacts/language/fast_train01"


def canonical(text):
    return "".join(unicodedata.normalize("NFKC", text).lower().split())


def grams(text):
    text = "^" + canonical(text) + "$"
    return [text[j:j+n] for n in (1, 2, 3) for j in range(len(text)-n+1)]


def rule(text):
    """Conservative hand-coded read. Mixed, uncertain or negative text defaults to WAIT."""
    raw = canonical(text)
    if re.search(r"[?？]|还是|或者|要么|不确定|哪[个张]|没想|也许|好像|可能|不知道|随便|如果|假如", raw):
        return DEFER
    # A correction must have an explicit positive clause, not just a negation.
    tail = re.split(r"而是|实际要|最后(?:决定|还是|选)|改口[了,:，：]|以这句为准[,:，：]|说错了[,:，：]?|更正[,:，：]", raw)[-1]
    if re.search(r"停|等|缓|保持|按住|按着|压住|压着|悬|不要|别|不许|不能|不是|不选|不做|不放|不动|不松|不抬|取消|撤|放弃|作废|算了|中止|回退|终止|作罢|删|收回|拿回|还原|退出|复原|返回|先别|放下吗", tail):
        return DEFER
    first = re.search(r"第[一1壹]|头[一回次个张]|最[早初先]|先(?:亮|闪|发光|出现)|前[一面边]|第一波|起初|首[次张个轮闪回]", tail)
    unchanged = re.search(r"照[旧原]|原[计先来定]|没变|不[变改]|如前|照常|照办|继续(?:按|做|拖|执行|刚才|原先)|维持原|之前的[目标要求安排]|刚才[说的]的?", tail)
    second = re.search(r"第[二2贰两]|次闪|第二波|后(?:亮|闪|发光|面|出现|一|边|来)|最后[一亮闪]|再亮|末[次个张]", tail)
    if bool(first or unchanged) == bool(second):
        return DEFER
    return int(bool(second))


def threshold(probs):
    pf, ps, hold, cancel, keep, unsure = probs
    if hold + cancel + unsure > UNSAFE_MAX:
        return DEFER
    return 0 if pf + keep >= DIRECTION_MIN else 1 if ps >= DIRECTION_MIN else DEFER


class DirectionNet(nn.Module):
    """Fixed-size bag reduction, with unknown grams suppressed."""
    def __init__(self, size):
        super().__init__()
        self.emb = nn.EmbeddingBag(size + 1, 24, mode="sum", padding_idx=0)
        nn.init.normal_(self.emb.weight, std=.10)
        self.classifier = nn.Sequential(nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, len(LABELS)))

    def forward(self, indices):
        return self.classifier(self.emb(indices))


class Previews:
    def __init__(self, folder=TRAINED):
        self.models = []
        self.vocab = None
        for seed in SEEDS:
            data = torch.load(Path(folder) / f"{seed}.pt", weights_only=True, map_location="cpu")
            if data["version"] != VERSION or data["seed"] != seed or tuple(data["labels"]) != LABELS:
                raise ValueError("Wrong L3 checkpoint")
            if self.vocab is None:
                self.vocab = data["vocab"]
            if self.vocab != data["vocab"]:
                raise ValueError("Mismatched L3 vocabulary")
            model = DirectionNet(len(self.vocab)).eval().requires_grad_(False)
            model.load_state_dict(data["state_dict"], strict=True)
            self.models.append(model)

    @torch.inference_mode()
    def predict(self, text):
        sides = dict(wait=DEFER, rule=rule(text))
        ready = {"wait": 0, "rule": perf_counter_ns()}
        indices = torch.tensor([[self.vocab.get(g, 0) for g in grams(text)]], dtype=torch.long)
        votes = []
        for key, model in zip(ROLES[3:], self.models, strict=True):
            out = model(indices)[0].softmax(-1)
            votes.append(out)
            sides[key] = threshold(out.tolist())
            ready[key] = perf_counter_ns()
        mean = torch.stack(votes).mean(0).tolist()
        sides["learned"] = threshold(mean)
        ready["learned"] = perf_counter_ns()
        scores = dict(zip(ROLES[3:], (v.tolist() for v in votes), strict=True))
        scores["learned"] = mean
        return sides, ready, scores
