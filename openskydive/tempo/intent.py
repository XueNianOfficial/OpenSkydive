"""Tempo B. Text-only selective intent recognition, with no authority to issue actions."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import torch
from torch import nn

from ..revision_memory.time_worker import LABELS, PROMPT_SHA

ARMS = ("raw", "confidence", "lexical", "learned", "agree", "reject")
SEEDS = (861011, 861012, 861013)
VERSION = "tempo-intent-1"
CONFIDENCE = .90
MAX_LENGTH = 128
ROOT = Path(__file__).resolve().parents[2]
TRAINED = ROOT / "artifacts/tempo/intent/locked01"

# Weak local features shared by the lexical comparison and the main network.
# Detection does not imply that an action was actually requested.
_PATTERNS = {
    "first": (
        r"第[一1壹](?!秒)|头(?:一)?[回个张次轮波]|首[回个张次轮波先闪]|最[先早初]|"
        r"(?:率先|先|早|起初|开头|打头|在前|前面)(?:开始|出现|有|发|变|点|先|那次|些|一些|一点)?[亮闪光]|"
        r"较早|亮得早|亮在前|前[一1]?(?:回|次|个|张|轮|波)|最开始"
    ),
    "second": (
        r"第[二2贰两]|末[回个张次轮波闪]|最[晚迟]|最后(?:才|一|那)?[次个张回闪亮轮波]|"
        r"(?:后|后来|后面|随后|之后|晚|迟|接着|靠后)(?:才|出现|开始|再|发|变|点|些|一些|一点|一步)?[亮闪光]|"
        r"较[晚迟]|亮得晚|亮在后|后[一1]?(?:回|次|个|张|轮|波)"
    ),
    "hold": (
        r"暂停|暂缓|缓一缓|停[着下住在一会顿留]|先停|停一停|停手|悬[着停在]|待命|稍[等候]|"
        r"等[我候一着下会通知到几]|先等|等一等|等等|按[住着下压]|压[住着]|保持|"
        r"(?:别|不[要许准能]?|先不)(?:再|急着|继续)?(?:松|撒手|抬|动|放|拖|释放|操作|落下|落地)"
    ),
    "cancel": (
        r"取消|撤[销回掉走消除]|放弃|复原|还原|恢复|退回|拿回|收回|作[废罢]|算了|不算数|"
        r"(?:别|不[再要想用]?)留|不[再要想用]?(?:复制|拷贝|做了)|不要了|不要这[个份次]|"
        r"中止|终止|退出|丢[弃掉]|删掉|扔掉"
    ),
    "time": (
        r"(?<!第)(?:[一1壹]秒(?:钟)?|[1一]千毫秒|1000毫秒)(?:前|之前|以前)|"
        r"(?:前|回|上|倒|退|溯|推|距)(?:(?:约|大概|大约|差不多|数|推|看|到|了|近|整)){0,2}"
        r"(?:[一1壹]秒(?:钟)?|1000毫秒|[1一]千毫秒)|上秒"
    ),
    "negation": r"并非|不是|不[选用要对再必]|别[选用放拖去]|说[反错]|没[有要让说]|不算|无效|不作数|作废",
    "revision": (
        r"更正|改口|纠正|改[到放为成选]|而是|是要|先前|之前|刚才|现在|实际|真正|以这|"
        r"最后(?:定|决定|选|要)|最终|正确|不对[,。]|说错了[,。]|听我|只(?:要|选|执行)"
    ),
    "uncertain": (
        r"不[是太敢好很]?(?:确定|肯定|清楚|知道|记得|明白)|(?:没|未)(?:有)?(?:想|定|决|把握|确定|听清|说清)|"
        r"犹豫|拿不定|记不清|忘了|好像|可能|也许|或许|大概是|似乎|随便|都行|任意|你(?:自己)?[选定猜]|"
        r"看着办|分不清|不一定|搞不清|没准|考虑|说不准|难说|任选|我猜"
    ),
    "alternative": (
        r"还是|或者?|要么|二选一|同时|一起执行|都(?:要|选|放|执行|照做)|两[个张次]都|"
        r"一并|又要|并且|也有效|还要|都可以"
    ),
    "question": r"[?吗呢]|哪[个张次一回边里种]|第几|什么|谁|怎么|是否|能不能|要不要|可不可以|应不应该|对不对|是不是|行不行",
    "conditional": r"如果|假[如设]|倘若|要是|假使|万一|只要|条件|下次|明天|将来|以后再|等到|才可以",
    "report": (
        r"(?:他|她|它|别人|人家|有人|对方|同事|对面|你)(?:们)?(?:刚才|曾经|刚|已经|之前)?(?:说|问|让|提|想|讲|叫|建议|商量)|"
        r"听说|转述|举例|例子|比如|假装|重复|复述|引[用述]|曾经|记[录下]|念一遍|读一遍|只是说|开玩笑"
    ),
    "unsupported": (
        r"第[三四五3-9]|[两二三四五六七八九十半2-9]秒|[1一]秒(?:钟)?(?:后|以后|之后)|"
        r"(?:亮了?|持续|时长)[一1]秒|[左右上下]边|[左右]侧|更亮|最亮|颜色|红色|蓝色|绿色"
    ),
}
PATTERNS = {key: re.compile(value) for key, value in _PATTERNS.items()}
TAG_NAMES = tuple(PATTERNS)
TAG_COUNT = len(TAG_NAMES)
TAG_SHA = hashlib.sha256(json.dumps(_PATTERNS, ensure_ascii=False).encode()).hexdigest()


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def tags(text: str) -> tuple[list[list[int]], list[str], list[str]]:
    """Produce local span indicators. Lexical vetoes are computed independently of the model."""
    marks = [[0] * TAG_COUNT for _ in text]
    hits = set()
    for i, (name, regex) in enumerate(PATTERNS.items()):
        for match in regex.finditer(text):
            hits.add(name)
            for j in range(match.start(), match.end()):
                marks[j][i] = 1
    targets = [label for label in LABELS[:-1] if label in hits]
    reasons = [name for name in TAG_NAMES if name in hits and name in {
        "uncertain", "alternative", "question", "conditional", "report", "unsupported"}]
    if not targets:
        reasons.append("missing_target")
    if len(targets) > 1 and "revision" not in hits:
        reasons.append("mixed_targets")
    if "negation" in hits and "revision" not in hits and not set(targets) <= {"hold", "cancel"}:
        reasons.append("negated_target")
    return marks, targets, reasons


class IntentNet(nn.Module):
    """Factor P(intent) into P(clear) and P(active meaning | clear)."""

    def __init__(self, size: int, use_tags: bool):
        super().__init__()
        self.use_tags = use_tags
        extra = TAG_COUNT if use_tags else 0
        self.emb = nn.Embedding(size + 2, 24, padding_idx=0)
        self.project = nn.Linear(24 + extra, 32)
        self.convs = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=d, padding=d) for d in (1, 2, 4, 8))
        self.norms = nn.ModuleList(nn.LayerNorm(32) for _ in self.convs)
        self.head = nn.Sequential(
            nn.Linear(64 + extra, 48), nn.SiLU(), nn.Dropout(.1), nn.Linear(48, len(LABELS))
        )

    def forward(self, ids: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
        valid = ids.ne(0).unsqueeze(-1)
        x = self.emb(ids)
        if self.use_tags:
            x = torch.cat([x, spans], dim=-1)
        x = self.project(x) * valid
        for norm, conv in zip(self.norms, self.convs, strict=True):
            update = conv(x.transpose(1, 2)).transpose(1, 2)
            x = (x + nn.functional.silu(norm(update))) * valid
        pooled = [x.sum(1) / valid.sum(1).clamp_min(1), x.masked_fill(~valid, -1e4).amax(1)]
        if self.use_tags:
            pooled.append(spans.amax(1))
        return self.head(torch.cat(pooled, dim=-1))


def probabilities(out: torch.Tensor) -> torch.Tensor:
    clear = out[..., -1:].sigmoid()
    return torch.cat([clear * out[..., :-1].softmax(-1), 1. - clear], dim=-1)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _qwen(logits):
    values = tuple(float(v) for v in logits)
    if len(values) != len(LABELS) or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected six finite T1 candidate logits")
    idx = max(range(len(values)), key=values.__getitem__)
    weights = [math.exp(v - values[idx]) for v in values]
    z = sum(weights)
    return LABELS[idx], [v / z for v in weights]


def _top(scores):
    return LABELS[max(range(len(LABELS)), key=scores.__getitem__)]

class IntentGuard:
    """Only decide after the *same* input's T1 answer. Never replaces one action with another."""

    def __init__(self, folder=TRAINED):
        folder = Path(folder)
        path = folder / "manifest.json"
        data = json.loads(path.read_text(encoding="utf8"))
        if (data["version"] != VERSION or tuple(data["labels"]) != LABELS
                or tuple(data["seeds"]) != SEEDS or data["tag_sha256"] != TAG_SHA
                or data["prompt_sha256"] != PROMPT_SHA or data["use_tags"] is not True):
            raise ValueError("Wrong Tempo intent manifest")
        self.vocab = data["vocab"]
        if sorted(self.vocab.values()) != list(range(2, len(self.vocab) + 2)):
            raise ValueError("Invalid character indices")
        self.cutoff = float(data["cutoff"])
        if not .5 <= self.cutoff <= 1.:
            raise ValueError("Invalid calibrated threshold")
        self.models = []
        with torch.random.fork_rng(devices=[]):
            for seed in SEEDS:
                weight = folder / f"{seed}.pt"
                if file_sha(weight) != data["weights"][str(seed)]:
                    raise ValueError("Wrong Tempo intent weight hash")
                state = torch.load(weight, map_location="cpu", weights_only=True)
                if state["version"] != VERSION or state["seed"] != seed or state["use_tags"] is not True:
                    raise ValueError("Wrong Tempo intent checkpoint")
                model = IntentNet(len(self.vocab), True)
                model.load_state_dict(state["state_dict"], strict=True)
                self.models.append(model.eval().requires_grad_(False))
        self._metadata = {k: v for k, v in data.items() if k != "vocab"}
        self._metadata.update(
            manifest_sha256=file_sha(path), vocab_size=len(self.vocab),
            arms=list(ARMS), qwen_confidence=CONFIDENCE, max_length=MAX_LENGTH,
        )

    def metadata(self) -> dict:
        return json.loads(json.dumps(self._metadata))

    @torch.inference_mode()
    def probe(self, text: str) -> dict:
        """Only the delivered text is available, no Qwen output, receipt time, ID or history."""
        text = normalize(text)
        if 0 < len(text) <= MAX_LENGTH:
            marks, targets, reasons = tags(text)
            ids = torch.tensor([[self.vocab.get(c, 1) for c in text]], dtype=torch.long)
            spans = torch.tensor([marks], dtype=torch.float32)
            votes = torch.stack([probabilities(m(ids, spans)[0]) for m in self.models])
            scores = votes.mean(0).tolist()
            votes = votes.tolist()
        else:
            # No truncation. A correction past the cutoff could reverse a valid first clause.
            targets, reasons = [], ["empty" if not text else "over_length"]
            scores = [0.] * (len(LABELS) - 1) + [1.]
            votes = [list(scores) for _ in SEEDS]
        return dict(
            prediction=_top(scores), probabilities=scores, clear_probability=1. - scores[-1],
            seed_predictions=[_top(v) for v in votes], seed_probabilities=votes,
            lexical_targets=targets, lexical_reasons=reasons,
        )

    def explain(self, probe: dict, logits) -> dict:
        """Audit one answer. Returned reasons describe a veto, not physical actions."""
        raw, scores = _qwen(logits)
        clear = float(probe["clear_probability"])
        if not 0. <= clear <= 1. or probe["prediction"] not in LABELS:
            raise ValueError("Invalid local intent output")
        lexical = list(probe["lexical_reasons"])
        if raw not in probe["lexical_targets"]:
            lexical.append("no_support_for_qwen")
        learned = [] if clear >= self.cutoff else ["below_clear_cutoff"]
        agreement = learned.copy()
        if raw != probe["prediction"]:
            agreement.append("different_intents")
        reasons = dict(
            raw=[],
            confidence=[] if max(scores) >= CONFIDENCE else ["low_candidate_confidence"],
            lexical=lexical, learned=learned, agree=agreement, reject=["always_reject"],
        )
        decisions = {arm: "unsure" if reasons[arm] else raw for arm in ARMS}
        return dict(
            decisions=decisions, qwen_prediction=raw, qwen_probabilities=scores,
            qwen_confidence=max(scores), clear_cutoff=self.cutoff, reasons=reasons,
        )

    def decide(self, probe: dict, logits) -> dict[str, str]:
        return self.explain(probe, logits)["decisions"]
