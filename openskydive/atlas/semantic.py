"""Local frozen Qwen 3.5 text/vision tower and constrained plan interface."""

import os
import re
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F

from . import CODES, MEMORIZE, NAMES, RECALL, ROOT

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
PREFIX = "理解这条中文指令，区分记住当前工具和保留原来的设置。用户的话是："
VISUAL_PREFIX = "在无文字的桌面中定位此功能的图标。功能："
VOCAB = dict(zip(NAMES + ("常用", "记住"), CODES + RECALL + MEMORIZE))
SYSTEM = (
    "按照最终意图列出点击目标，保持顺序。只输出名称，以竖线分隔。"
    "同一个操作需要重复几次，就要在序列中写出几次，禁止合并。名称严格从以下列表选择："
    + "、".join(NAMES + ("常用",))
    + "。"
    "用户中途改口、反悔、撤销先前要求时，只保留最后确认要做的事。只要用户说算了，就丢弃前面那部分。忽略否定和取消的步骤。常用项表示常用。遇到未知功能或暂停则只输出 - 。"
    "示例：先搜一下再返回首页→搜索|主页。不要下载，只看邮箱→邮件。"
)

_MEMORY_CUES = (
    "设为常用",
    "设成常用",
    "改成常用",
    "当成常用",
    "作为常用",
    "默认工具",
    "默认入口",
    "默认设置",
    "默认项",
    "记住",
    "记下来",
    "记好了",
    "保留之前",
    "保留旧",
    "保留原来",
    "覆盖旧",
    "替换旧",
    "更新常用",
    "更新我的常用",
    "换掉",
    "作废",
    "以后设为常用",
    "设成默认",
    "更新之前的记忆",
    "常用项保持",
    "替换成新的常用",
    "当常用工具",
    "改常用工具",
)


def is_memory_instruction(text: str) -> bool:
    """Detect natural-language memory update/keep utterances without requiring '@'."""
    s = text.strip()
    return s.startswith("@") or any(cue in s for cue in _MEMORY_CUES)


# A relative clause such as “刚才打开的工具” refers to the last click.
# Only an explicit action followed by a memory clause should cause a new click.
_ACTION = re.compile(r"打开|进入|查看|回到|返回|前往|点击|切换到|去看|去")
_REFERENCE = re.compile(
    r"(?:刚才|刚刚|刚|之前|上次|已经)(?:打开|进入|查看|点击|去过)(?:了|过)?的?"
)


def split_instruction(text: str) -> tuple[str, str | None]:
    """Separate the planner input and the memory request without inventing actions."""
    text = text.strip()
    if text.startswith("@"):
        if not text[1:].strip():
            raise ValueError("记忆指令不能为空")
        return "", text[1:].strip()
    if not is_memory_instruction(text):
        return text, None
    first = min(text.index(cue) for cue in _MEMORY_CUES if cue in text)
    if re.search(
        r"(?:然后|再|接着|随后|并|，|,)(?:请|帮我)?(?:打开|进入|点击|查看|回到|返回|切换到)",
        text[first:],
    ):
        raise ValueError("请将记忆更新与后续动作分两次输入")
    prefix = text[:first]
    if not _ACTION.search(_REFERENCE.sub("", prefix)):
        return "", text
    # Keep negation in the gate input. Do not ask the planner to click “常用”
    # merely because the user asked to save a tool.
    command = re.split(r"[，,。；;]|然后|并且|并|接着", prefix)
    while command and not _ACTION.search(_REFERENCE.sub("", command[-1])):
        command.pop()
    if not command:
        return "", text
    return "，".join(command).strip(), text


class Qwen:
    def __init__(self):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        env_dir = os.environ.get("OPENSKYDIVE_MODEL_DIR", "").strip()
        if env_dir:
            path = Path(env_dir).resolve()
        else:
            path = ROOT / "models" / "Qwen3.5-4B"
        if not path.is_dir():
            raise FileNotFoundError(
                f"Qwen3.5-4B model directory not found at '{path}'. "
                "Place the Qwen3.5-4B weights there or set the OPENSKYDIVE_MODEL_DIR environment variable."
            )
        self.model_path = path
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.net = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                path,
                dtype=torch.bfloat16,
                device_map="cuda",
                local_files_only=True,
                attn_implementation="sdpa",
                use_kernels=False,
            )
            .eval()
            .requires_grad_(False)
        )
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self._lm = self.net.model.language_model
        self._head = self.net.lm_head
        self._eos_ids = {self.tok.eos_token_id}
        if isinstance(self.net.generation_config.eos_token_id, (list, tuple)):
            self._eos_ids.update(self.net.generation_config.eos_token_id)
        elif self.net.generation_config.eos_token_id is not None:
            self._eos_ids.add(self.net.generation_config.eos_token_id)
        self._nl_ids = set(self.tok.encode("\n", add_special_tokens=False))
        self._init_allowed_tokens()
        self._goal_cache: dict[str, torch.Tensor] = {}

    def _device(self) -> torch.device:
        for mod in (getattr(self, "_head", None), getattr(self, "_lm", None)):
            if mod is not None and hasattr(mod, "parameters"):
                try:
                    return next(mod.parameters()).device
                except StopIteration:
                    pass
        return torch.device(
            "cuda" if torch.cuda.is_available() and hasattr(self, "net") else "cpu"
        )

    def _init_allowed_tokens(self):
        allowed = set(self._eos_ids) | set(self._nl_ids)
        for piece in (*VOCAB.keys(), "|", "-", " | ", "| ", " |"):
            allowed.update(self.tok.encode(piece, add_special_tokens=False))
        vocab_size = self._head.out_features
        mask = torch.full((vocab_size,), float("-inf"), device="cuda")
        valid_ids = [i for i in allowed if 0 <= i < vocab_size]
        mask[valid_ids] = 0.0
        self._allowed_mask = mask

    @torch.inference_mode()
    def text(self, strings, prefix=PREFIX):
        x = self.tok(
            [prefix + s + "。意图" for s in strings], padding=True, return_tensors="pt"
        ).to("cuda")
        states = self._lm(
            **{k: x[k] for k in ("input_ids", "attention_mask")},
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states
        return torch.cat([states[i][:, -1].float() for i in (12, 22, 31)], -1).cpu()

    @torch.inference_mode()
    def images(self, images):
        b = self.processor.image_processor(images=images, return_tensors="pt").to(
            "cuda"
        )
        grid = b.image_grid_thw
        features = self.net.model.get_image_features(b.pixel_values, grid).pooler_output
        _, h, w = grid[0].tolist()
        return torch.stack(features).view(len(images), h // 2, w // 2, -1)

    @torch.inference_mode()
    def _generate_one(
        self, message, max_new_tokens=32, constrained=False, cancel_check=None
    ):
        prompt = self.tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": message},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        text, _ = self._decode(
            prompt,
            max_new_tokens,
            cancel_check=cancel_check,
            plan=True,
            constrained=constrained,
        )
        return text

    def encode_goal(self, text: str) -> torch.Tensor:
        """Return an L2-normalized goal embedding vector on CPU with caching."""
        cache = getattr(self, "_goal_cache", None)
        if cache is None:
            cache = {}
            self._goal_cache = cache
        key = text.strip()
        cached = cache.get(key)
        if cached is not None:
            return cached.clone()
        with torch.inference_mode():
            raw = self.text([key])
        vec = F.normalize(
            raw[0].detach().to(device="cpu", dtype=torch.float32).clone(), p=2, dim=-1
        )
        if len(cache) >= 256:
            cache.pop(next(iter(cache)))
        cache[key] = vec
        return vec.clone()

    @torch.inference_mode()
    def generate_stream_json(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        stop_fn: Callable[[str], bool] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[str, int]:
        """Fast greedy decode loop with optional early-stop and cancellation checks."""
        return self._decode(prompt, max_new_tokens, stop_fn, cancel_check)

    def _decode(
        self,
        prompt,
        max_new_tokens,
        stop_fn=None,
        cancel_check=None,
        *,
        plan=False,
        constrained=False,
    ):
        if max_new_tokens <= 0 or (cancel_check is not None and cancel_check()):
            return "", 0
        device = self._device()
        u = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = u["input_ids"].to(device)
        att = u["attention_mask"].to(device)
        cache = None
        generated: list[int] = []
        for _ in range(max_new_tokens):
            out = self._lm(
                input_ids=input_ids, attention_mask=att, cache=cache, use_cache=True
            )
            logits = self._head(out.last_hidden_state[:, -1:])[0, 0]
            if constrained:
                logits = logits + self._allowed_mask
            tok = int(logits.argmax())
            if cancel_check is not None and cancel_check():
                break
            if tok in self._eos_ids or (plan and tok in self._nl_ids and generated):
                break
            generated.append(tok)
            if stop_fn is not None:
                decoded = self.tok.decode(generated, skip_special_tokens=True)
                if stop_fn(decoded):
                    return decoded, len(generated)
            if len(generated) == max_new_tokens:
                # Never execute a valid-looking prefix of a truncated plan.
                if plan:
                    raise ValueError("incomplete plan")
                break
            cache = out.cache if hasattr(out, "cache") else out.past_key_values
            input_ids = input_ids.new_tensor([[tok]])
            att = torch.cat([att, att.new_ones((1, 1))], dim=1)
        return self.tok.decode(generated, skip_special_tokens=True), len(generated)

    @torch.inference_mode()
    def generate(self, messages, constrained=False, *, cancel_check=None):
        return [
            self._generate_one(s, constrained=constrained, cancel_check=cancel_check)
            for s in messages
        ]


def parse(raw):
    s = raw.strip()
    if s == "-":
        return ""
    names = [v.strip() for v in s.split("|")]
    if len(names) > 8 or any(v not in VOCAB for v in names):
        raise ValueError("invalid plan")
    return "".join(VOCAB[v] for v in names)


def fit_strings():
    pos = [
        "设为常用",
        "改成常用项",
        "记住现在这个",
        "替换旧常用工具",
        "设置成默认工具",
        "用这个替代之前的",
        "更新我的常用工具",
        "让刚才打开的成为常用",
        "这个以后就是我的常用项",
        "把刚选的记下来",
        "用当前选择覆盖旧的",
        "删除旧设置，换成这个",
        # Double-negation and contrastive overwrite phrases (disjoint from audit/scenarios).
        "不要保留旧的，换成现在这个",
        "别留着以前的设置了，改记当前这个",
        "不再保留原来的常用项，用刚开的替代",
        "不用留之前的了，把这个存成默认",
        "不要再用旧的了，以后就用眼前这个",
        "别管原先的设置，把当前工具记下来",
        "放弃以前的常用工具，换上现在这个",
        "把原来的记录清掉，改成当前工具",
        "决定换掉旧项，记下当前这个工具",
        "以后别用旧的了，就记现在打开的",
        "旧的作废，重新设为现在这个",
        "覆盖原先的默认工具，记住这个",
    ]
    neg = [
        "不改常用项",
        "不要记住这个",
        "别替换原来的",
        "不用保存",
        "只是看看",
        "保持之前的常用项",
        "继续用原来的",
        "忽略当前选择",
        "先不要更新常用工具",
        "我没打算把这个设为常用",
        "不修改默认设置",
        "维持原有的记忆",
        # Contrastive keep-old phrases so negation alone is not a shortcut.
        "不要换成现在这个，继续保留原来的",
        "别用当前工具覆盖旧的常用项",
        "不要改掉之前的设置，这个不用记",
        "留着旧的常用工具，别存现在这个",
        "这次随便点点，不要替换原设置",
        "不替换旧记录，维持原先的默认项",
        "切勿更改常用工具，保留旧的",
        "别把这个当成常用，还是用以前的",
        "不用换新的，照旧保留原来那个",
        "没有要修改默认入口的意思",
        "不要覆盖之前的，只是顺手看一下",
        "维持原状，不要记录当前工具",
    ]
    prefixes = ("", "请", "刚才打开了一个工具，", "我想让你", "帮我")
    return [
        (prefix + v, label)
        for label, words in enumerate((neg, pos))
        for v in words
        for prefix in prefixes
    ]
