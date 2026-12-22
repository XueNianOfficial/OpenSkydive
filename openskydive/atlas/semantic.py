"""Local frozen Qwen 3.5 text/vision tower and constrained plan interface."""

import os

import torch

from . import CODES, NAMES, ROOT

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
PREFIX = "理解这条中文指令，区分记住当前工具和保留原来的设置。用户的话是："
VISUAL_PREFIX = "在无文字的桌面中定位此功能的图标。功能："
VOCAB = dict(zip(NAMES + ("常用",), CODES + "X"))
SYSTEM = (
    "按照最终意图列出点击目标，保持顺序。只输出名称，以竖线分隔。"
    "同一个操作需要重复几次，就要在序列中写出几次，禁止合并。名称严格从以下列表选择："
    + "、".join(VOCAB)
    + "。"
    "用户中途改口、反悔、撤销先前要求时，只保留最后确认要做的事。只要用户说算了，就丢弃前面那部分。忽略否定和取消的步骤。常用项表示常用。遇到未知功能或暂停则只输出 - 。"
    "示例：先搜一下再返回首页→搜索|主页。不要下载，只看邮箱→邮件。"
)


class Qwen:
    def __init__(self):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        path = ROOT / "models" / "Qwen3.5-4B"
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

    @torch.inference_mode()
    def text(self, strings, prefix=PREFIX):
        x = self.tok(
            [prefix + s + "。意图" for s in strings], padding=True, return_tensors="pt"
        ).to("cuda")
        states = self.net.model.language_model(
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
    def generate(self, messages):
        prompts = [
            self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for s in messages
        ]
        x = self.tok(prompts, return_tensors="pt", padding=True).to("cuda")
        ids = self.net.generate(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            do_sample=False,
            max_new_tokens=32,
            use_cache=True,
            pad_token_id=self.tok.pad_token_id,
        )
        return self.tok.batch_decode(
            ids[:, x.input_ids.shape[1] :], skip_special_tokens=True
        )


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
    ]
    return [
        (prefix + v, label)
        for label, words in enumerate((neg, pos))
        for v in words
        for prefix in ("", "请", "刚才打开了一个工具，", "我想让你")
    ]
