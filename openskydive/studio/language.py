"""Small Chinese instruction encoder with joint intent and argument supervision."""

import random
import re

import torch
from torch import nn
from torch.nn import functional as F

from . import OUT

TRAIN = {
    "hover": ["移到@", "把鼠标移动到@上方", "指向@", "悬停在@", "移动光标到@"],
    "click": ["点一下@", "点击@", "选中@", "用鼠标单击@", "按一下@"],
    "shift": [
        "按住shift点击@再松开",
        "按住换挡键选择@",
        "shift加单击@",
        "按着shift点@",
        "组合选择@",
    ],
    "drag": [
        "从@拖到@",
        "按下鼠标将@拖至@再放开",
        "把@拖动到@",
        "拖拽@到@",
        "把@拖向@",
    ],
    "type": [
        "在@输入@并回车",
        "点击@后键入@",
        "选中@后填写@",
        "给@写入@",
        "把@改成@然后提交",
    ],
    "draw": [
        "画线连接@、@、@",
        "依次连起@和@和@",
        "从@经过@画到@",
        "画折线@到@再到@",
        "在画板上连接@、@、@",
    ],
    "store": [
        "记住@的颜色",
        "请记下@现在的颜色",
        "保存@的色彩",
        "把@的颜色记下来",
        "记忆@的颜色",
    ],
    "recall": [
        "点击与@原来同色的图形",
        "找出和@同色的对象并点击",
        "选中之前@对应的颜色",
        "按记忆点选@的同色图形",
        "选中和@颜色相同的对象",
    ],
}
TEST = {
    "hover": "把光标移到@上方",
    "click": "请用鼠标点击@",
    "shift": "按住shift单击@然后松开",
    "drag": "请将@拖动至@再松开",
    "type": "在@键入@后回车",
    "draw": "请在画板上画线连接@、@、@",
    "store": "现在记住@的颜色",
    "recall": "请点击和@原来同色的对象",
}
INTENTS = tuple(TRAIN)
WORD = re.compile("[A-Z0-9]+")
NEG = ("忽略@", "不要选@", "跳过@", "别点@")
PREFIX = ("", "请", "现在", "改为", "改成", "麻烦", "最后请", "这次")
CHARS = "".join(
    sorted(
        set(
            "，。！、"
            + "".join(s for v in TRAIN.values() for s in v)
            + "".join(NEG + PREFIX)
        )
    )
)


def ids(s):
    return [CHARS.find(c) + 2 for c in s]


def chunks(instruction):
    text = re.sub("shift", "shift", instruction, flags=re.IGNORECASE)
    return WORD.sub("@", text), WORD.findall(text)


def format_task(kind, args, ignore=None):
    s = TEST[kind]
    for arg in args:
        s = s.replace("@", arg, 1)
    return s if ignore is None else f"别点{ignore}，改为{s}"


class Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS) + 2, 40, padding_idx=0)
        self.enc = nn.GRU(40, 48, bidirectional=True, batch_first=True)
        self.intent = nn.Linear(96, len(INTENTS))
        self.keep = nn.Linear(96, 2)

    def forward(self, x):
        h, _ = self.enc(self.emb(x))
        mask = x.ne(0)[..., None]
        return self.intent((h * mask).sum(1) / mask.sum(1).clamp_min(1)), self.keep(h)

    @classmethod
    def load(cls):
        net = cls()
        net.load_state_dict(
            torch.load(OUT / "language.pt", map_location="cpu", weights_only=True)
        )
        return net.eval()

    @torch.inference_mode()
    def parse(self, s):
        text, words = chunks(s)
        if len(text) > 96 or not words:
            raise ValueError("Expected a short Chinese instruction with target labels")
        x = torch.tensor([ids(text)])
        logits, keep = self(x)
        tags = keep[0, x[0] == ids("@")[0]]
        selected = [w for w, k in zip(words, tags.argmax(-1).tolist()) if k]
        kind = INTENTS[int(logits.argmax())]
        return kind, selected, {"intent": logits[0].tolist(), "keep": tags.tolist()}


def main():
    torch.manual_seed(202)
    torch.set_num_threads(2)
    rng = random.Random(672)
    rows = []
    for i in range(3072):
        k = rng.choice(INTENTS)
        core = rng.choice(PREFIX) + rng.choice(TRAIN[k])
        s = rng.choice(NEG)
        prefix, suffix = rng.choice([("", ""), (s + "，", ""), ("", "，" + s)])
        text = prefix + core + suffix
        tags = [
            -100 if c != "@" else int(len(prefix) <= j < len(prefix + core))
            for j, c in enumerate(text)
        ]
        rows.append((torch.tensor(ids(text)), torch.tensor(tags), INTENTS.index(k)))
    xs, ys, actions = zip(*rows)
    x, y = [
        nn.utils.rnn.pad_sequence(v, batch_first=True, padding_value=pad).cuda()
        for v, pad in ((xs, 0), (ys, -100))
    ]
    z = torch.tensor(actions, device="cuda")
    net = Language().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, fused=True)
    for i in range(400):
        ix = torch.randint(len(x), (128,), device="cuda")
        intent, keep = net(x[ix])
        loss = F.cross_entropy(intent, z[ix]) + F.cross_entropy(
            keep.transpose(1, 2), y[ix]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net = net.cpu().eval()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.save(net.state_dict(), OUT / "language.pt")
    for k in INTENTS:
        args = ["B8", "K2", "LR"][: TEST[k].count("@")]
        print(k, net.parse(format_task(k, args, "Q9"))[:2])


if __name__ == "__main__":
    main()
