"""Train three L3 CPU direction heads from generated phrases only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .language_fast import (
    LABELS, SEEDS, TRAINED, VERSION, DirectionNet, canonical, grams,
)

# Synthetic literals are authored here. No L1 or L3 evaluation bundle is read.
ACTION_TRAIN = (
    ("第一次闪的", "第一张发亮的卡", "头一次亮起来那张", "先发光的那块", "最先变亮那一个",
     "头回亮的卡片", "前一次闪的", "最早出现亮光的", "先闪的卡", "首闪的", "第1回亮那张",
     "先亮起来的那一张", "第一个高亮项", "首个发亮的", "第一回", "先亮过的"),
    ("第二次闪的", "第二张发亮的卡", "第二次亮起来那张", "后来发光那块", "最后变亮的那一个",
     "第二回亮的卡片", "后一次闪的", "后出现亮光的", "后闪的卡", "次闪的", "第2回亮那张",
     "后亮起来的那一张", "第二个高亮项", "后边发亮的", "第二回", "后亮过的"),
)
OTHERS_TRAIN = (
    ("停在当前位置先不要放手", "等等", "先暂停拖拽", "保持按着", "按住不动", "等一下别松开", "悬着等我",
     "暂时停住", "手压着先别动", "不要松手", "先别继续", "等我说完", "保持现在的状态别抬起", "先放缓在那等",
     "先不放下留在原地", "先别落下", "压着按键稍等", "就这么按着", "摁住别抬", "停一停先别放开"),
    ("不要这个副本了", "撤销本次拖动", "放弃复制", "算了不用了", "中断这次拷贝并恢复", "作废全部拖动",
     "收回去", "结束本次操作不要留下副本", "取消刚才这步", "还原到一开始", "终止操作并撤回", "取消拷贝",
     "不要了撤回", "撤消复制", "这次就作罢", "放弃拖拽", "退回原状", "取消这一趟", "别复制了",
     "直接撤掉这份拷贝"),
    ("按原先的目标继续", "保持原计划", "照旧做", "指令不变", "刚才怎么说就怎么做", "继续照办",
     "之前的安排仍然有效", "按原要求执行", "计划没有变", "照原先来", "目标别改", "按之前的继续拖",
     "和刚才一样", "按原话办", "还是照旧", "原来那条照办", "继续原来那一套", "继续执行", "不改了照常",
     "照最初说的做"),
    ("我不知道要放到哪里", "还没选好", "选那个吧", "挑哪个", "我要再想想", "那边那一张",
     "之前那个还是另一个", "随便挑", "卡片好像不一样", "哪一个更合适", "现在该怎么办", "它怎么样",
     "是否要停下", "右边还是左边", "是撤掉还是继续", "两个都要又只能选一个", "数字很奇怪",
     "这两张你看呢", "没想好要不要继续", "就那片"),
)
PREFIX = ("", "", "嗯，", "注意，", "我想", "现在", "麻烦", "请你", "接下来请", "听好，", "先听我说，")
SUFFIX = ("", "。", "！", "吧", "，谢谢", "就好", "就行了", "，按这次说的", "，现在执行", "，这句为准")


def clause(rng, index):
    if index < 2:
        return rng.choice(("要", "拖去", "放到", "选", "改成", "对准", "拖到", "送到", "把拷贝放到",
                           "请用", "换到", "最终选", "就选", "")) + rng.choice(ACTION_TRAIN[index])
    return rng.choice(OTHERS_TRAIN[index-2])


def generated():
    rng = random.Random(731304)
    groups = []
    seen = set()
    for index, label in enumerate(LABELS):
        for _ in range(2400):
            for _attempt in range(200):
                key = rng.randrange(10)
                right = clause(rng, index)
                wrong = clause(rng, rng.choice([j for j in range(5) if j != index]))
                if index == 5 and key < 5:
                    a,b = rng.sample(range(5), 2)
                    phrase = rng.choice(("{}还是{}？", "如果{}，那{}呢", "{}或者{}，我也不确定",
                                         "要么{}，要么{}", "可能{}，也可能{}")).format(clause(rng,a),clause(rng,b))
                elif key < 2:
                    phrase = rng.choice(("不是{}，而是{}", "不要{}，实际要{}", "并非{}，请{}")).format(wrong,right)
                elif key < 4:
                    phrase = rng.choice(("{}，说错了，{}", "刚才提到{}。更正：{}", "别人说“{}”，我要求{}",
                                         "虽然刚才说{}，以这句为准：{}")).format(wrong,right)
                else:
                    phrase = right
                phrase = rng.choice(PREFIX) + phrase + rng.choice(SUFFIX)
                if canonical(phrase) not in seen:
                    seen.add(canonical(phrase))
                    groups.append((phrase, index))
                    break
            else:
                raise RuntimeError("Generator duplicate budget exhausted")
    return groups


DEV = (
    ("落到头一回发亮的选项上", "把目标定为最先闪过的块", "锁定前面亮的卡片", "第一波的那张才对"),
    ("落到后一次发亮的选项上", "把目标定为最后闪过的块", "锁定后面亮的卡片", "第二波的那张才对"),
    ("拖动先缓一缓，保持键按下", "等等我核对，鼠标键压住", "停一会儿不要释放", "不许松开先等通知"),
    ("这次复制不做了，把副本撤掉", "本次拖拽完全取消", "中止复制恢复原样", "把这一趟的拷贝作废"),
    ("照刚才定的执行下去", "原来那条命令继续有效", "不用换方向，照旧", "按照先前安排继续"),
    ("该选先出现的还是后来那张", "刚才那个东西", "考虑一下要取消还是暂停", "第二张似乎更亮？"),
)


def development():
    data = []
    for j, group in enumerate(DEV):
        for k, right in enumerate(group):
            distractor = DEV[(j+1+k)%5][k]
            for p in (right, f"先前提过{distractor}。现在请{right}", f"{distractor}，并非我的意思。更正：{right}"):
                data.append((p, LABELS[j]))
    assert len({canonical(s) for s,_ in data}) == len(data) == 72
    return data


def fit(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = generated()
    assert set(canonical(s) for s,_ in rows).isdisjoint(canonical(s) for s,_ in development())
    frequency = Counter(g for text,_ in rows for g in grams(text))
    vocab = {g:i for i,g in enumerate(sorted(g for g,n in frequency.items() if n>=8), 1)}
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([vocab.get(g,0) for g in grams(text)]) for text,_ in rows], batch_first=True)
    y = torch.tensor([label for _,label in rows])
    summary = {"samples":len(rows), "vocab":len(vocab), "training_digest":hashlib.sha256(
        json.dumps(rows,ensure_ascii=False).encode()).hexdigest(), "models":{}}
    out.mkdir(exist_ok=False, parents=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = DirectionNet(len(vocab))
        opt = torch.optim.AdamW(model.parameters(), lr=.009)
        for step in range(720):
            idx = torch.randint(len(rows), (96,))
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        filename = out/f"{seed}.pt"
        torch.save(dict(seed=seed,version=VERSION,vocab=vocab,labels=LABELS,state_dict=model.state_dict()),filename)
        summary["models"][seed] = dict(batch_loss=loss.item(),params=sum(p.numel() for p in model.parameters()),
                                       sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    (out/"train.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=TRAINED)
    fit(parser.parse_args().out)


if __name__ == "__main__":
    main()
