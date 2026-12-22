"""Independent full-screen localization, conditional attention and overwrite controls."""

import json
import random

import torch

from . import CODES, ROOT
from .agent import OFFSETS, Eye
from .model import Archive, Update
from .screens import render
from .semantic import Qwen
from .train import NULL

NOTES = [
    ("请把这个记录为默认入口。", 1),
    ("我决定换成当前工具，记好了。", 1),
    ("把之前的收藏设置换掉，就存现在打开的。", 1),
    ("取消原来的选择，今后常用的就是眼前这个。", 1),
    ("不要保留之前的了，换成刚点开的。", 1),
    ("刚才只是想看看这个功能，不必记下来。", 0),
    ("保留旧记录，切勿覆盖。", 0),
    ("别把这次点开的工具当作我的默认项。", 0),
    ("我没想更新常用设置。", 0),
    ("对以前的选择不要做任何改动。", 0),
]


def count(keys, queries, points, offsets, null_score=NULL):
    maps = 28 * (keys @ queries.T).transpose(1, 2)
    hi, idx = maps.max(-1)
    peak = hi.mean(0)
    v = hi.argmax(0)
    pos = idx[v, torch.arange(len(queries))]
    rivals = maps[v, :, pos].amax(1)
    valid = (peak >= null_score) & (rivals <= hi.amax(0) + 0.1)
    xy = torch.stack([pos % 20, pos // 20], 1) * 32 + 16 - torch.tensor(offsets)[v]
    loc = torch.where(valid[:-1, None], xy[:-1], xy[-1])
    target = torch.tensor([points.get(k, points[">"]) for k in CODES])
    return int(
        (((loc - target) ** 2).sum(1) <= 900).logical_and(valid[:-1] | valid[-1]).sum()
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    q = Qwen()
    gate = Update.load()
    probs = gate(q.text([n for n, _ in NOTES])).sigmoid().tolist()
    print("gates", probs)
    eye = Eye()
    ground = {}
    vectors = []
    for j, style in enumerate(("rail", "bar", "orbit")):
        result = {
            "teacher": 0,
            "student_one": 0,
            "student_four": 0,
            "wrong_language": 0,
            "total": 0,
        }
        for i in range(0, 48, 8):
            frames = []
            labels = []
            for a in range(8):
                seed = 372000 + 1000 * j + i + a
                rgb, points = render(
                    seed, random.Random(seed).sample(CODES, 6), style, a % 2
                )
                frames.append(rgb.copy())
                labels.append(points)
            frozen = eye.model.frozen_tokens(q.images(frames)).cpu()
            for frame, teacher, points in zip(frames, frozen, labels):
                keys = eye.see(frame)
                result["teacher"] += count(
                    teacher[None], eye.queries, points, OFFSETS[:1], eye.null_score
                )
                result["student_one"] += count(
                    keys[:1], eye.queries, points, OFFSETS[:1], eye.null_score
                )
                result["student_four"] += count(
                    keys, eye.queries, points, OFFSETS, eye.null_score
                )
                result["wrong_language"] += count(
                    keys,
                    torch.cat([eye.queries[:-1].roll(1, 0), eye.queries[-1:]]),
                    points,
                    OFFSETS,
                    eye.null_score,
                )
                result["total"] += 12
                candidates = []
                for name in CODES:
                    if name in points:
                        key = eye.queries[CODES.index(name)]
                        flat = keys.flatten(0, 1)
                        candidates.append((name, flat[(flat @ key).argmax()]))
                vectors.append(candidates)
        ground[style] = result
        print(style, result)
    tests = []
    for i, ((note, y), g) in enumerate(zip(NOTES, probs)):
        scores = {"first": 0, "always": 0, "learned": 0}
        for items in vectors:
            left, right = items[i % 6], items[(i + 3) % 6]
            for mode in scores:
                bank = Archive(mode)
                bank.write("x", left[1], 1.0)
                bank.write("x", right[1], g)
                choice = CODES[int((eye.queries[:-1] @ bank.read("x")).argmax())]
                scores[mode] += int(choice == (right if y else left)[0])
        tests.append(
            {"text": note, "replace": y, "gate": g, "n": len(vectors), **scores}
        )
    summary = {k: sum(t[k] for t in tests) for k in scores}
    print(summary)
    (ROOT / "research" / "atlas_audit.json").write_text(
        json.dumps(
            {"visual": ground, "memory": tests, "scores": summary},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
