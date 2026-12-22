"""New wordings kept outside fitting and the initial plan examples."""

import json
import time

import torch

from . import OUT, ROOT
from .semantic import Qwen, parse

HELDOUT = [
    ("打开日程表，然后带我回首页。", "EB"),
    ("不要进回收站，请先查邮件，再打开相机拍照。", "DF"),
    ("我想听歌，先打开播放，接着点一下喜欢。", "GK"),
    ("去收藏夹看一眼，随后打开搜索。", "CA"),
    ("先锁定，算了，还是只回到主页。", "B"),
    ("我需要按顺序使用相机、云盘和下载。", "FIH"),
    ("别打开相机，我只要看看日历。", "E"),
    ("从首页开始，依次去邮件、喜欢和回收站。", "BDKL"),
    ("先启动常用工具，然后打开云盘。", "XI"),
    ("我本来想搜索。现在请改成进入收藏夹和相机。", "CF"),
    ("先点一下喜欢，再去日历，接着回到首页。", "KEB"),
    ("把常用项打开，再去搜索，然后再打开常用项。", "XAX"),
    ("先选回收站，随后锁定。", "LJ"),
    ("我想翻译一个英文文档。", "-"),
    ("到此为止，什么都不用点。", "-"),
    ("请打开邮件、回到主页，再打开邮件。", "DBD"),
    ("只进云盘，不要下载。", "I"),
    ("从相机切换到播放，最后再点喜欢。", "FGK"),
    ("原本要听歌，不过现在直接锁定就好。", "J"),
    ("先去日历，接着使用常用工具。", "EX"),
]
NEW = [
    ("打开喜欢列表，再点击搜索，然后回主页。", "KAB"),
    ("先打开云盘，算了，不要动云盘，只进收件箱。", "D"),
    ("我想点收藏，不过改主意了，直接看日历吧。", "E"),
    ("我不需要锁定。帮我先打开相机再下载。", "FH"),
    ("播放、收藏、主页，这三个按顺序点。", "GCB"),
    ("暂时别动，等我下一条消息。", "-"),
    ("先用常用工具，然后去回收站。", "XL"),
    ("我需要你先搜索，接下来去日历，最后锁定。", "AEJ"),
    ("进入相机和邮箱，前一句当我没说，只看收藏。", "C"),
    ("先点邮件，每次都要点两遍邮件。", "DD"),
]


def main():
    torch.set_num_threads(2)
    q = Qwen()
    q.generate(["先打开主页"])
    results = []
    for s, target in HELDOUT + NEW:
        start = time.perf_counter()
        raw = q.generate([s])[0]
        try:
            plan = parse(raw) or "-"
        except ValueError:
            plan = None
        ms = 1000 * (time.perf_counter() - start)
        results.append(
            {
                "instruction": s,
                "expected": target,
                "code": plan,
                "raw": raw,
                "exact": plan == target,
                "ms": ms,
            }
        )
        print(target, plan, round(ms))
    (ROOT / "research" / "atlas_holdout.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    (OUT / "holdout.json").write_text(
        json.dumps({r["instruction"]: r["raw"] for r in results}, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
