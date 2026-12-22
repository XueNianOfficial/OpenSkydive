"""Privileged data collection only. Never imported by the deployed policy."""

import json
import re

from ..desktop.env import TASKS, Desktop
from ..desktop.evaluate import Reference
from . import OUT

SEEDS = (4217, 4218, 32009, 60712)


def episode(env, task, seed, stride):
    env.reset(task, seed)
    ref = Reference(env)
    folder = OUT / "train" / f"{task}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    labels = []

    def mark(skill):
        (folder / f"{len(labels):02d}.png").write_bytes(env.png())
        labels.append(skill)

    def wait():
        while env.score()["pending"]:
            mark("poll")
            env.wait(stride)

    def confirm():
        mark("confirm")
        ref.button("confirm", "#veil")
        wait()

    order, sku, rev = ref.page.locator(".fact b").all_text_contents()
    recall = task == "recall"
    if not recall:
        left = int(re.search(r"(\d+) 件", ref.page.locator(".letter").inner_text())[1])
        mark("stock")
        ref.app("stock")
        ref.field("search", sku)
        while left:
            mark("reserve")
            lots = [
                r.locator("td").all_text_contents()
                for r in ref.page.locator("#lots tr").all()
            ]
            n, lot = max((int(row[3]), row[0]) for row in lots if row[-1] == "可用")
            n = min(n, left)
            ref.button("lot-" + lot)
            ref.field("quantity", n)
            env.key("Enter")
            wait()
            if ref.page.locator(".dialog").count():
                mark("retry")
                env.key("Escape")
                ref.button("reserve")
                wait()
            left -= n
    for attempt in range(3):
        mark("lookup")
        ref.app("files")
        ref.field("fileSearch", order + "-" + rev)
        mark("read")
        ref.button("read-" + order + "-" + rev)
        mark("attach")
        code = ref.page.locator("#veil .code").inner_text()
        text = ref.page.locator("#veil .doc").inner_text()
        site = next(
            i
            for i, name in enumerate(("北岸站", "东港站", "松林站", "南湾站"))
            if name in text
        )
        ref.button("open-desk" if recall else "attach", "#veil")
        mark("withdraw" if recall else "dispatch")
        if not recall:
            ref.button(f"site-{site}")
        ref.field("code", code)
        env.key("Enter")
        confirm()
        if not ref.page.locator(".dialog").count() or env.score()["success"]:
            break
        mark("amend")
        env.key("Escape")
        order, _, rev, _ = ref.brief()
    if recall:
        mark("release")
        ref.app("stock")
        ref.button("ask-release")
        confirm()
    if recall or task == "split":
        key = order + ("-" + rev if recall else "-ACK")
        mark("archive" if recall else "receipt")
        ref.app("files")
        ref.field("fileSearch", key)
        mark("move")
        ref.button("file-" + key)
        ref.button("ask-archive")
        mark("cancel_folder" if recall else "ack_folder")
        ref.click('[data-field="folder"]')
        for key in ["Home"] + ["ArrowDown"] * (1 if recall else 2) + ["Enter"]:
            env.key(key)
        ref.button("confirm", "#veil")
        wait()
    assert env.score()["success"], env.score()
    mark("done")
    (folder / "labels.json").write_text(json.dumps(labels))
    print(task, seed, len(labels), flush=True)


def main():
    with Desktop() as env:
        for i, seed in enumerate(SEEDS):
            for task in TASKS:
                episode(env, task, seed, (500, 900, 700, 1050)[i])


if __name__ == "__main__":
    main()
