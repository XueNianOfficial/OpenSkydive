"""Paired browser ablations. The scorer alone may inspect the simulator's event log."""

import argparse
import asyncio
import copy
import json
import random
from dataclasses import dataclass

import numpy as np
import torch

from ..atlas.semantic import Qwen
from . import APPS, OUT, ROOT
from .environment import desktop, feed
from .model import Vision
from .runtime import MODES, Pipeline, ms
from .streams import Eyes


@dataclass(frozen=True)
class Case:
    prompt: str
    visits: str
    note: str = ""
    fault: tuple = ()
    revision: str = ""
    early: bool = False


CASES = [
    Case("先打开相机，然后去日历，再回主页", "FEB"),
    Case("请打开邮件，再看一下收藏，记录「五月清单」", "DC", "五月清单"),
    Case("先搜索，再进入云盘，最后回到搜索", "AIA"),
    Case("先打开下载，再打开邮件，记录「测试 A17」", "HD", "测试 A17"),
    Case("打开收藏，再去相机，记录「素材 09」", "CF", "素材 09", (("open", "refuse"),)),
    Case("先看日历，然后打开云盘", "EI", "", (("open", "wrong"),)),
    Case(
        "进入邮件，再打开日历，记录「周会 14:30」",
        "DE",
        "周会 14:30",
        (("open", "delay"),),
    ),
    Case(
        "先进入主页，再打开相机，记录「样片存档」",
        "BF",
        "样片存档",
        (("save", "refuse"),),
    ),
    Case(
        "打开搜索，然后进入邮件，记录「发送草稿」",
        "AD",
        "发送草稿",
        (("open", "wrong"), ("save", "refuse")),
    ),
    Case(
        "打开云盘，再去下载，记录「构建 108」", "IH", "构建 108", (("save", "delay"),)
    ),
    Case("先去喜欢，再打开收藏，最后进入日历", "KCE", "", (("open", "delay"),)),
    Case(
        "先打开播放，再去搜索，记录「配图素材」",
        "GA",
        "配图素材",
        (("open", "refuse"), ("save", "refuse")),
    ),
    Case(
        "先打开相机，再打开日历，最后回主页",
        "FD",
        "改期",
        revision="改为打开邮件，记录「改期」",
    ),
    Case("先去搜索，然后打开相机，最后进入云盘", "AB", revision="不要继续了，只回主页"),
    Case(
        "先打开日历，再去下载，记录「旧计划」",
        "EIC",
        "新版本",
        revision="改成先去云盘再看收藏，记录「新版本」",
    ),
    Case("先打开邮件，再打开主页，最后打开下载", "DF", revision="算了，改为打开相机"),
    Case(
        "请先去收藏，再打开日历，最后去邮件",
        "CA",
        "查资料",
        revision="改为打开搜索，记录「查资料」",
    ),
    Case("先去云盘，随后打开相机，再去日历", "IH", revision="不去日历了，直接进入下载"),
    Case("先打开相机，再打开播放，记录「不应保存」", "F", revision="停"),
    Case("先打开主页，再去云盘，最后看邮件", "B", revision="取消"),
    Case("先去云盘，再打开邮件", "ID", "", (("open", "silent"),)),
    Case("请进入日历，记录「会议纪要」", "E", "会议纪要", (("save", "silent"),)),
    Case("打开邮件，记录「版本 29」", "D", "版本 29", (("save", "corrupt"),)),
    Case(
        "先去主页，再打开相机，记录「复核原片」",
        "BF",
        "复核原片",
        (("save", "corrupt"),),
    ),
    Case(
        "打开下载，再进入云盘，记录「资料整理 7」",
        "HI",
        "资料整理 7",
        (("open", "delay"), ("save", "corrupt")),
    ),
    Case(
        "先去邮件，然后去收藏，最后打开搜索", "F", revision="改为只打开相机", early=True
    ),
    Case(
        "请打开回收站，再打开云盘，记录「旧资料」",
        "ED",
        "新资料",
        revision="先打开日历，再去邮件，记录「新资料」",
        early=True,
    ),
    Case(
        "打开云盘，再去相机，记录「照片归档」",
        "IF",
        "照片归档",
        ((">", "refuse"), ("save", "delay")),
    ),
]


def percentiles(values):
    return (
        [round(float(x), 3) for x in np.percentile(values, [50, 95])] if values else []
    )


def summarize(rows):
    revised = [r for r in rows if r["revision"]]
    successful = [r for r in rows if r["success"]]
    return {
        "trials": len(rows),
        "passed": len(successful),
        "strict_passed": sum(r["strict"] for r in rows),
        "fault_passed": sum(r["success"] for r in rows if r["faults"]),
        "fault_trials": sum(bool(r["faults"]) for r in rows),
        "revision_passed": sum(r["success"] for r in revised),
        "revision_trials": len(revised),
        "obsolete_inputs": sum(r["obsolete_inputs"] for r in rows),
        "overlap_trials": sum(r["overlap_ms"] > 0 for r in rows),
        "retries": sum(
            c["verdict"] == "retry"
            for r in rows
            for a in r["actions"]
            for c in a["checks"]
        ),
        "first_action_ms": percentiles(
            [r["first_action_ms"] for r in rows if r["first_action_ms"] is not None]
        ),
        "successful_e2e_ms": percentiles([r["e2e_ms"] for r in successful]),
        "all_wall_ms": percentiles([r["e2e_ms"] for r in rows]),
        "revision_to_new_action_ms": percentiles(
            [
                r["revision_to_new_action_ms"]
                for r in revised
                if r["success"] and r["revision_to_new_action_ms"] is not None
            ]
        ),
        "revision_to_end_ms": percentiles(
            [r["revision_to_end_ms"] for r in revised if r["success"]]
        ),
        "invalidation_ms": percentiles(
            [r["invalidation_ms"] for r in revised if r["invalidation_ms"] is not None]
        ),
    }


def score(desk, case, obsolete, finished, revision_sent):
    # A misrouted foreground is recoverable. Require a correct re-open; reject
    # any extra notes, stale inputs, wrong sequence, missing step or premature completion.
    effective = "".join(
        e["event"]
        for e in desk.log
        if e["event"] in APPS and e["outcome"] == "applied" and "redirected" not in e
    )
    expected = [(case.visits[-1], case.note)] if case.note else []
    clean_saves = [
        (e["window"], e["event"])
        for e in desk.log
        if e["event"] == "save" and e["outcome"] == "applied" and not e.get("truncated")
    ]
    success = (
        finished
        and not obsolete
        and (not case.revision or revision_sent)
        and not any(e["event"] == "miss" for e in desk.log)
        and effective == case.visits
        and desk.notes == dict(expected)
        and len(clean_saves) == len(expected)
        and desk.scene.window == case.visits[-1]
    )
    return success, success and "".join(
        desk.opens
    ) == case.visits and desk.saves == expected


def timeline(pipe):
    first = pipe.requests[0]
    last = pipe.requests[-1]
    actions = copy.deepcopy(pipe.actions)
    lang = [q.language for q in pipe.requests if q.language]
    overlap = 0
    for a in actions:
        for left, right in lang:
            for v, w in pipe.eyes.spans:
                overlap += max(0, min(right, a["sent"], w) - max(left, a["issue"], v))
    revised = last is not first
    stale = sum(
        a["version"] < last.version and a["issue"] >= last.start for a in actions
    )
    first_new = next(
        (a["issue"] for a in actions if a["version"] == last.version), None
    )

    def stamp(t):
        return ms(t - first.start)

    requests = [
        {
            "text": r.text,
            "raw": r.raw,
            "tokens": r.tokens,
            "status": r.status,
            "error": r.error,
            "start": stamp(r.start),
            "end": stamp(r.end),
            "language": [stamp(t) for t in r.language],
            "first_prefix": stamp(r.first_prefix) if r.first_prefix else None,
        }
        for r in pipe.requests
    ]
    for act in actions:
        for k in ("issue", "sent", "draft_at"):
            if k in act:
                act[k] = stamp(act[k])
        for check in act["checks"]:
            check["at"] = stamp(check["at"])
    return {
        "requests": requests,
        "actions": actions,
        "vision_frames": len(pipe.eyes.spans),
        "vision_spans": [[stamp(a), stamp(b)] for a, b in pipe.eyes.spans],
        "overlap_ms": ms(overlap),
        "obsolete_inputs": stale,
        "e2e_ms": stamp(last.end),
        "first_action_ms": actions[0]["issue"] if actions else None,
        "revision_to_new_action_ms": ms(first_new - last.start)
        if revised and first_new
        else None,
        "revision_to_end_ms": ms(last.end - last.start) if revised else None,
        "invalidation_ms": ms(first.invalidated - last.start)
        if first.invalidated
        else None,
    }


async def trial(desk, cdp, q, vision, index, mode_name, save):
    case = CASES[index]
    seed = 43170 + index * 47
    mode = MODES[mode_name]
    await desk.reset(seed, bool(index % 2), case.fault)
    async with (
        feed(cdp, mode.continuous) as source,
        Eyes(source, vision, mode.continuous) as eyes,
    ):
        pipe = Pipeline(q, eyes, desk.dispatch, mode, save)
        original = pipe.submit(case.prompt)
        if case.early:
            await asyncio.sleep(0.03)
            pipe.submit(case.revision)
        elif case.revision:
            waits = [
                asyncio.create_task(e.wait())
                for e in (original.first_open, original.done)
            ]
            _, pending = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
            if original.first_open.is_set():
                pipe.submit(case.revision)
        await pipe.finish()
        settled = desk.timer is None or desk.timer.done()
        stats = timeline(pipe)
        finished = settled and pipe.requests[-1].status in ("complete", "stopped")
    await desk.settle()
    success, strict = score(
        desk, case, stats["obsolete_inputs"], finished, len(pipe.requests) == 2
    )
    row = {
        "case": index,
        "mode": mode_name,
        "seed": seed,
        "faults": case.fault,
        "revision": case.revision,
        "expected": case.visits,
        "expected_note": case.note,
        "opened": "".join(desk.opens),
        "saved": desk.saves,
        "received": desk.log,
        "success": success,
        "strict": strict,
        "settled_at_end": settled,
        **stats,
    }
    if save and pipe.images:
        from .replay import store_trial

        await asyncio.to_thread(store_trial, row, pipe.images)
    return row


async def main(options):
    torch.set_num_threads(1)
    vision = Vision()
    q = Qwen()
    q.generate(["先打开相机再去主页"])
    rows = []
    rng = random.Random(941)
    indices = list(range(len(CASES))) if not options.cases else options.cases
    async with desktop(options.show) as (desk, cdp):
        for i in indices:
            names = list(options.modes)
            rng.shuffle(names)
            for mode in names:
                if mode == "queued" and not CASES[i].revision:
                    continue
                row = await trial(
                    desk,
                    cdp,
                    q,
                    vision,
                    i,
                    mode,
                    mode == "parallel" and not options.no_replay,
                )
                print(
                    i,
                    mode,
                    row["success"],
                    row["opened"],
                    row["e2e_ms"],
                    row["overlap_ms"],
                    row["requests"][-1]["error"],
                    flush=True,
                )
                rows.append(row)
    summary = {
        name: summarize([r for r in rows if r["mode"] == name])
        for name in options.modes
    }
    complete = not options.cases and set(options.modes) == set(MODES)
    folder = ROOT / "research" if complete else OUT
    report = {"order_seed": 941, "summary": summary, "trials": rows}
    (folder / "relay_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(summary)
    if not options.no_replay and "parallel" in options.modes:
        from .replay import export

        export(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--cases", nargs="+", type=int, choices=range(len(CASES)))
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--show", action="store_true")
    asyncio.run(main(p.parse_args()))
