"""Extra wording holdout and adversarial stream edits. Run without desktop input."""

import json
from time import perf_counter

import torch

from ..pixels.panel import Panel
from ..recurrent.agent import Agent, load_models
from .controller import Controller
from .data import HOLD, OUT, STATIONS, samples
from .evaluate import dist
from .runtime import Engine, Session

NEW_MOVES = [
    "订单改成在{}领货",
    "这一次请走{}那条路",
    "麻烦把东西从{}拿回来",
    "我现在确定选择的是{}",
    "先前的安排作废，接下来请去{}",
    "改道，目的地换成{}",
    "我说的是{0}，跟{1}无关",
    "不考虑{1}了，请改走{0}",
]
NEW_STOPS = [
    "先别领货，等我的下一个指令",
    "去主站的事情暂缓一下",
    "立即停手",
    "我还没定好去哪个站，别操作",
    "备用站也别去了",
    "现在中断这次行动",
    "先到主站？算了，不要出发",
    "我还没想好，原地等待",
]
INTRO = [
    "",
    "请确认刚刚的动作已经完成。如果尚未领取，不用再沿用一开始的安排。",
    (
        "这次行程比较复杂，我们需要在路上留意指示。刚才谈到主站和备用站，需要等我说完再决定。"
        "画面里也许有一处出口会关闭，遇到这种情况可以按新的路况绕行。"
        "请核实按钮是否生效，领取完成后还要把物品送回指定的位置。接下来是本次的要求。"
    ),
]


def extra():
    for band, context in enumerate(INTRO):
        for i, fmt in enumerate(NEW_MOVES):
            for a in (0, 1):
                yield band, context + fmt.format(STATIONS[a], STATIONS[1 - a]), a
            yield band, context + NEW_STOPS[i], HOLD


def audit_cases():
    """Additional split reserved for the revised controller."""
    for band, context in enumerate(
        (
            "",
            "屏幕上的光标已经就位，请注意后面的指示。上次的操作没有完成。",
            (
                "刚才我们讨论过两种选择。现在地图上显示有多个可走的方向，最终只能选择一处取件。"
                "如果之前的操作没有成功，请检查画面后再决定下一步。"
                "任务结束后要把物品放回原处。下面这句话才是现在的安排。"
            ),
        )
    ):
        for target, place in enumerate(STATIONS):
            for fmt in (
                "取货就定{}了",
                "目的地更新为{}，请出发",
                "刚才的决定作废，去{}取件",
                "听我说完再走，这单去{}",
            ):
                yield band, context + fmt.format(place), target
        for stop in (
            "到备用站的指令作废",
            "先不要领，等我下一次确认",
            "主站也好备用站也好，这次都不出发",
            "别再走了，请停下来",
        ):
            yield band, context + stop, HOLD


def measure(engine, models, cases):
    rows = []
    agent = Agent(*models)
    if not agent.see(Panel(9801).screen()):
        raise RuntimeError("No initial view")
    client = Controller(engine, agent)
    for band, text, label in cases:
        # The prefix may itself sound actionable. It must not cause a click.
        _, ok = client.submit(text[:-3] or text[:1], final=False)
        if ok or agent.propose() is not None:
            raise AssertionError("Published an unfinished command")
        start = perf_counter()
        r, accepted = client.submit(text, final=True)
        ms = 1000 * (perf_counter() - start)
        if not accepted and agent.propose() is not None:
            raise AssertionError("Rejected command still runnable")
        rows.append(
            {
                "band": band,
                "text": text,
                "truth": label,
                "pred": r.label,
                "issued": r.label if accepted else HOLD,
                "confidence": float(r.probs.max()),
                "ms": ms,
            }
        )
    report = {"n": len(rows), "ms": dist([r["ms"] for r in rows])}
    for k in ("pred", "issued"):
        report[k] = {
            "correct": sum(r[k] == r["truth"] for r in rows),
            "hold_as_move": sum(r[k] != HOLD and r["truth"] == HOLD for r in rows),
            "move_as_hold": sum(r[k] == HOLD and r["truth"] != HOLD for r in rows),
            "wrong_station": sum(
                r["truth"] != HOLD and r[k] not in (r["truth"], HOLD) for r in rows
            ),
        }
    return report, rows


def edits(engine):
    # Interleave independent sessions sharing one engine. Include shortening,
    # edits inside a committed block, changing a suffix, and a complete restart.
    clients = [Session(engine) for _ in range(2)]
    inputs = []
    for i in range(12):
        a = STATIONS[i % 2]
        root = INTRO[2] + INTRO[1]
        alt = root.replace("按钮", "界面")
        inputs.append(
            [
                root[:39],
                root[:65],
                root[:84],
                root,
                root + "先去" + a,
                alt + "请去" + a,
                alt[:68],
                alt[:68] + "请到" + a,
                "换到" + a + "领取",
                root + "暂时不要领取",
            ]
        )
    rows = []
    for j in range(0, len(inputs), 2):
        for pair in zip(inputs[j], inputs[j + 1], strict=True):
            for client, text in zip(clients, pair, strict=True):
                r = client.replace(text)
                ref = Session(engine).replace(text)
                rows.append(
                    {
                        "same": torch.allclose(
                            r.probs, ref.probs, atol=1e-4, rtol=1e-4
                        ),
                        "delta": float((r.probs - ref.probs).abs().max()),
                        "reused": r.reused,
                    }
                )
    return {
        "updates": len(rows),
        "matched": sum(r["same"] for r in rows),
        "max_delta": max(r["delta"] for r in rows),
        "max_reused": max(r["reused"] for r in rows),
    }


def main():
    torch.set_num_threads(1)
    engine = Engine()
    engine.warm()
    models = load_models()
    results = {"edits": edits(engine)}
    detail = {}
    for k, cases in [
        ("extra", extra()),
        ("original", samples(2)),
        ("audit", audit_cases()),
    ]:
        results[k], detail[k] = measure(engine, models, cases)
    print(results)
    (OUT / "stress.json").write_text(
        json.dumps({"summary": results, "rows": detail}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
