"""Three revisions per simulated delivery, with moving actuator and live RGB poller."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter, sleep

import torch

from ..recurrent.agent import load_models
from ..recurrent.evaluate import episode, summarize
from .controller import Controller
from .data import OUT, STATIONS
from .evaluate import MODES, dist
from .runtime import Engine


def instruction(seed, index, new):
    # Vary length independently from target and intervention order.
    band = (seed + index) % 3
    lead = [
        "",
        "请注意沿途的通行状况，取件后记得返回归还点。如果出口临时关闭，请换条路走。",
        (
            "请注意沿途的通行状况，取件后记得返回归还点。如果出口临时关闭，请换条路走。"
            "现在路上有一些情况需要留意。不要重复领取，完成操作后需要重新核对画面。"
            "刚才提到的路线只是之前的安排，如果中途有新的要求，就以最新的通知为准。"
            "出发前仔细核对取件地点和行进方向，途中的临时变化也需要处理。"
        ),
    ]
    phrase = ["换到{}领取", "这次就选{}吧", "请把取件地点换到{}", "向{}出发"][
        (seed // 3 + index) % 4
    ]
    return band, lead[band] + phrase.format(STATIONS[new])


def delivery(pool, engine, models, seed, mode, **episode_options):
    turn = 0
    controller = None

    def start(agent):
        nonlocal controller
        controller = Controller(engine, agent, mode, guarded=mode == "auto")
        return controller.submit("换到主站领取", final=True)[1]

    def intervene(agent, action, screen, new, case):
        nonlocal turn
        band, command = instruction(case, turn, new)
        turn += 1
        started, finish = Event(), Event()

        def move():
            started.set()
            for _ in range(60):
                sleep(0.003)
                with agent.lock:
                    if agent.held is not action:
                        break
            return agent.commit(action), perf_counter()

        def camera():
            n = 0
            while not finish.is_set():
                if not agent.see(screen.copy()):
                    raise RuntimeError("Camera tracking failed")
                n += 1
                finish.wait(0.016)
            return n

        def plan():
            n = 0
            while not finish.is_set() and n < 8 and agent.advance(until_ready=True):
                n += 1
                sleep(0.002)
            return n

        motion = pool.submit(move)
        if not started.wait(3):
            raise TimeoutError()
        feed, planner = pool.submit(camera), pool.submit(plan)
        try:
            sleep(0.035)
            if motion.done():
                raise RuntimeError("Gesture already finished")
            origin = perf_counter()
            _draft, published = controller.submit(command[:-4], final=False)
            if published or agent.propose() is not None:
                raise AssertionError("Draft was actionable")
            sleep(0.005)
            last = perf_counter()
            result, accepted = controller.submit(command, final=True)
            end = perf_counter()
        finally:
            finish.set()
        stale, stop = motion.result(timeout=3)
        return stale, {
            "origin": last,
            "band": band,
            "text": command,
            "tokens": result.tokens,
            "reused": result.reused,
            "depth": result.depth,
            "prediction": result.label,
            "accepted": accepted,
            "stop_ms": (stop - origin) * 1000,
            "draft_to_final_ms": (last - origin) * 1000,
            "decode_ms": (end - last) * 1000,
            "frames": feed.result(),
            "precomputed": planner.result(),
        }

    return episode(
        models,
        None,
        seed,
        1,
        "three_switches",
        side=10,
        live=intervene,
        limit=240,
        start=start,
        **episode_options,
    )


def stats(rows):
    summary = summarize(rows)
    events = [e for r in rows for e in r["events"]]
    committed = [e for e in events if "commit_ms" in e]
    for e in committed:
        e["from_first_ms"] = e["draft_to_final_ms"] + e["commit_ms"]
    for e in events:
        e.pop("origin", None)
    summary.update(
        correct=sum(e["prediction"] == e["new"] for e in events),
        timed=len(committed),
        correct_timed=sum(e["prediction"] == e["new"] for e in committed),
    )
    if events:
        summary["stop_ms"] = dist([e["stop_ms"] for e in events])
    if committed:
        summary["commit_ms"] = dist([e["commit_ms"] for e in committed])
        summary["from_first_ms"] = dist([e["from_first_ms"] for e in committed])
    summary["bands"] = []
    for b in range(3):
        all_band = [e for e in events if e["band"] == b]
        valid = [e for e in committed if e["band"] == b and e["prediction"] == e["new"]]
        summary["bands"].append(
            {
                "attempted": len(all_band),
                "correct_commits": len(valid),
                "ms": dist([e["commit_ms"] for e in valid]) if valid else None,
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--guarded", action="store_true", help="Exercise the default guarded controller"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = Engine()
    engine.warm()
    models = load_models()
    modes = ("auto",) if args.guarded else MODES
    rows = {k: [] for k in modes}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in range(9710, 9722):
            shift = seed % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                rows[mode].append(delivery(pool, engine, models, seed, mode))
            print(seed, [rows[m][-1]["success"] for m in modes], flush=True)
    report = {m: stats(rs) for m, rs in rows.items()}
    print(report[modes[-1]])
    (OUT / ("guarded.json" if args.guarded else "live.json")).write_text(
        json.dumps({"summary": report, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
