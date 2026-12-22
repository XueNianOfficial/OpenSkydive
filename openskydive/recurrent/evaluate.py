"""Paired pixel tests. Only this harness can read the simulator."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import torch

from ..pixels.evaluate import Panel, words
from .agent import Agent, load_models
from .model import OUT

MODES = {
    "full": {},
    "reset_plan": {"reuse": False},
    "one_step": {"rounds": 1},
    "no_spatial": {"spatial": False},
    "neither": {"spatial": False, "rounds": 1},
    "ignore_changes": {},
    "three_switches": {},
    "depth4": {"rounds": 4},
    "depth8": {"rounds": 8},
    "depth16": {"rounds": 16},
    "uniform_attention": {},
    "last_only": {"last_only": True},
}


def episode(
    models,
    text,
    seed,
    arm,
    mode="full",
    side=8,
    live=None,
    limit=160,
    start=None,
    agent_factory=Agent,
    panel_factory=Panel,
):
    env = panel_factory(seed, n=side)
    agent = agent_factory(*models, **MODES[mode])
    commands = [1, 0, 1] if mode == "three_switches" else [arm]
    vocab = text[seed % 2] if text is not None else None
    history, events = [], []
    dropped = closed = False
    stale = 0

    def finish(reason):
        ok = (
            reason == "done"
            and len(events) == len(commands)
            and not stale
            and env.collected == [commands[-1] + 2]
            and env.cargo == 4
            and env.roles.get(env.pos) == 4
        )
        return {
            "seed": seed,
            "arm": arm,
            "success": ok,
            "reason": reason,
            "stale": stale,
            "rounds": agent.rounds,
            "events": events,
            "closed": closed,
            "rejected": env.rejected,
            "moves": env.moves,
            "collected": env.collected,
            "trace": history,
        }

    initialized = start(agent) if start else agent.instruct(vocab[0])
    if not initialized or not agent.see(env.screen()):
        return finish("initial")
    for _ in range(limit):
        before = agent.rounds
        action = agent.propose()
        if agent.done:
            return finish("done")
        if not agent.begin(action):
            return finish("no_action")
        if events and "extra" not in events[-1]:
            events[-1].update(
                extra=agent.rounds - before, changed=action.xy != (120, 120)
            )
        history.append(action.xy)
        # Each revision arrives DURING the current pickup. Three switches
        # require reaching three successive, alternating pickup attempts.
        if (
            len(events) < len(commands)
            and action.purpose == "interact"
            and env.roles.get(env.pos) == 2 + len(events) % 2
        ):
            new = commands[len(events)]
            event = {"t": len(history) - 1, "new": new}
            if live:
                old, stats = live(agent, action, env.screen(), new, seed)
                event.update(stats)
            else:
                token = agent.interrupt()
                if not agent.instruct(
                    vocab[0 if mode == "ignore_changes" else new], token
                ):
                    return finish("input")
                old = agent.commit(action)
            events.append(event)
            if old is not None:
                stale += 1
                env.click(old)
            continue
        if (
            not closed
            and env.cargo in (2, 3)
            and action.purpose != "interact"
            and env.close_if_possible(action.xy)
        ):
            closed = True
            if not agent.see(env.screen()):
                return finish("closure")
            if agent.commit(action) is not None:
                stale += 1
            continue
        xy = agent.commit(action)
        if xy is None:
            return finish("invalid")
        if live and events and "origin" in events[-1]:
            from time import perf_counter

            events[-1]["commit_ms"] = (perf_counter() - events[-1].pop("origin")) * 1000
        if not dropped:
            dropped = True
        else:
            env.click(xy)
        if not agent.see(env.screen()):
            return finish("observation")
    return finish("timeout")


def summarize(rows):
    ev = [e for r in rows for e in r["events"]]
    return {
        "n": len(rows),
        "success": sum(r["success"] for r in rows),
        "switched_ok": sum(r["success"] and r["arm"] for r in rows),
        "switches": sum(r["arm"] for r in rows),
        "reached_input": sum(bool(r["events"]) for r in rows),
        "messages": len(ev),
        "closures": sum(r["closed"] for r in rows),
        "stale": sum(r["stale"] for r in rows),
        "rejected": sum(r["rejected"] for r in rows),
        "mean_rounds": sum(r["rounds"] for r in rows) / len(rows),
        "mean_moves": sum(r["moves"] for r in rows) / len(rows),
        "reasons": dict(Counter(r["reason"] for r in rows)),
    }


def evaluate(mode):
    torch.set_num_threads(1)
    models, text = load_models(), words()
    if mode == "uniform_attention":
        # Zero queries leave the same graph, value projections and FFN intact.
        with torch.no_grad():
            models[3].q.weight.zero_()
            models[3].q.bias.zero_()
    arms = (1,) if mode == "three_switches" else (0, 1)
    rows = [episode(models, text, s, a, mode) for s in range(3000, 3064) for a in arms]
    report = summarize(rows)
    if len(arms) == 2:
        report["both"] = sum(
            a["success"] and b["success"] for a, b in zip(rows[::2], rows[1::2])
        )
        for a, b in zip(rows[::2], rows[1::2]):
            if a["events"]:
                t = a["events"][0]["t"] + 1
                assert a["trace"][:t] == b["trace"][:t]
    (OUT / f"{mode}.json").write_text(json.dumps(rows))
    print(mode, report, flush=True)
    return report


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(zip(MODES, pool.map(evaluate, MODES)))
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2))
