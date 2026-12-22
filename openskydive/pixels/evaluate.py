"""World state is accessed only by this external experiment harness for scoring."""

import json
from collections import Counter
from time import perf_counter

import torch
from safetensors.torch import load_file

from .agent import Agent, load_models
from .net import OUT, ROOT
from .panel import DIRECTIONS, Panel, plus


def words():
    return load_file(ROOT / "artifacts/routes/inputs.safetensors")["text"][6:, 3:]


def audit(env, agent):
    x, y = env.start
    truth = plus(env.start, agent.pos)
    errors = 0
    for relative, (kind, links) in agent.cells.items():
        p = plus((x, y), relative)
        actual = tuple(plus(p, d) in env.adj.get(p, ()) for d in DIRECTIONS)
        errors += int(
            p not in env.adj or env.roles.get(p, 1) != kind or actual != links
        )
    return int(truth != env.pos), errors


def run(
    seed,
    arm,
    models,
    language,
    mode="online",
    limit=160,
    trace=False,
    interruptor=None,
    side=8,
    inspect=None,
):
    env = Panel(seed, n=side)
    agent = Agent(*models, memory=mode != "frame_only")
    vocab = language[seed % 2]
    result = {
        "seed": seed,
        "arm": arm,
        "mode": mode,
        "steps": 0,
        "frames": 0,
        "explored": 0,
        "pose_errors": 0,
        "click_dropped": False,
        "revised": False,
        "closure": False,
        "old_input_commits": 0,
        "old_screen_commits": 0,
        "rejected_actions": 0,
    }
    log = []

    def finish(reason):
        _, errors = audit(env, agent)
        ok = (
            reason == "done"
            and env.cargo == 4
            and env.roles.get(env.pos) == 4
            and env.collected == [2 + arm]
            and result["revised"]
        )
        result.update(
            success=ok,
            reason=reason,
            moves=env.moves,
            bad_cells=errors,
            cells=len(agent.cells),
            rounds=agent.rounds,
            rejected_actions=env.rejected,
        )
        if trace:
            result["trace"] = log
        return result

    def capture():
        result["frames"] += 1
        rgb = env.screen()
        if not agent.see(rgb):
            return False
        result["pose_errors"] += audit(env, agent)[0]
        return True

    if not agent.instruct(vocab[0]):
        return finish("input")
    if not capture():
        return finish("initial_view")
    for t in range(limit):
        if inspect is not None:
            inspect(env.screen(), agent)
        action = agent.propose()
        if agent.done:
            return finish("done")
        if not agent.begin(action):
            return finish("no_action")
        if trace:
            log.append(
                {
                    "t": t,
                    "position": agent.pos,
                    "seen": len(agent.cells),
                    "cargo": agent.cargo,
                    "action": action.purpose,
                    "xy": action.xy,
                }
            )
        # Shared history across arms: arrive at main and start the pickup.
        # Only the user message differs. Never send the station ID to the policy.
        if (
            not result["revised"]
            and env.roles.get(env.pos) == 2
            and action.purpose == "interact"
        ):
            result["revised"] = True
            if trace:
                log[-1]["event"] = "switch" if arm else "reaffirm"
            if interruptor:
                stale, timing = interruptor(agent, action, env.screen(), arm, seed)
                result["timing"] = timing
            else:
                token = agent.interrupt()
                if not agent.instruct(vocab[arm], token):
                    return finish("revision")
                stale = agent.commit(action)
            if stale is not None:
                result["old_input_commits"] += 1
                env.click(stale)
            continue
        # After pickup, block a legal exit while the cursor is already moving.
        if (
            env.cargo in (2, 3)
            and not result["closure"]
            and action.purpose != "interact"
            and env.close_if_possible(action.xy)
        ):
            result["closure"] = True
            if trace:
                log[-1]["event"] = "road_closed"
            if mode != "blind_commit" and not capture():
                return finish("blocked_view")
            old = agent.commit(action)
            if old is not None:
                result["old_screen_commits"] += 1
                env.click(old)
                if not capture():
                    return finish("recovery")
            continue
        xy = agent.commit(action)
        if "timing" in result and "origin" in result["timing"]:
            timing = result["timing"]
            timing["new_commit_ms"] = (perf_counter() - timing.pop("origin")) * 1000
        if xy is None:
            return finish("invalid_commit")
        result["steps"] += 1
        result["explored"] += int(action.purpose == "explore")
        if not result["click_dropped"]:
            result["click_dropped"] = True
            if trace:
                log[-1]["event"] = "lost_click"
        else:
            env.click(xy)
        if not capture():
            return finish("observation")
    return finish("timeout")


def summary(rows):
    return dict(
        episodes=len(rows),
        reasons=dict(Counter(r["reason"] for r in rows)),
        max_steps=max(r["steps"] for r in rows),
        **{
            k: sum(int(r[k]) for r in rows)
            for k in (
                "success",
                "revised",
                "closure",
                "frames",
                "pose_errors",
                "cells",
                "bad_cells",
                "rejected_actions",
                "old_input_commits",
                "old_screen_commits",
                "explored",
            )
        },
    )


def main():
    torch.set_num_threads(1)
    models, text = load_models(), words()
    results = {}
    for mode in ("online", "frame_only", "blind_commit"):
        start = perf_counter()
        rows = [
            run(3000 + i, arm, models, text, mode, trace=(i == 0))
            for i in range(64)
            for arm in (0, 1)
        ]
        stats = summary(rows)
        stats["successful_pairs"] = sum(
            a["success"] and b["success"] for a, b in zip(rows[::2], rows[1::2])
        )
        results[mode] = stats
        print(mode, stats, round(perf_counter() - start, 1), flush=True)
        (OUT / f"{mode}.json").write_text(json.dumps(rows, indent=2))
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
