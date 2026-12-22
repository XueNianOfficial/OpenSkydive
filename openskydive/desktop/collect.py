"""Render saved actions to pixel-only supervised examples, one directory per task."""

import json
from pathlib import Path

from .env import TASKS, Desktop
from .evaluate import OUT


def collect(env, trace, directory):
    directory.mkdir(parents=True, exist_ok=True)
    env.reset(trace["task"], trace["seed"])
    rows = []
    frame = "000.png"
    (directory / frame).write_bytes(env.png())
    for i, action in enumerate(trace["actions"], 1):
        env.perform(action)
        nxt = f"{i:03d}.png"
        (directory / nxt).write_bytes(env.png())
        rows.append(
            json.dumps(
                {"image": frame, "action": action, "next_image": nxt},
                ensure_ascii=False,
            )
        )
        frame = nxt
    result = env.score()
    if result != trace["score"] or not result["success"]:
        raise ValueError(f"Trace no longer matches the environment: {result}")
    (directory / "steps.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")
    return len(rows)


def build_player():
    actions = {
        task: json.loads((OUT / f"{task}.json").read_text(encoding="utf8"))["actions"]
        for task in TASKS
    }
    template = Path(__file__).with_name("player.html").read_text(encoding="utf8")
    data = json.dumps(actions).replace("<", r"\u003c")
    (OUT / "demos" / "index.html").write_text(
        template.replace("/*DATA*/", data), encoding="utf8"
    )


def main():
    with Desktop() as env:
        for task in TASKS:
            trace = json.loads((OUT / f"{task}.json").read_text(encoding="utf8"))
            n = collect(env, trace, OUT / "demos" / task)
            print(task, n, "transitions", flush=True)
    build_player()


if __name__ == "__main__":
    main()
