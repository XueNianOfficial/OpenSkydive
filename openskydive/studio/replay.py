"""Embed traces with relative PNG links. The long episode shows its writes and final read."""

import json
from pathlib import Path

from . import VARIANTS
from .evaluate import LIVE, SEEDS
from .policy import INTENTS, OPS
from .vision import ALPHABET

TITLES = {
    "draw": "画板连线",
    "type": "键盘输入",
    "drag": "按住拖动",
    "shift": "组合点击",
    "hover": "移动悬停",
    "click": "单击",
    "abort-drag": "拖动中改口",
    "abort-shift": "按键中改口",
    "recall": "长程记忆",
}


def export():
    runs = {}
    for task in TITLES:
        scenes = [f"{task}-{SEEDS[0]}"] if task in INTENTS else [task]
        if task == "recall":
            scenes = [f"store-{i}" for i in range(4)] + ["recall-final"]
        variants = {}
        for model in VARIANTS:
            steps = []
            success = True
            for name in scenes:
                folder = LIVE / f"{name}-{model}"
                item = json.loads((folder / "run.json").read_text(encoding="utf8"))
                success = success and item["success"]
                prompt = item["instruction"]
                for i, r in enumerate(item["steps"]):
                    picture = folder / f"{i:03d}.png"
                    if not picture.exists():
                        raise FileNotFoundError(picture)
                    r.update(
                        prompt=prompt,
                        image=picture.relative_to(LIVE).as_posix(),
                        scene=name,
                        gap=r["tick"] - steps[-1]["tick"] - 1 if steps else 0,
                    )
                    if "interrupt" in r:
                        prompt = r["interrupt"]
                    steps.append(r)
            if not steps:
                raise ValueError((task, model))
            variants[model] = {"steps": steps, "success": success}
        runs[task] = variants
    data = {
        "titles": TITLES,
        "runs": runs,
        "alphabet": ALPHABET,
        "ops": OPS,
        "intents": INTENTS,
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (LIVE / "index.html").write_text(
        template.replace(
            "/*DATA*/",
            json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        ),
        encoding="utf8",
    )
    print(LIVE / "index.html")


if __name__ == "__main__":
    export()
