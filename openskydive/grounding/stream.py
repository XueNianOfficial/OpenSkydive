"""Exercise the frozen language and vision backbones on a single GPU."""

import json

import torch

from ..desktop.env import Desktop
from ..encode import Encoder
from ..pilot.model import Controller
from ..streaming.runtime import Engine
from . import ROOT
from .agent import VisualPilot
from .evaluate import TEST, rollout
from .language import DispatchInput
from .net import Grounder

MESSAGES = [
    ("原定北岸站", "原定北岸站，现在切换到东港站", 1),
    ("先别去松林站", "先别去松林站，请去南湾站", 3),
    ("去东港站", "去北岸站，别去东港站", 0),
    ("先去北岸站", "先去北岸站？不，去松林站。", 2),
]


def main():
    torch.set_num_threads(2)
    backbone = Encoder()
    engine = Engine(encoder=backbone)
    engine.warm(widths=())
    model = Controller.load()
    pointer = Grounder.load()
    rows = []
    with Desktop() as env:
        for (seed, layout), (partial, final, expected) in zip(
            TEST, MESSAGES, strict=True
        ):
            channel = DispatchInput(engine)

            def update(desktop, channel=channel, partial=partial, final=final):
                channel.submit(desktop, partial, final=False)
                desktop.wait(1800)
                if not desktop.score()["paused"] or desktop.score()["dispatches"]:
                    raise AssertionError("Partial input failed to hold pending send")
                channel.submit(desktop, final, final=True)

            agent = VisualPilot(backbone, model, pointer, stride=900)
            r = rollout(
                env, agent, "transfer", seed, layout, interrupt=True, message=update
            )
            chosen = channel.events[-1]["target"] if channel.events else None
            r.update(
                expected=expected,
                input=channel.events,
                correct=chosen == expected
                and r["success"]
                and r["dispatches"] == 1
                and r["invalidated"] == 1,
            )
            rows.append(r)
            print(seed, expected, chosen, r["correct"], flush=True)
    (ROOT / "research" / "grounding_stream.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
