"""Export reproducible measurements and a compact offline screen-by-screen viewer."""

import base64
import json
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from ..recurrent.evaluate import episode, summarize, words
from .agent import Agent, load_models
from .evaluate import Disturbed
from .model import OUT, STAY, load_transition

RESEARCH = Path(__file__).resolve().parents[2] / "research"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def png(rgb):
    b = BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


def replay():
    trace = []

    class Recorder(Agent):
        def see(self, rgb):
            prior, forecast, action = self.previous, self.forecast, self.expected
            old_cargo = int(self.focus[5:].argmax()) if prior is not None else None
            before = self.events.copy()
            if not super().see(rgb):
                return False
            if prior is None or self.previous is prior:
                return True
            diff = self.events - before
            key = action[0] if action else STAY
            kind = "ok"
            if diff["road_change"]:
                kind = "closure"
            elif diff["no_effect"]:
                kind = "pickup" if key == STAY else "drop"
            elif diff["unexpected_move"]:
                kind = "slip"
            visual, inventory, visible = forecast
            pred = visual[key]
            actual = self.past_logits
            role = actual[0].argmax(-1)
            links = (actual[2] > 0) & (role[:, None] != 0)
            rows = []
            for i in range(25):
                label = int(pred[i, :5].argmax())
                ports = pred[i, 5:9] > 0.5
                mismatch = bool(label != role[i] or (ports != links[i]).any())
                rows.append(
                    [label, ports.int().tolist(), mismatch] if visible[key, i] else None
                )
            trace.append(
                {
                    "kind": kind,
                    "command": key if action else 5,
                    "motion": self.last_motion,
                    "prediction": rows,
                    "cargo": int(inventory[key].argmax()) if action else old_cargo,
                    "actual": int(actual[1][12].argmax()),
                    "confirmed": self.verified is not None,
                    "previous": png(
                        prior.transpose(0, 2, 1, 3, 4).reshape(240, 240, 3)
                    ),
                    "screen": png(rgb),
                }
            )
            return True

    net = load_transition()
    result = episode(
        load_models(),
        words(),
        16000,
        1,
        "three_switches",
        panel_factory=Disturbed,
        agent_factory=lambda *a, **k: Recorder(*a, transition=net, **k),
    )
    expected = read("new_sparse_Disturbed")[0]
    if not result["success"] or [list(x) for x in result["trace"]] != expected["trace"]:
        raise ValueError("Replay differs from measured run")
    events = {x["kind"] for x in trace}
    if not {"closure", "pickup", "drop", "slip"} <= events:
        raise ValueError(events)
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (RESEARCH / "predictive_replay.html").write_text(
        page.replace("/*TRACE*/", json.dumps(trace)), encoding="utf8"
    )
    return {
        "seed": 16000,
        "frames": len(trace),
        "faults": [i + 1 for i, x in enumerate(trace) if x["kind"] != "ok"],
    }


def main():
    torch.set_num_threads(1)
    result = {k: read(k) for k in ("training", "adaptation", "evaluation", "adapted")}
    result["live"] = read("live")["summary"]
    for name in ("evaluation", "adapted"):
        for key, stats in result[name].items():
            if key != "motion" and not summarize(read(key)).items() <= stats.items():
                raise ValueError(key)
    dense, sparse = read("new_dense_Disturbed"), read("new_sparse_Disturbed")
    result["equal_traces"] = sum(
        a["seed"] == b["seed"] and a["trace"] == b["trace"]
        for a, b in zip(dense, sparse, strict=True)
    )
    result["replay"] = replay()
    print(result["replay"], result["equal_traces"])
    (RESEARCH / "predictive_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
