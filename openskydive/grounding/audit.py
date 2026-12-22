"""Audit click positions and saved traces independently of policy training."""

import json

import torch

from ..desktop.env import Desktop
from ..pilot.read import Reader
from . import OUT, ROOT
from .net import ROLES, Grounder, assign_stations, predict


def score_frames():
    import numpy as np
    from PIL import Image

    model = Grounder.load()
    rows = json.loads((OUT / "check" / "labels.json").read_text())
    start = ROLES.index("site0")
    totals = {}
    for sample in rows:
        with Image.open(OUT / "check" / sample["name"]) as im:
            pixels = np.array(im)
        h, w = pixels.shape[:2]
        padded = np.pad(pixels, ((0, -h % 4), (0, -w % 4), (0, 0)), constant_values=245)
        with torch.inference_mode():
            raw = model(torch.from_numpy(padded).cuda()[None])[0].cpu()
            joint = raw.clone()
            if sample["kind"] == "desk":
                joint[start : start + 4] = assign_stations(raw[start : start + 4])
        for role, boxes in sample["targets"].items():
            values = totals.setdefault(
                role, {"n": 0, "raw": 0, "joint": 0, "row_hint": 0}
            )
            for x, y, w, h in boxes:
                hint = y + h // 2 if len(boxes) > 1 or role == "lot" else None
                values["n"] += 1
                values["row_hint"] += int(hint is not None)
                for name, maps in (("raw", raw), ("joint", joint)):
                    u, v, s = predict(maps, role, hint)
                    values[name] += int(x <= u < x + w and y <= v < y + h and s >= 7)
    return totals


@torch.inference_mode()
def fresh_maps(env):
    # Only the evaluator sees the rendered hit boxes, after all predictions.
    model = Grounder.load()
    reader = Reader()
    results = []
    start = ROLES.index("site0")
    for i in range(32):
        seed, layout = 84100 + i, 601003 + 473 * i
        pixels = env.reset("transfer", seed, layout=layout)
        x, y = reader.locate(pixels, "desk")
        patch = torch.from_numpy(pixels[y : y + 672, x : x + 795]).cuda()
        padded = torch.nn.functional.pad(patch, (0, 0, 0, 1), value=245)
        raw = model(padded[None])[0].cpu()
        matched = raw.clone()
        matched[start : start + 4] = assign_stations(raw[start : start + 4])
        for site in range(4):
            role = f"site{site}"
            predictions = {
                k: predict(m, role) for k, m in (("raw", raw), ("joint", matched))
            }
            ref = env._page.locator(f'[data-action="site-{site}"]').bounding_box()
            entry = {"seed": seed, "layout": layout, "role": role}
            for mode, (u, v, s) in predictions.items():
                entry[mode] = (
                    s >= 7
                    and ref["x"] <= x + u < ref["x"] + ref["width"]
                    and ref["y"] <= y + v < ref["y"] + ref["height"]
                )
            results.append(entry)
    return results


def replay(env):
    research = ROOT / "research"
    rows = json.loads((research / "grounding_results.json").read_text())["results"]
    rows += json.loads((research / "grounding_stream.json").read_text(encoding="utf8"))
    matched = 0
    for row in rows:
        result = env.replay(
            {
                "task": row["scenario"],
                "seed": row["seed"],
                "layout": row["layout"],
                "actions": row["actions"],
            }
        )
        if all(row[k] == v for k, v in result.items()):
            matched += 1
    return {"n": len(rows), "identical": matched}


def main():
    torch.set_num_threads(2)
    crops = score_frames()
    print(
        {
            k: sum(x[k] for x in crops.values())
            for k in ("n", "raw", "joint", "row_hint")
        }
    )
    with Desktop() as env:
        fresh = fresh_maps(env)
        print(
            "fresh",
            len(fresh),
            sum(x["raw"] for x in fresh),
            sum(x["joint"] for x in fresh),
        )
        replayed = replay(env)
        print(replayed)
    (ROOT / "research" / "grounding_audit.json").write_text(
        json.dumps({"crops": crops, "fresh": fresh, "replay": replayed}, indent=2)
    )


if __name__ == "__main__":
    main()
