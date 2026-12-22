"""Fit landmark queries on archived demonstrations, cache observations, never open the environment."""

import json

import numpy as np
import torch

from ..motor import ACTIONS
from ..motor import OUT as DEMOS
from ..motor.features import Windows, read_frame
from . import OUT
from .vision import NAMES, Retina


def fit_queries():
    eye = Windows()
    samples = {k: [] for k in NAMES}
    for seed in (4217, 4218, 32009, 60712, 21970, 19281):

        def patch(frame, key, x, y):
            samples[key].append(frame[y - 16 : y + 16, x - 16 : x + 16])

        root = DEMOS / "train" / f"split-{seed}"
        actions = json.loads((root / "actions.json").read_text())
        frame = read_frame(root, 0)
        for j, name in ((0, "mail"), (1, "stock"), (20, "files"), (0, "desk")):
            a = read_frame(root, j)
            x, y = eye.locate(a, name)
            patch(a, name, x + 34, y + 27)
            if name == "stock":
                patch(a, "table", x + 452, y + 226)
            if name == "mail":
                top = np.flatnonzero(
                    np.all(a[y : y + 665, x + 40] == [243, 246, 250], -1)
                )[0]
                patch(a, "facts", x + 63, y + 25 + top)
        dock_x = next(v[0] for name, v in actions if name == "mail")
        patch(frame, "dock", dock_x - 40, 839)
        for key in ("transfer", "split", "recall"):
            a = read_frame(DEMOS / "train" / f"{key}-{seed}", 0)
            x, y = eye.locate(a, "mail")
            patch(a, key, x + 48, y + 94)
        for key, i, x, y in (
            ("pending", 9, 680, 758),
            ("ticket", 24, 507, 325),
            ("review", 30, 507, 406),
            ("update", 32, 507, 376),
            ("retry", 10, 507, 423),
            ("done", 61, 507, 373),
        ):
            patch(read_frame(root, i), key, x, y)
    return torch.from_numpy(
        np.stack([np.mean(samples[k], axis=0) for k in NAMES])
    ).float()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    q = fit_queries()
    torch.save(q, OUT / "queries.pt")
    retina = Retina(q).cuda()
    for part in ("train", "dev"):
        data = []
        for p in sorted((DEMOS / part).glob("*/actions.json")):
            actions = json.loads(p.read_text())
            tokens = []
            locations = []
            for start in range(0, len(actions), 6):
                a = np.stack(
                    [
                        read_frame(p.parent, i)
                        for i in range(start, min(start + 6, len(actions)))
                    ]
                )
                features, coords, _ = retina(torch.from_numpy(a).cuda())
                tokens.append(features.cpu())
                locations.append(coords.cpu())
            y = torch.tensor([ACTIONS.index(k) for k, v in actions])
            data.append((p.parent.name, torch.cat(tokens), y, torch.cat(locations)))
        torch.save(data, OUT / f"{part}.pt")
        print(part, len(data), flush=True)


if __name__ == "__main__":
    main()
