"""Single-step RGB -> motor command. No workflow execution, scores or page handles."""

from time import perf_counter

import numpy as np
import torch

from ..grounding.net import ROLES, heatmaps, predict
from ..pilot.vision import Unreadable, augment, encode
from . import ACTIONS
from .features import Windows
from .objects import decode, regions, stack

# Output vocabulary: panel and location channel, never a sequence of commands.
POINTERS = {
    "mail": ("dock", "mail"),
    "stock": ("dock", "stock"),
    "files": ("dock", "files"),
    "stock_search": ("stock", "search"),
    "file_search": ("files", "search"),
    **{k: ("stock", k) for k in ("lot", "quantity", "reserve", "release")},
    **{k: ("files", k) for k in ("read", "row", "archive")},
    "code": ("desk", "code"),
    "site": ("desk", "site"),
    "primary": ("modal", "primary"),
    "folder": ("modal", "folder"),
}
WRITERS = ["type.sku", "type.amount", "type.document", "type.receipt", "type.seal"]


class Agent:
    def __init__(self, backbone, policy, reader, grounder, *, current=False, drop=None):
        self.backbone, self.policy, self.net, self.grounder = (
            backbone,
            policy,
            reader,
            grounder,
        )
        self.eye = Windows()
        self.features = []
        self.previous = [len(ACTIONS)]
        self.memory = torch.zeros(1, 3, 7, 19, device=policy.bank.device)
        self.current = current
        self.drop = drop
        self.trace = []

    def crop(self, frame, panel):
        if panel == "dock":
            return 0, 785, frame[785:]
        if panel == "modal":
            return 400, 240, frame[240:700, 400:1040]
        x, y = self.eye.locate(frame, panel)
        w, h = {
            "stock": (855, 630),
            "files": (806, 675),
            "desk": (795, 672),
            "mail": (470, 665),
        }[panel]
        return x, y, frame[y : y + h, x : x + w]

    def inputs(self, frame):
        try:
            mail = self.crop(frame, "mail")[2]
        except Unreadable:
            mail = np.full((665, 470, 3), 255, np.uint8)
        try:
            stock = self.crop(frame, "stock")[2][260:495, 420:810]
        except Unreadable:
            stock = np.full((235, 390, 3), 255, np.uint8)
        return regions(mail, stock, frame[450:565, 500:660])

    def observations(self, frame):
        return self.net.read(stack([self.inputs(frame)], self.memory.device))

    def click(self, frame, name):
        panel, role = POINTERS[name]
        x, y, crop = self.crop(frame, panel)
        h, w = crop.shape[:2]
        data = torch.from_numpy(
            np.pad(crop, ((0, -h % 4), (0, -w % 4), (0, 0)), constant_values=245)
        ).to(self.memory.device)
        logits = heatmaps(self.grounder, data[None], panel)[0]
        hint = None
        if role == "site":
            role = "site" + str(int(self.memory[0, 2, 4, :4].argmax()))
        if role == "lot":
            # Match the learned row index to the four ordered peaks of the detector.
            line = logits[ROLES.index("lot")].amax(1)
            peaks = torch.nn.functional.max_pool1d(line[None, None], 15, 1, 7).flatten()
            centers = (
                line.masked_fill(line != peaks, -torch.inf)
                .topk(4)
                .indices.sort()
                .values
            )
            hint = int(centers[self.memory[0, 1, 0, :4].argmax()]) * 4 + 2
        u, v, score = predict(logits, role, hint)
        if score < 7 or not (0 <= u < w and 0 <= v < h):
            raise Unreadable(f"unreliable point: {role} ({score})")
        return ["click", [x + u, y + v]]

    @torch.inference_mode()
    def act(self, frame, *, shared=None):
        tic = perf_counter()
        if shared is None:
            tokens = augment(encode(self.backbone, [self.eye.view(frame)]), [frame])
        else:
            tokens = shared
        self.last_tokens = tokens
        self.features.append(self.policy.visual(tokens))
        logits, g = self.policy(
            torch.stack(self.features, 1),
            torch.tensor([self.previous], device=self.memory.device),
        )
        index = int(logits[0, -1].argmax())
        name = ACTIONS[index]
        self.previous.append(index)
        gate = g[:, -1].sigmoid()
        values = self.observations(frame)
        qty = values[3][:, 0].softmax(-1) if self.current else self.memory[:, 0, 6]
        fresh, _, _ = self.net.values(values, qty)
        self.memory = (
            fresh
            if self.current
            else torch.lerp(self.memory, fresh, gate[:, :, None, None])
        )
        if self.drop is not None:
            self.memory[:, self.drop] = fresh[:, self.drop]
        if name in POINTERS:
            action = self.click(frame, name)
        elif name in WRITERS:
            chars = (
                self.net.write(self.memory)[0, WRITERS.index(name)].argmax(-1).tolist()
            )
            action = ["type_text", decode(chars)]
        elif name.startswith("wait."):
            action = ["wait", int(name.split(".")[1])]
        elif name.startswith("key."):
            action = ["key", name.split(".")[1]]
        elif name == "stop":
            action = ["stop"]
        else:
            raise ValueError(name)
        self.trace.append(
            {
                "op": name,
                "action": action,
                "gates": [round(v, 4) for v in gate[0].tolist()],
                "ms": round((perf_counter() - tic) * 1000, 2),
            }
        )
        return action
