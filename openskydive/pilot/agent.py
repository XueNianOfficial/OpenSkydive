"""Only the current RGB screenshot and local memory reach the decision model."""

from time import perf_counter

import torch

from . import ACTIONS
from .read import Reader
from .vision import Unreadable, augment, encode


class Pilot:
    def __init__(self, backbone, model, *, stride=600, forget=False):
        self.backbone = backbone
        self.model = model
        self.reader = Reader()
        self.stride = stride
        self.forget = forget
        self.state = None
        self.last = len(ACTIONS)
        self.fields = None
        self.seal = None
        self.log = []

    @torch.inference_mode()
    def decide(self, frame):
        start = perf_counter()
        tokens = augment(encode(self.backbone, [self.reader.view(frame)]), [frame])
        x = self.model.project(tokens)[None]
        previous = torch.tensor([[self.last]], device=x.device)
        out, self.state = self.model.step(
            x, previous, None if self.forget else self.state
        )
        p, action = out[0].softmax(-1).max(0)
        self.last = int(action)
        name = ACTIONS[self.last]
        self.log.append(
            {
                "skill": name,
                "p": round(float(p), 4),
                "ms": round((perf_counter() - start) * 1000, 2),
            }
        )
        return name

    def execute(self, skill, frame, screen, perform):
        """Ground a single selected skill. Never inspect scenario IDs, DOM or rewards."""

        def click(x, y):
            perform(["click", [x, y]])

        def key(k):
            perform(["key", k])

        def fill(x, y, text):
            click(x, y)
            key("Control+a")
            perform(["type_text", str(text)])

        def open_window(name):
            click({"mail": 528, "stock": 654, "files": 778}[name], 840)
            return self.reader.locate(screen(), name)

        if skill == "stock":
            self.fields = self.reader.brief(frame, True)
            x, y = open_window("stock")
            fill(x + 183, y + 167, self.fields[1])
        elif skill == "reserve":
            if self.fields is None or self.fields[3] is None:
                raise Unreadable("missing quantity")
            x, y, cy, n = self.reader.lot(frame, self.fields[3])
            click(x + 410, y + cy)
            fill(x + 543, y + 588, n)
            key("Enter")
        elif skill == "retry":
            key("Escape")
            x, y = self.reader.locate(screen(), "stock")
            click(x + 658, y + 588)
        elif skill == "amend":
            key("Escape")
            open_window("mail")
            self.seal = None
            self.fields = self.reader.brief(screen(), False)
        elif skill in ("lookup", "archive", "receipt"):
            if self.fields is None:
                self.fields = self.reader.brief(frame, False)
            order, _, rev, _ = self.fields
            x, y = open_window("files")
            fill(x + 184, y + 167, order + "-" + ("ACK" if skill == "receipt" else rev))
        elif skill == "read":
            x, y = self.reader.locate(frame, "files")
            click(x + 717, y + 281)
        elif skill == "attach":
            self.seal = self.reader.document(frame)
            click(889, 623)
        elif skill in ("dispatch", "withdraw"):
            if self.seal is None:
                raise Unreadable("missing seal")
            x, y = self.reader.locate(frame, "desk")
            code, site = self.seal
            if skill == "dispatch":
                u, v = ((183, 164), (649, 178), (205, 276), (538, 280))[site]
                click(x + u, y + v)
            fill(x + 588, y + 474, code)
            key("Enter")
        elif skill == "confirm":
            click(887, 535)
        elif skill == "release":
            x, y = open_window("stock")
            click(x + 78, y + 588)
        elif skill == "move":
            x, y = self.reader.locate(frame, "files")
            click(x + 403, y + 281)
            click(x + 520, y + 633)
        elif skill in ("cancel_folder", "ack_folder"):
            click(720, 483)
            key("Home")
            key("ArrowDown")
            if skill == "ack_folder":
                key("ArrowDown")
            key("Enter")
            click(887, 550)
        elif skill == "poll":
            perform(["wait", self.stride])
        else:
            raise ValueError(skill)
