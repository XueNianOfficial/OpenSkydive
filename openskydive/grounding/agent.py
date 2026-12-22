"""Learned screen-space pointing. Never accepts a page, DOM, task ID or layout seed."""

from time import perf_counter

import numpy as np
import torch

from ..pilot.agent import Pilot
from ..pilot.vision import Unreadable
from .net import heatmaps, predict


class VisualPilot(Pilot):
    def __init__(self, backbone, model, pointer, **kwargs):
        super().__init__(backbone, model, **kwargs)
        self.pointer = pointer
        self.points = []

    @torch.inference_mode()
    def point(self, frame, panel, role, row=None):
        start = perf_counter()
        if panel == "dock":
            x, y, w, h = 0, 785, 1440, 115
        elif panel == "modal":
            x, y, w, h = 400, 240, 640, 460
        else:
            x, y = self.reader.locate(frame, panel)
            w, h = {"stock": (855, 630), "files": (806, 675), "desk": (795, 672)}[panel]
        tile = frame[y : y + h, x : x + w]
        tile = np.pad(tile, ((0, -h % 4), (0, -w % 4), (0, 0)), constant_values=245)
        data = torch.from_numpy(tile).to(next(self.pointer.parameters()).device)
        maps = heatmaps(self.pointer, data[None], panel)[0]
        dx, dy, score = predict(maps, role, row)
        point = [x + dx, y + dy]
        self.points.append(
            {
                "panel": panel,
                "role": role,
                "point": point,
                "score": score,
                "ms": round((perf_counter() - start) * 1000, 2),
            }
        )
        if score < 7 or not (0 <= dx < w and 0 <= dy < h):
            raise Unreadable(f"uncertain {panel}/{role}")
        return point

    def execute(self, skill, frame, screen, perform):
        def key(k):
            perform(["key", k])

        def click(image, panel, name, row=None):
            perform(["click", self.point(image, panel, name, row)])

        def fill(image, panel, name, text):
            click(image, panel, name)
            key("Control+a")
            perform(["type_text", str(text)])

        def open_panel(image, name):
            click(image, "dock", name)
            return screen()

        if skill == "stock":
            self.fields = self.reader.brief(frame, True)
            fill(open_panel(frame, "stock"), "stock", "search", self.fields[1])
        elif skill == "reserve":
            if not self.fields or not self.fields[3]:
                raise Unreadable("missing quantity")
            _, _, cy, n = self.reader.lot(frame, self.fields[3])
            click(frame, "stock", "lot", cy)
            fill(screen(), "stock", "quantity", n)
            key("Enter")
        elif skill == "retry":
            key("Escape")
            click(screen(), "stock", "reserve")
        elif skill == "amend":
            key("Escape")
            self.seal = None
            self.fields = self.reader.brief(open_panel(screen(), "mail"), False)
        elif skill in ("lookup", "archive", "receipt"):
            if self.fields is None:
                self.fields = self.reader.brief(frame, False)
            order, _, rev, _ = self.fields
            fill(
                open_panel(frame, "files"),
                "files",
                "search",
                order + "-" + ("ACK" if skill == "receipt" else rev),
            )
        elif skill == "read":
            click(frame, "files", "read")
        elif skill == "attach":
            self.seal = self.reader.document(frame)
            click(frame, "modal", "primary")
        elif skill in ("dispatch", "withdraw"):
            if self.seal is None:
                raise Unreadable("missing seal")
            code, site = self.seal
            if skill == "dispatch":
                click(frame, "desk", f"site{site}")
                frame = screen()
            fill(frame, "desk", "code", code)
            key("Enter")
        elif skill == "confirm":
            click(frame, "modal", "primary")
        elif skill == "release":
            click(open_panel(frame, "stock"), "stock", "release")
        elif skill == "move":
            click(frame, "files", "row")
            click(screen(), "files", "archive")
        elif skill in ("cancel_folder", "ack_folder"):
            click(frame, "modal", "folder")
            key("Home")
            key("ArrowDown")
            if skill == "ack_folder":
                key("ArrowDown")
            key("Enter")
            click(screen(), "modal", "primary")
        elif skill == "poll":
            perform(["wait", self.stride])
        else:
            raise ValueError(skill)
