"""Inference sees RGB and the user utterance only. No access to the test fixture."""

from dataclasses import asdict
from time import perf_counter as now

import torch

from .language import Language
from .policy import KEY, OPS, Core, State, embedding, features
from .vision import Discover


class Unresolved(Exception):
    pass


class Agent:
    def __init__(self, kind, archive=True):
        self.kind = kind
        self.state = State(Core.load(kind), archive)
        self.language = Language.load()
        self.eye = Discover()
        self.prev = None
        self.intent = None

    def target(self, objects, name):
        matches = [o for o in objects if o.label == name]
        if len(matches) != 1:
            raise Unresolved(f"ambiguous or absent: {name}")
        return matches[0]

    @torch.inference_mode()
    def act(self, rgb, instruction=None):
        t = now()
        if instruction is not None:
            self.intent, self.args, self.language_logits = self.language.parse(
                instruction
            )
            self.prev = None
            self.moves = self.char = 0
            self.mouse = self.held = False
            self.text = self.args[-1] if self.args and self.intent == "type" else ""
            required = {"type": 2, "drag": 2, "draw": 3}.get(self.intent, 1)
            if len(self.args) != required or any(len(word) > 8 for word in self.args):
                raise Unresolved("wrong argument count or label length")
        parsed = now()
        objects, chars = self.eye(rgb)
        seen = now()
        hue = torch.zeros(2)
        key = torch.zeros(KEY)
        remember = self.intent == "store" and not self.prev
        recall = self.intent == "recall" and not self.prev
        if remember or recall:
            key = embedding(self.args[0])
            if (
                recall
                and self.state.archive
                and not any(torch.equal(key, k) for k, _ in self.state.records)
            ):
                raise Unresolved("unknown memory key")
            if remember:
                hue = torch.tensor(self.target(objects, self.args[0]).color)
        x = features(
            self.intent,
            self.prev,
            self.moves,
            len(self.text) - self.char,
            self.mouse,
            self.held,
            key,
            hue,
        )
        encoded = now()
        logits, color, address, base = self.state.advance(x, remember, recall)
        op = OPS[int(logits.argmax())]
        inferred = now()
        if op == "move":
            if recall:
                if not objects:
                    raise Unresolved("empty screen")
                scores = torch.tensor([o.color for o in objects]) @ color
                dest = objects[int(scores.argmax())]
            else:
                if self.moves >= len(self.args):
                    raise Unresolved("missing destination")
                dest = self.target(objects, self.args[self.moves])
            cmd = ["move", *dest.center]
            self.moves += 1
        elif op in {
            "ctrl_down",
            "ctrl_up",
            "shift_down",
            "shift_up",
            "char_down",
            "char_up",
        }:
            keyname, direction = op.split("_")
            if keyname == "char":
                if self.char >= len(self.text):
                    raise Unresolved("missing character")
                k = self.text[self.char]
                self.char += direction == "up"
            else:
                k = "Control" if keyname == "ctrl" else "Shift"
            cmd = ["key_" + direction, k]
            self.held = direction == "down"
        elif op == "enter":
            cmd = ["press", "Enter"]
        elif op == "press_a":
            cmd = ["press", "a"]
        else:
            cmd = [op]
            if op in ("down", "up"):
                self.mouse = op == "down"
        self.prev = op
        raw = {
            "intent": self.intent,
            "arguments": self.args,
            "text_logits": self.language_logits if instruction else None,
            "op_logits": logits.tolist(),
            "glyph_logits": chars,
            "native_hue": base.tolist(),
            "read_logits": address,
            "output_hue": color.tolist(),
            "objects": [asdict(o) for o in objects],
            "records": len(self.state.records),
        }
        end = now()
        timing = {
            stage: 1000 * (b - a)
            for stage, a, b in zip(
                ["text", "vision", "binding", "core", "decode"],
                [t, parsed, seen, encoded, inferred],
                [parsed, seen, encoded, inferred, end],
            )
        }
        return {
            "op": op,
            "cmd": cmd,
            "tick": self.state.tick,
            "raw": raw,
            "ms": 1000 * (end - t),
            "timing": timing,
        }
