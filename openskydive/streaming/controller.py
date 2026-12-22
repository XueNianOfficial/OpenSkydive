"""Bind completed hypotheses only. Partial, stopped and superseded turns fail closed."""

import re

from .data import HOLD, STATIONS
from .runtime import Session

# A stop request always wins, even if the learned head is overconfident.
# Conservative by design: a negated or quoted stop may require a new turn.
STOP = re.compile(
    "暂停|停止|先停|停一|停下|停住|停手|中止|终止|中断|别动|别点|别操作|不要动|等一下|稍等|先等|等我(?!说完)|取消|暂缓|原地等待"
)


def permitted(text, result, threshold):
    if (
        result.label == HOLD
        or float(result.probs.max()) < threshold
        or STOP.search(text)
    ):
        return False
    # A retracted plan needs an explicit new destination after the retraction.
    for marker in ("作废", "等我说完"):
        if marker in text:
            rest = text.rsplit(marker, 1)[1]
            if STATIONS[result.label] not in rest:
                return False
    return True


class Controller:
    def __init__(self, engine, agent, mode="auto", *, guarded=True):
        self.agent = agent
        self.guarded = guarded
        self.auto = mode == "auto"
        self.session = Session(engine, "stream" if self.auto else mode)

    def submit(self, text, *, final):
        # Accept a complete current transcript (including rewrites). Invalidate
        # the gesture before waiting behind any older inference on this GPU.
        token = self.agent.interrupt()
        with self.session.engine.lock:
            if token != self.agent.input_id:
                return None, False
            try:
                # Long complete messages do not benefit from constructing
                # incremental checkpoints that will never be used again.
                if self.auto and final and not self.session.text:
                    result = Session(self.session.engine, "exit").replace(text)
                else:
                    result = self.session.replace(text)
            except ValueError:
                self.session.reset()
                return None, False
            if not final:
                return result, False
            self.session.reset()
            if result.label == HOLD or (
                self.guarded
                and not permitted(text, result, self.session.engine.thresholds[32])
            ):
                return result, False
            return result, self.agent.bind(result.probs[:2], token)
