"""User-input side of the simulator. The visual policy receives only the rendered update."""

from time import perf_counter

from ..streaming.controller import STOP, permitted
from ..streaming.data import STATIONS as ALIASES
from ..streaming.runtime import Session

STATIONS = ("北岸站", "东港站", "松林站", "南湾站")


def alias(text):
    """Map up to two explicit station candidates to the existing two-way head."""
    ids = [i for i, name in enumerate(STATIONS) if name in text]
    if not 1 <= len(ids) <= 2 or STOP.search(text) or any(a in text for a in ALIASES):
        return None
    for index, station in enumerate(ids):
        text = text.replace(STATIONS[station], ALIASES[index])
    return text, ids


class DispatchInput:
    def __init__(self, engine):
        self.engine = engine
        self.session = Session(engine)
        self.events = []
        self.pending = False

    def submit(self, env, text, *, final):
        start = perf_counter()
        if not self.pending:
            env.signal("pause")
            self.pending = True
        parsed = alias(text)
        station = None
        result = None
        if parsed:
            normalized, ids = parsed
            try:
                result = self.session.replace(normalized)
            except ValueError:
                self.session.reset()
            if (
                final
                and result
                and result.label < len(ids)
                and permitted(normalized, result, self.engine.thresholds[32])
            ):
                station = ids[result.label]
        if final:
            self.session.reset()
        if station is not None:
            env.signal("resume")
            if env.redirect(station):
                self.pending = False
            else:
                env.signal("pause")
                station = None
        self.events.append(
            {
                "text": text,
                "final": final,
                "target": station,
                "depth": result.depth if result else None,
                "reused_tokens": result.reused if result else 0,
                "ms": round(1000 * (perf_counter() - start), 2),
            }
        )
        return station
