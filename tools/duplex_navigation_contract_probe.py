"""Emit deterministic contract acceptance counts; does not load model weights."""
from itertools import permutations
import json

from openskydive.duplex import APP_NAMES
from openskydive.duplex.v3_language_route import decode_complete_v3, decode_exact_navigation_v3


class Stub:
    tok = None

    def __init__(self, actions):
        self.raw = "PLAN\n" + "|".join("OPEN:" + app.upper() for app in actions) + "\nEND"

    def generate_stream_json(self, *_):
        return self.raw, 8


def measure():
    rows = []
    for route in (decode_complete_v3, decode_exact_navigation_v3):
        for form in ("pre", "post"):
            accepted = dict.fromkeys(("exact", "collapsed", "neighbour", "permuted"), 0)
            count = 0
            for a, b in permutations(APP_NAMES, 2):
                first = f"连续打开两次{APP_NAMES[a]}" if form == "pre" else f"打开{APP_NAMES[a]}两次"
                request = f"{first}，然后打开{APP_NAMES[b]}"
                candidates = ((a, a, b), (a, b), (a, b, b), (a, b, a))
                for name, steps in zip(accepted, candidates, strict=True):
                    outcome = route(Stub(steps), request, lambda: False)
                    accepted[name] += int(outcome.status == "ready")
                count += 1
            rows.append({"route": route.__name__, "form": form, "cases_each": count,
                         "accepted": accepted})
    return {"scope": "CPU stub transport, not model inference or action execution", "rows": rows}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
