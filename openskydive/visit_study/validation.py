"""Verify frame, vector, source, clock, page and process order before scoring."""

from re import fullmatch
from struct import pack

from ..duplex.device_overlap_audit import typed_equal
from ..effect_study import features, verification
from ..overlap.disclosure import fields
from ..paired.evidence import require
from ..relay import APPS
from . import admission, events, plan


def duration(values, width):
    require(
        type(values) is list
        and len(values) == width
        and all(type(x) is int and x >= 0 for x in values)
        and values == sorted(values),
        "missing, invalid or reversed clock",
    )
    return values[-1] - values[0]


def locate(scores, cells, goal):
    """Independent localization using the published 0.5 threshold and cell centers."""
    index = APPS.index(goal)
    if scores[index] < 0.5:
        index = 12
    if scores[index] < 0.5:
        return None
    y, x = divmod(cells[index], 30)
    return ["page" if index == 12 else "open", [x * 32 + 16, y * 32 + 16]]


def frame(f, key, role, goal):
    fields(
        f,
        ("key", "seq", "times", "jpeg", "rgb", "grid", "scores", "cells", "prediction"),
    )
    require(
        typed_equal(f["key"], [*key, role])
        and typed_equal(f["seq"], plan.frame_seq(*key, role))
        and all(
            type(f[k]) is str and fullmatch(r"[0-9a-f]{64}", f[k])
            for k in ("jpeg", "rgb", "grid")
        )
        and duration(f["times"], 8) > 0
        and f["times"][0] < f["times"][1]
        and f["times"][3] < f["times"][4],
        "invalid frame identity, bytes or capture",
    )
    verification.fp32(f["scores"], 29)
    cells = f["cells"]
    require(
        all(0 <= x <= 1 for x in f["scores"])
        and type(cells) is list
        and len(cells) == 29
        and all(type(x) is int and 0 <= x < 540 for x in cells)
        and typed_equal(f["prediction"], locate(f["scores"], cells, goal)),
        "different location or pooled evidence",
    )


def effect(q, key, goal):
    call = q["effect"]
    fields(
        call, ("key", "seq", "features", "logits", "probabilities", "verdict", "times")
    )
    b, v = q["B"], q["V"]
    verification.fp32(call["features"], 15)
    require(
        typed_equal(call["key"], [*key, "open"])
        and typed_equal(call["seq"], [b["seq"], v["seq"]])
        and duration(call["times"], 2) > 0
        and features.signature(call)
        == features.projection(b["scores"], v["scores"], goal, "open"),
        "unbound Effect call",
    )
    return verification.vector(call)


def request(q, spec, index):
    fields(
        q,
        (
            "index",
            "snapshot_start",
            "pre",
            "query_start",
            "B",
            "point",
            "armed",
            "issue",
            "sent",
            "settle",
            "V",
            "effect",
            "post",
            "end",
        ),
    )
    require(typed_equal(q["index"], index), "wrong request index")
    for side in ("pre", "post"):
        events.snapshot(q[side])
    key = [spec["episode"], index]
    for role in ("B", "V"):
        frame(q[role], key, role, spec["goal"])
    prediction = q["B"]["prediction"]
    expected = prediction[1] if prediction and prediction[0] == "open" else None
    require(typed_equal(q["point"], expected), "dispatch not bound to B")
    clocks = [q["snapshot_start"], q["query_start"], *q["B"]["times"]]
    error = None
    if expected is None:
        require(
            all(q[k] is None for k in ("armed", "issue", "sent", "settle", "effect")),
            "unexpected input after omitted dispatch",
        )
    else:
        require(
            typed_equal(q["armed"], plan.fault(spec["word"][index - 1]))
            and duration([q["issue"], q["sent"]], 2) > 0
            and duration(q["settle"], 2) > 0,
            "wrong control or missing dispatch",
        )
        clocks.extend([q["issue"], q["sent"], *q["settle"]])
        error = effect(q, key, spec["goal"])
    clocks.extend(q["V"]["times"])
    if error is not None:
        clocks.extend(q["effect"]["times"])
    clocks.append(q["end"])
    duration(clocks, len(clocks))
    return error


def episode(row, spec):
    fields(row, ("spec", "start", "reset_return", "settle", "requests", "end"))
    require(
        typed_equal(row["spec"], spec)
        and type(row["requests"]) is list
        and len(row["requests"]) == 2
        and duration(row["settle"], 2) > 0,
        "wrong episode, request count or reset",
    )
    errors = []
    chronology = [row["start"], row["reset_return"], *row["settle"]]
    for i, q in enumerate(row["requests"], 1):
        error = request(q, spec, i)
        if error is not None:
            errors.append(error)
        chronology.extend([q["snapshot_start"], q["end"]])
    duration([*chronology, row["end"]], 9)
    return errors


def consistency(episodes):
    """Equal bytes imply consistent inference. Keep all raw calls in the denominator."""
    decoded, grids, views, outputs = {}, {}, {}, {}
    for row in episodes:
        for q in row["requests"]:
            for role in ("B", "V"):
                f = q[role]
                vector = (pack("<29f", *f["scores"]), tuple(f["cells"]))
                require(
                    decoded.setdefault(f["jpeg"], f["rgb"]) == f["rgb"]
                    and grids.setdefault(f["rgb"], f["grid"]) == f["grid"]
                    and views.setdefault(f["grid"], vector) == vector,
                    "inconsistent decoding, grid or pooled output",
                )
            call = q["effect"]
            if call is not None:
                signature = features.signature(call)
                result = pack("<6f", *call["logits"], *call["probabilities"])
                require(
                    outputs.setdefault(signature, result) == result,
                    "different repeated logits",
                )
    return {
        "jpeg": len(decoded),
        "rgb": len(grids),
        "grid": len(views),
        "effect_inputs": len(outputs),
    }


def timeline(episodes, lifecycle, resources):
    n = admission.verify(resources["samples"], resources["checks"])
    require(typed_equal(resources["cold_checks"], n), "wrong cold interval count")
    active = iter(resources["checks"][n:])
    last = next(active)["at"]
    require(
        type(lifecycle) is list and len(lifecycle) == 8, "missing browser lifecycle"
    )
    for wave in (1, 2):
        block = lifecycle[(wave - 1) * 4 : wave * 4]
        for entry, phase in zip(
            block, ("launch", "opened", "closing", "closed"), strict=True
        ):
            require(
                type(entry) is list
                and len(entry) == (4 if phase == "opened" else 3)
                and typed_equal(entry[:2], [phase, wave]),
                "wrong browser lifecycle",
            )
        launch, opened, closing, closed = block
        require(
            type(opened[3]) is str and fullmatch(r"[0-9]+(?:\.[0-9]+){3}", opened[3]),
            "unrecognized Edge version",
        )
        duration([last, next(active)["at"], launch[2], opened[2]], 4)
        last = opened[2]
        for row in episodes:
            if row["spec"]["wave"] == wave:
                duration([last, next(active)["at"], row["start"], row["end"]], 4)
                last = row["end"]
        last_check = next(active)["at"]
        duration([last, closing[2], closed[2], last_check], 4)
        last = last_check
    duration([last, next(active)["at"]], 2)
    require(not list(active), "unexpected active check")


def verify(episodes, lifecycle, resources):
    require(type(episodes) is list and len(episodes) == 96, "incomplete episode set")
    errors = []
    for row, spec in zip(episodes, plan.order(), strict=True):
        errors.extend(episode(row, spec))
    timeline(episodes, lifecycle, resources)
    return {
        "episodes": len(episodes),
        "requests": 2 * len(episodes),
        "reader": 4 * len(episodes),
        "effect": len(errors),
        "softmax_max": max(errors, default=None),
        "distinct": consistency(episodes),
    }
