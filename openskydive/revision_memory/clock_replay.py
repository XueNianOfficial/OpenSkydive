"""T1 clock-pair reader. Public mode uses anonymous tables and regenerated synthetic RGB."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .clock_audit_report import ACTIVE, validate
from .clock_scene import make_clock_scene, time_target
from .language_replay import Atlas, BASE, digest, read, unpack, visual_replay
from .scenario import HORIZON, TICK_MS

SCORES = BASE/"research/revision_evidence/clock"
QUESTIONS = BASE/"research/revision_evidence/clock_inputs"
MANIFEST = "f16e56f280c625eef2097c71ea92bd066a1dc9daf7bfeaa0b6961b1217976133"
INPUT_HASH = "9ee0b9275d0c0179f7cb028b05f39fb5873f44d2d09752143c495947bddd3097"
SENT = BASE/"research/revision_evidence/clock_transport/inputs.json"
TRANSPORT_HASH = "6ac01675e38f55d6825e9e10df955a1a290eab3f9578c407c6413e19bafaf5c4"
DEFAULT = BASE/"artifacts/demo/clock.html"
MOCK = BASE/"artifacts/time/mock01/traces.jsonl"
BRANCHES = tuple(product((1, 2), (2, 4), (0, 1)))
CONTEXTS = ("first", "second", "hold", "cancel", "time", "unsure")


def audit_history(prefix, receipt, record, atlas):
    indices = [int(record["idx"+str(i)]) for i in range(2)]
    kept = [int(record["ms"+str(i)]) for i in range(2)]
    onsets = [int(record["onset"+str(i)]) for i in range(2)]
    seen = [int(record["read"+str(i)]) for i in range(2)]
    assert 0 <= indices[0] < indices[1] < 24
    assert prefix.times_ms[indices].tolist() == kept
    assert prefix.times_ms[list(prefix.cue_indices)].tolist() == onsets
    assert all(side in (0, 1) for side in seen)
    target = time_target(prefix, receipt)
    query = receipt*TICK_MS-1000
    assert target == int(record["target"]) == int(np.argmin(np.abs(np.asarray(onsets)-query)))
    assert int(record["nearest"]) == int(np.argmin(np.abs(np.asarray(kept)-query)))
    return dict(times=prefix.times_ms.tolist(), onsets=list(prefix.cue_indices),
                last=[event[-1] for event in prefix.evidence], keep=indices,
                source=[atlas.frame(prefix.frames[i]) for i in indices], predicted=seen,
                target=target, sides=list(prefix.sides))


def action_path(prefix, receipt, swap, record, pred, selected, atlas):
    target = time_target(prefix, receipt)
    commands = [int(a) for a in record["issued"]]
    available = int(record["available"])
    assert int(record["selected"]) == selected
    assert int(record["target"]) == target
    assert receipt <= available < HORIZON or available == -1
    assert len(commands) == HORIZON and set(commands) <= set(range(5))
    assert not any(commands[receipt:available if available >= 0 else HORIZON])
    if pred == "unsure":
        assert not any(commands[receipt:])
    routed = -1 if available < 0 or pred == "unsure" else selected if pred == "time" else CONTEXTS.index(pred)
    assert int(record["goal"]) == routed
    ep = dict(receipt_tick=receipt, swap=bool(swap), actions=commands)
    verdict, images = visual_replay(prefix, ep, CONTEXTS[target], atlas)
    expected = dict(ok=int(verdict.success), wrong=int(verdict.wrong), late=int(verdict.late),
                    held=int(verdict.held), cancelled=int(verdict.cancelled),
                    signed=-1 if verdict.signed_tick is None else verdict.signed_tick,
                    effect=-1 if verdict.effect_tick is None else verdict.effect_tick)
    for k, expected_value in expected.items():
        if k in record:
            assert expected_value == int(record[k]), k
    return dict(tape=record["issued"], frames=images, selection=selected, routed=routed,
                available=available, ok=verdict.success, late=verdict.late, held=verdict.held,
                effect=verdict.effect_tick, signed=verdict.signed_tick, mark=verdict.delivered,
                cancelled=verdict.cancelled)


def example(rank, split, phrase, call, actions, labels, atlas):
    pred = call["pred"]
    assert pred in CONTEXTS and float(call["latency_ms"]) >= 0
    scenes = {(h, i): make_clock_scene(rank, h, i, split) for h in (1, 2) for i in (0, 1)}
    pairs = []
    for h, receipt, swap in BRANCHES:
        a, b = (scenes[h, i] for i in (0, 1))
        assert np.array_equal(a.frames, b.frames) and np.array_equal(a.current, b.current)
        assert a.cue_indices == b.cue_indices and a.times_ms[[0, -1]].tolist() == b.times_ms[[0, -1]].tolist()
        assert (a.lag, a.swap_tick, a.gate_tick) == (b.lag, b.swap_tick, b.gate_tick)
        twins = []
        for clock, prefix in enumerate((a, b)):
            choice = labels[rank, h, receipt, clock]
            view = audit_history(prefix, receipt, choice, atlas)
            view["run"] = {}
            for method in ACTIVE:
                raw = actions[rank, h, receipt, swap, clock, method]
                assert raw["pred"] == pred
                view["run"][method] = action_path(prefix, receipt, swap, raw, pred, int(choice[method]), atlas)
            twins.append(view)
        left, right = twins
        assert left["target"] != right["target"]
        assert left["keep"] == right["keep"] and left["source"] == right["source"]
        assert left["predicted"] == right["predicted"]
        assert len({v["available"] for t in twins for v in t["run"].values()}) == 1
        assert len({v["tape"][:receipt] for t in twins for v in t["run"].values()}) == 1
        assert left["run"]["uniform"]["tape"] == right["run"]["uniform"]["tape"]
        assert left["run"]["uniform"]["selection"] == right["run"]["uniform"]["selection"]
        assert not (left["run"]["uniform"]["ok"] and right["run"]["uniform"]["ok"])
        pairs.append(dict(history=h, receipt=receipt, swap=bool(swap), flip=a.swap_tick, lag=a.lag,
                          permit=a.gate_tick, twins=twins))
    return dict(rank=rank, text=phrase, latency=float(call["latency_ms"]), pred=pred, pairs=pairs)


def summary(items):
    selected = {}
    totals = {method: 0 for method in ACTIVE}
    for i, item in enumerate(items):
        for j, pair in enumerate(item["pairs"]):
            wins = {m: all(t["run"][m]["ok"] for t in pair["twins"]) for m in ACTIVE}
            for m in ACTIVE:
                totals[m] += int(wins[m])
            key = "success" if wins["learned"] else "failure"
            selected.setdefault(key, [i, j, "learned"])
            if wins["nearest"] and not wins["learned"]:
                selected.setdefault("simple", [i, j, "nearest"])
            if wins["learned"] and not wins["reply_time"] and item["pred"] == "time":
                selected.setdefault("delay", [i, j, "reply_time"])
    return totals, selected


def build_public():
    if not __debug__:
        raise RuntimeError("Enable runtime assertions")
    if digest(QUESTIONS/"manifest.json") != MANIFEST or digest(QUESTIONS/"inputs.json") != INPUT_HASH:
        raise ValueError("The public clock question pack does not match the locked input")
    validate(SCORES)
    assert digest(SENT) == TRANSPORT_HASH
    questions = read(SENT)["items"]
    assert questions == read(QUESTIONS/"inputs.json")["items"]
    calls = [row for row in unpack(SCORES/"calls.csv") if row["truth"] == "time"]
    assert len(calls) == 48 and len(questions) == 96
    actions = {(int(r["rank"]), int(r["history"]), int(r["receipt"]), int(r["swap"]),
                int(r["clock"]), r["role"]): r for r in unpack(SCORES/"branches.csv.gz")
               if r["role"] in ACTIVE and r["truth"] == "time"}
    labels = {(int(r["rank"]), int(r["history"]), int(r["receipt"]), int(r["clock"])): r
              for r in unpack(SCORES/"choice.csv")}
    assert len(actions) == 3072 and len(labels) == 384
    atlas = Atlas()
    items = []
    for row in sorted(calls, key=lambda x: int(x["rank"])):
        n = int(row["rank"])
        items.append(example(n, "formal", questions[n]["text"], row, actions, labels, atlas))
    totals, picks = summary(items)
    registered = {r["role"]: int(r["both"]) for r in unpack(SCORES/"rates.csv")
                  if r["group"] == "time" and r["role"] in ACTIVE}
    assert totals == registered
    return dict(mock=False, items=items, images=atlas.images, totals=totals, picks=picks,
                source=digest(SCORES/"branches.csv.gz"))


def build_mock():
    """Exercise the public layout with the first dev message and a fixed-delay CPU mock."""
    with MOCK.open("r", encoding="utf-8") as f:
        row = json.loads(next(f))
    assert row["input_tokens"] == -1 and row["prediction"] == "time" and row["rank"] == 0
    actions, labels = {}, {}
    for ep in row["episodes"]:
        h, receipt, swap, c = ep["history"], ep["receipt_tick"], int(ep["swap"]), ep["clock"]
        p = make_clock_scene(0, h, c, "dev")
        target = time_target(p, receipt)
        key = 0, h, receipt, c
        choice = labels.setdefault(key, dict(target=target))
        for j in range(2):
            choice[f"idx{j}"] = ep["cache_indices"][j]
            choice[f"ms{j}"] = ep["cache_ms"][j]
            choice[f"onset{j}"] = int(p.times_ms[p.cue_indices[j]])
            choice[f"read{j}"] = int(np.argmax(ep["initial_read"][j]))
        choice[ep["role"]] = ep["selection"]
        actions[0, h, receipt, swap, c, ep["role"]] = dict(
            pred="time", goal=ep["goal"], available=ep["available_tick"],
            selected=ep["selection"], target=target, issued="".join(map(str, ep["actions"])))
    atlas = Atlas()
    call = dict(pred="time", latency_ms=row["latency_ms"])
    items = [example(0, "dev", "开发样例，指定约一秒前开始亮的卡片。", call, actions, labels, atlas)]
    totals, picks = summary(items)
    return dict(mock=True, items=items, images=atlas.images, totals=totals, picks=picks, source=digest(MOCK))

def build_page(data):
    from .clock_replay_view import HTML
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    raw = raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    assert HTML.count("__CLOCK_DATA__") == 1
    return HTML.replace("__CLOCK_DATA__", raw).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--public", action="store_true")
    mode.add_argument("--mock", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    dest = args.output or (DEFAULT.with_name("clock-mock.html") if args.mock else DEFAULT)
    if args.mock and dest.resolve() == DEFAULT.resolve():
        parser.error("Mock playback cannot be exported to the real study path")
    if not __debug__:
        raise RuntimeError("Enable validation assertions")
    data = build_mock() if args.mock else build_public()
    document = build_page(data)
    if args.verify_only:
        if dest.read_bytes() != document:
            raise ValueError("The page differs from the replay of the public evidence")
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as output:
            output.write(document)
    print("Mock" if args.mock else "T1", "paired hits", data["totals"], "examples", data["picks"])
    print("Bytes", len(document), "SHA-256", digest(dest))


if __name__ == "__main__":
    main()
