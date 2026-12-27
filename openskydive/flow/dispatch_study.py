"""Regenerate paired decisions from RGB, then score at the actual virtual tick."""

import argparse
import gzip
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from . import dispatch_design
from .dispatch_design import ARMS, holdout
from .dispatch_report import summarize
from .instant_veto import arrivals, world
from .instant_veto_design import SCENES, design
from .pending_action import replay
from .source_memory import Hit
from .source_scene import read, render
from .source_status_scene import enabled
from .source_study import DEADLINE, check, encode
from .tile_reader import StripeReader

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "research/flow/instant_veto.json.gz"
PRIOR_SHA = "7e63ab26ac0844dfe57689126306f723b3781a11a7cbcf8473d5153a497fc2d7"
PROTOCOL = "28944cdf85b16036203ed4facd44d0d915e819a5"
PINS = {
    ROOT
    / "research/FLOW_DISPATCH_PROTOCOL.md": "bf7136130cca74b88132765d07fe7ffff2859faf29dfc693b24a8478a65ba77a",
    Path(
        dispatch_design.__file__
    ): "fa931835abbadb415d5723fc70469bad3a961cd96d2c964148647112c8b0e67b",
}


def verify_plan():
    for path, pin in PINS.items():
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError("changed protocol or generator")
    data = gzip.decompress(PRIOR.read_bytes())
    if sha256(data).hexdigest() != PRIOR_SHA:
        raise ValueError("changed prior data")
    previous = json.loads(data)
    plans = {
        (d["layout"]["split"], d["layout"]["index"]): d for d in previous["design"]
    }
    trials = {
        (e["cadence"], e["index"], e["scene"], e["loss"]): e["windows"]
        for e in previous["episodes"]
    }
    return plans, trials


def coords(hit):
    return None if hit is None else [hit.target, hit.x, hit.y]


def observe(case, scene, plan):
    """Run the incremental reader on every source and check the full reference."""
    reader = StripeReader()
    rendered, samples = {}, []
    images = plan["images"][scene] = []
    for t, _, _ in case.timing.captures:
        tiles, _ = world(case, scene, t)
        if tiles not in rendered:
            rgb = render(tiles)
            digest = sha256(rgb).hexdigest()
            reference = enabled(rgb, read(rgb, "fast"))
            slow = read(rgb, "slow")
            rendered[tiles] = rgb, digest, reference, slow
            plan["readings"][digest] = [
                [coords(h) for h in hits] for hits in (reference, slow)
            ]
        rgb, digest, reference, slow = rendered[tiles]
        fast = tuple(Hit(h.target, h.x, h.y) for h in reader.read(rgb))
        if fast != reference:
            raise ValueError("fast port disagrees with same-source full read")
        images.append(digest)
        samples.append((digest, fast, slow))
    return samples


def score(case, scene, slot, events, picks):
    """Score only terminal outputs, never call a reader with the answer."""
    t = case.timing
    start = t.commands[slot + 4].at
    stop = t.end if slot else t.commands[5].at
    goal = t.restored[slot]

    def right(hit, at):
        _, live = world(case, scene, at)
        return hit.target == goal and (hit.x, hit.y) == live.get(goal)

    ref = picks["lock8"]
    initial = None
    if ref.first is not None:
        p = ref.proposal
        first = ref.first.at
        index = next(
            j
            for j, e in enumerate(events)
            if e.at == first and e.frame == ref.first.frame
        )
        initial = {
            "row": index,
            "source": p.source,
            "capture_ms": p.start - start,
            "first_ms": first - start,
            "hit": coords(p),
            "first": "right" if right(p, first) else "wrong",
            "source_right": right(p, p.start),
        }
    arms = {}
    for arm, pick in picks.items():
        if pick.origin != start or (pick.first, pick.proposal) != (
            ref.first,
            ref.proposal,
        ):
            raise ValueError("inconsistent first eligible observation")
        outcome = pick.kind
        when = None if pick.due is None else pick.due - start
        dispatched = None
        if pick.kind == "issue":
            outcome = "right" if right(pick.hit, pick.due) else "wrong"
            dispatched = when
        obs = pick.selected
        arms[arm] = {
            "outcome": outcome,
            "scheduled_ms": when,
            "dispatch_ms": dispatched,
            "timely": outcome == "right" and when < DEADLINE,
            "source": None if obs is None else obs.frame.source,
            "arrival_ms": None if obs is None else obs.at - start,
            "capture_ms": None if obs is None else obs.frame.start - start,
            "hit": coords(pick.hit),
        }
    return {"initial": initial, "arms": arms, "pop": start, "stop": stop, "goal": goal}


def compare_prior(row, old):
    ref = row["arms"]["lock8"]
    expected = {
        k: v
        for k, v in old.items()
        if k not in ("instant", "veto", "followup", "scheduled_ms")
    }
    if old["first"] == "none":
        expected = None
    if (
        encode(row["initial"]) != encode(expected)
        or ref["outcome"] != old["instant"]
        or ref["scheduled_ms"] != old.get("scheduled_ms")
    ):
        raise ValueError("different archived observation or outcome")


def run_case(case, split, plan, previous):
    timing = case.timing
    cadence, index = case.layout.split, case.layout.index
    steady = {}
    for scene in SCENES:
        samples = observe(case, scene, plan)
        for loss in (0, 1):
            events = arrivals(timing, samples, loss)
            actions = {
                arm: replay(timing.commands, events, timing.end, arm) for arm in ARMS
            }
            if scene == "steady":
                steady[loss] = samples, actions
            if scene == "twin" and steady[loss] != (samples, actions):
                raise ValueError("identical visible observations changed policy")
            if any(len(item) != 2 for item in actions.values()):
                raise ValueError("missing or extra terminal outcome")
            if split == "old":
                old = previous.pop((cadence, index, scene, loss))
            for slot in (0, 1):
                picks = {arm: a[slot] for arm, a in actions.items()}
                result = score(case, scene, slot, events, picks)
                if split == "old":
                    compare_prior(result, old[slot])
                yield {
                    "split": split,
                    "cadence": cadence,
                    "index": index,
                    "scene": scene,
                    "loss": loss,
                    "slot": slot,
                    **result,
                }


def run():
    inputs, previous = verify_plan()
    plans, windows = [], []
    for split, generator in (("old", design), ("new", holdout)):
        for case in generator():
            plan = {**asdict(case), "images": {}, "readings": {}}
            windows.extend(run_case(case, split, plan, previous))
            if split == "old":
                old = inputs.pop((case.layout.split, case.layout.index))
                if encode(plan) != encode(old):
                    raise ValueError("different old clocks, geometry or pixels")
            plans.append({"split": split, **plan})
    if inputs or previous:
        raise ValueError("unconsumed archived observations")
    return {
        "format": "openskydive.flow.dispatch.v1",
        "protocol": PROTOCOL,
        "prior": PRIOR_SHA,
        "deadline_ms": DEADLINE,
        "design": plans,
        "windows": windows,
        "summary": summarize(windows),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = cli.parse_args()
    record = run()
    raw = encode(record)
    if args.output:
        with args.output.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=6, mtime=0))
    check(args.verify or args.output, raw)
    print("Uncompressed SHA-256", sha256(raw).hexdigest())
    print("Windows", len(record["windows"]))
    print("Held-out primary results", record["summary"]["passed"])


if __name__ == "__main__":
    main()
