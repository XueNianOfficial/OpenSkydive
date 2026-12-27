"""Regenerate the synthetic interrupted-target study with a visual status bit."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from . import source_status_scene as scene
from .source_memory import HISTORY, MAX_AGE, MAX_GAP, Hit
from .source_scene import BANK_SHA, CONTROL
from .source_status_report import ARMS, READERS, summarize
from .source_study import DEADLINE, LAG, check, encode, infer


def inspect_newer(events, row, proposal, deadline):
    """Inspect only deliveries after the first proposal through the dispatch tick.

    A repeated fast packet never supplies a second source. Even one
    inconsistent, missing or ambiguous newer reading dominates agreement.
    No scene state, command outcome or future delivery is an input.
    """
    hit = Hit(proposal.target, proposal.x, proposal.y)
    # Packet identity is observable. A simulator's replay bit is not needed.
    # Ignore identical repeats, including a packet already seen before lock.
    seen = {(e.frame.source, e.frame.channel): e.frame for e in events[: row + 1]}
    votes = set()
    for i in range(row + 1, len(events)):
        event = events[i]
        if event.at > deadline:
            break
        f = event.frame
        if f.source <= proposal.source:
            continue
        # Check identity before the time filter. Otherwise a replay could
        # hide a changed payload by moving its capture time back to the lock.
        key = (f.source, f.channel)
        if key in seen:
            if f != seen[key]:
                return "conflict"
            continue
        seen[key] = f
        if f.start <= proposal.start:
            continue
        if f.unique(hit.target) != hit:
            return "conflict"
        votes.add(f.source)
    return "agree" if votes else "missing"


def lock(events, outputs, start, stop, inspect=False):
    """Select chronologically, independently of scoring. Never replace a miss."""
    candidates = [(i, p) for i, p in outputs if start <= events[i].at < stop]
    if not candidates:
        return None
    i, p = candidates[0]
    now = events[i].at
    followup = None
    if now + LAG >= stop:
        followup = "preempt"
    elif inspect:
        followup = inspect_newer(events, i, p, now + LAG)
    return now, p, len(candidates), followup


def score(case, name, slot, pick, arm):
    """Use truth only for the selected observation and its virtual dispatch."""
    if pick is None:
        return {"first": "none", "dispatch": "none", "count": 0, "timely": False}
    timing = case.timing
    start = timing.commands[4 + slot].at
    goal = timing.restored[slot]
    now, p, count, followup = pick
    sent = now + LAG

    def correct(at):
        _, live = scene.world(case, name, at)
        return p.target == goal and live.get(goal) == (p.x, p.y)

    cancel = followup == "preempt"
    if arm in ("veto", "require"):
        cancel |= followup == "conflict" or (arm == "require" and followup == "missing")
    dispatch = "cancel" if cancel else ("right" if correct(sent) else "wrong")
    return {
        "count": count,
        "hit": (p.target, p.x, p.y),
        "source": p.source,
        "capture_ms": p.start - start,
        "pre_command": p.start < start,
        "source_right": correct(p.start),
        "wrong_binding": p.target != goal,
        "first": "right" if correct(now) else "wrong",
        "first_ms": now - start,
        "followup": followup,
        "dispatch": dispatch,
        "dispatch_ms": None if cancel else sent - start,
        "timely": dispatch == "right" and sent - start < DEADLINE,
    }


def decide(timing, observations, plan):
    """Return all-stream fingerprints and locked picks without access to labels.

    Only the command queue and the visible callback sequence enter infer().
    Source numbering is shared across channels, transports and arms.
    """
    raw = scene.deliver(timing, observations, plan, False)
    marked = scene.deliver(timing, observations, plan, True)
    streams = {}
    picks = [{}, {}]
    bounds = [timing.commands[4].at, timing.commands[5].at, timing.end]
    for arm, policy in READERS.items():
        events = raw if arm == "sham" else marked
        decisions = infer(timing.commands, events, policy)
        timeline = [
            (events[i].at, p.target, p.x, p.y, p.source, p.start) for i, p in decisions
        ]
        streams[arm] = sha256(encode(timeline)).hexdigest()
        for slot in (0, 1):
            picks[slot][arm] = lock(
                events, decisions, bounds[slot], bounds[slot + 1], arm == "status"
            )
    return streams, picks


def run_episode(case, name, observations, lost, link, plan):
    streams, picks = decide(case.timing, observations, plan)
    windows = []
    for slot, choices in enumerate(picks):
        windows.append(
            {
                arm: score(
                    case, name, slot, choices[arm if arm in READERS else "status"], arm
                )
                for arm in ARMS
            }
        )
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "loss": lost,
        "link": link,
        "scene": name,
        "streams": streams,
        "windows": windows,
    }


def hit_list(hits):
    return [(h.target, h.x, h.y) for h in hits]


def run_case(case):
    """Factor shared clocks, rasters, hit lists and arrival plans out of rows."""
    t = case.timing
    rasters, sources = {}, {}
    plans = {(n, link): scene.schedule(t, n, link) for n, link in scene.PLANS}
    episodes = {}
    for name in scene.SCENES:
        observations = scene.frames(case, name)
        sources[name] = [record.digest for record in observations]
        for reading in observations:
            if reading.digest not in rasters:
                rasters[reading.digest] = {
                    "fast": hit_list(reading.fast),
                    "marked": hit_list(reading.marked),
                    "slow": hit_list(reading.slow),
                }
        if name == CONTROL and sources[name] != sources["steady"]:
            raise ValueError("twin pixels differ from stable")
        for (n, link), plan in plans.items():
            ep = run_episode(case, name, observations, n, link, plan)
            if (
                name == CONTROL
                and ep["streams"] != episodes["steady", n, link]["streams"]
            ):
                raise ValueError("identical pixels yielded different decisions")
            if link in ("replay", "both"):
                control = episodes[name, n, "normal" if link == "replay" else "delay"]
                if any(ep[k] != control[k] for k in ("streams", "windows")):
                    raise ValueError("replay changed the recorded choices")
            episodes[name, n, link] = ep
    return {
        "split": case.layout.split,
        "index": case.layout.index,
        "seed": case.layout.seed,
        "centers": case.layout.centers,
        "end": t.end,
        "captures": t.captures,
        "commands": [(c.at, c.op, c.target) for c in t.commands],
        "restored": t.restored,
        "effects": case.effects,
        "plans": {f"{n}/{link}": rows for (n, link), rows in plans.items()},
        "rasters": rasters,
        "sources": sources,
    }, list(episodes.values())


def run():
    design, episodes = [], []
    for case in scene.design():
        description, traces = run_case(case)
        design.append(description)
        episodes.extend(traces)
    return {
        "format": "openskydive.flow.source_status.v1",
        "bank_sha256": BANK_SHA,
        "limits_ms": {
            "history": HISTORY,
            "age": MAX_AGE,
            "gap": MAX_GAP,
            "dispatch": LAG,
            "deadline": DEADLINE,
            "marker": scene.MARKER_MS,
        },
        "arms": ARMS,
        "design": design,
        "episodes": episodes,
        "summary": summarize(episodes),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    paths = cli.add_mutually_exclusive_group(required=True)
    paths.add_argument("--output", type=Path)
    paths.add_argument("--verify", type=Path)
    args = cli.parse_args()
    report = run()
    data = encode(report)
    if args.output:
        with args.output.open("xb") as out:
            out.write(gzip.compress(data, compresslevel=6, mtime=0))
    check(args.verify or args.output, data)
    print("Uncompressed SHA-256", sha256(data).hexdigest())
    for name in ("gates", "passed"):
        print(json.dumps(report["summary"][name], indent=2))


if __name__ == "__main__":
    main()
