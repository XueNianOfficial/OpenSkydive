"""Inspect a saved batch-one trace without invoking the network or any OS actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.stream_policy_report import check, read, sha


def inspect(path, episode, verify=True):
    if verify:
        meta = read(path.with_suffix(".json"))
        check(meta["trace"] == path.name and meta["trace_sha256"] == sha(path), "trace hash")
    with np.load(path, allow_pickle=False) as f:
        which = np.flatnonzero(f["episode"] == episode)
        if not len(which):
            raise ValueError("episode index not in this trace")
        # Read each compressed member once, including the original uint8 RGB.
        arrays = {key: f[key][which] for key in f.files
                  if key not in ("actions", "phases", "episode_success", "episode_outcome")}
        success = bool(f["episode_success"][episode])
        outcome = str(f["episode_outcome"][episode])
        actions, phases = f["actions"].tolist(), f["phases"].tolist()
    return arrays, actions, phases, success, outcome


def frames(path, episode, full=False):
    x, actions, phases, success, outcome = inspect(path, episode)
    for i in range(len(x["tick"])):
        ms = dict(zip(phases, (x["timings_ns"][i] * 1e-6).round(6).tolist(), strict=True))
        a, z = int(x["action"][i]), int(x["target"][i])
        check(a == x["out_action"][i].argmax() and z == x["out_target"][i].argmax(), "raw mismatch")
        yield dict(episode=episode, tick=i, task=str(x["task"][i]), dt_ms=int(x["dt_ms"][i]),
                   instruction=str(x["text"][i]), prior=actions[x["prev_action"][i]],
                   action=actions[a], target_xy=[z % 12, z // 12] if actions[a] == "move" else None,
                   action_logits=x["out_action"][i].tolist(), ms=ms, episode_success=success,
                   episode_outcome=outcome, **({k: v[i].tolist() for k, v in x.items()
                   if k.startswith("out_") and k != "out_action"} if full else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--full", action="store_true", help="show spatial and auxiliary logits too")
    args = parser.parse_args()
    for row in frames(args.trace, args.episode, args.full):
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
