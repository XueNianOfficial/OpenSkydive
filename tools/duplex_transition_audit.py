"""CPU-only audit of Stage 15 transition-label provenance. Uses no native UI or GPU.

Run on Windows with the project venv from the worktree root:
    python tools/duplex_transition_audit.py

The two project pair generators are exercised on a *synthetic oracle fixture*.
The after-only lookup is a shortcut probe, NOT the learned visual verifier.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from openskydive.duplex import (ACTIONS, FOREGROUND_APPS, STATES, TARGET_INDEX,
                                TARGETS, VERDICTS)
from openskydive.duplex.desktop_env import _build_transition_pairs
from openskydive.duplex.train import _unpack_transitions
from openskydive.duplex.model import TemporalTracker, SUMMARY_DIM


def fixture(seed, count, n):
    """Synthetic, balanced valid desktop state labels; never opens/captures a window."""
    g = np.random.default_rng(seed)
    fg = np.arange(n) % len(FOREGROUND_APPS)
    fg = g.permutation(fg)
    st = g.choice(4, n, p=(.6, .15, .1, .15))
    st[fg == 0] = STATES.index("unfocused")
    vis = np.zeros((n, len(TARGETS)), bool)
    vis[:, :8] = g.random((n, 8)) > .5
    vis[:, TARGET_INDEX["modal_dismiss"]] = st == STATES.index("modal")
    for name in ("toggle_sync", "toggle_notify", "toggle_turbo"):
        vis[:, TARGET_INDEX[name]] = fg == FOREGROUND_APPS.index("settings")
    vis[:, TARGET_INDEX["slider_knob"]] = fg == FOREGROUND_APPS.index("calc")
    corpus = _build_transition_pairs(vis, st, fg, count, seed)
    rows = _unpack_transitions(corpus, n, torch.from_numpy(fg), torch.from_numpy(st),
                               torch.from_numpy(vis), seed + 1)
    rows = list(zip(*(rows[k].tolist() for k in ("before_idx", "after_idx", "action_idx", "target_idx", "verdict_idx"))))
    return fg, st, vis, rows


def features(data, row):
    # NO previous frame, frame difference, command payload or receipt.
    _, a, act, target, _ = row
    fg, st, vis = data[:3]
    return int(st[a]), int(fg[a]), act, target, bool(vis[a, target])


def hidden_history_probe():
    """Use the actual GRU class with fixed random weights. Structural only; no learned accuracy."""
    torch.manual_seed(107)
    tracker = TemporalTracker().cpu().eval()
    n, steps = 128, 8
    features = torch.randn(steps, n, SUMMARY_DIM)
    fg = torch.randn(steps, n, len(FOREGROUND_APPS)).softmax(-1)
    st = torch.randn(steps, n, len(STATES)).softmax(-1)

    def last(start, end):
        h = None
        for i in range(start, end):
            h = tracker(features[i], fg[i], st[i], h)
        return h

    out = {}
    with torch.inference_mode():
        for length in (2, 4, 8):
            short, long = last(length-2, length), last(0, length)
            rms = (short - long).square().mean(-1).sqrt()
            out[str(length)] = {
                "mean_hidden_element_rms": float(rms.mean()),
                "state_head_disagreements": int((tracker.state_refine(short).argmax(-1) !=
                                                   tracker.state_refine(long).argmax(-1)).sum()),
                "total_synthetic_sequences": n,
            }
    return {"kind": "random-weight structural sanity check, NOT a trained accuracy result", "results": out}


def run():
    torch.set_num_threads(1)
    tr = fixture(107, 24000, 640)
    va = fixture(611, 4000, 140)
    h = defaultdict(Counter)
    for row in tr[3]:
        h[features(tr, row)][row[-1]] += 1
    majority = {k: c.most_common(1)[0][0] for k, c in h.items()}
    prior = Counter(x[-1] for x in tr[3]).most_common(1)[0][0]

    def summarize(rows):
        stats = defaultdict(Counter)
        fails = Counter()
        for r in rows:
            b, a, act, ti, y = r
            pred = majority.get(features(va, r), prior)
            c = stats[ACTIONS[act]]
            c["rows"] += 1
            c["correct"] += int(pred == y)
            c["nonaccept_labels"] += int(y != 0)
            c["false_accept_vs_generated_labels"] += int(pred == 0 and y != 0)
            if y == 0:
                if STATES[va[1][b]] == "modal" and ACTIONS[act] != "cancel_modal":
                    fails["accept_with_blocking_modal_before"] += 1
                if int(va[1][a]) == STATES.index("saved") and TARGETS[ti] == "notepad_editor" and FOREGROUND_APPS[va[0][a]] != "notepad":
                    fails["accept_notepad_editor_but_other_app_saved"] += 1
            if b == a and y == 0:
                fails["accept_unchanged_frame"] += 1
        return {"n": len(rows),
                "accuracy_after_only_vs_generated_labels": sum(c["correct"] for c in stats.values()) / len(rows),
                "by_action": dict(stats), "label_sanity_counts": fails}

    # Hold FG/state/target presence constant while varying the required effect:
    # toggled vs unchanged; matching drag value vs unchanged/wrong; clean save vs
    # truncated; modal dismissed vs delayed. Each pair has one success, one failure.
    # Delayed modal from a modal before is re-observable in modal after, unlike
    # toggle/drag/text, whose exact values are absent from shortcut features.
    cases = {}
    specs = [("toggle", "settings", "ready", "click", "toggle_sync"),
             ("drag", "calc", "ready", "drag", "slider_knob"),
             ("truncated_text", "notepad", "saved", "type", "notepad_editor")]
    for label, app, state, action, target in specs:
        k = (STATES.index(state), FOREGROUND_APPS.index(app), ACTIONS.index(action), TARGET_INDEX[target],
             target != "notepad_editor")
        p = majority.get(k, prior)
        cases[label] = {"key_seen_in_train": k in majority, "shortcut_prediction_on_both": VERDICTS[p],
                        "distinct_ground_truth": ["accept", "retry"],
                        "false_accept_on_failed_case": p == VERDICTS.index("accept")}
    return {"scope": "synthetic CPU fixtures; labels from actual project functions; no checkpoint, desktop or action trace",
            "provenance": {"train_frames_fixture": 640, "val_frames_fixture": 140,
                           "train_corpus_combinatorial": 24000, "train_supplement": len(tr[3]) - 24000,
                           "val_corpus_combinatorial": 4000, "val_supplement": len(va[3]) - 4000,
                           "observed_causal_transitions": 0},
            "source_symbols": ["desktop_env._capture_split (staged reset images / construct transition pairs)",
                               "desktop_env._build_transition_pairs (paired combinatorial labels)",
                               "train._unpack_transitions (additional pair augmentation in train and validation)",
                               "train.train_vision_stage nested _assemble_tv_features (GRU reset at each before)",
                               "model.DuplexVision.judge (kind/target, no requested scalar or text payload)",
                               "runtime.DuplexPipeline._dispatch_and_verify_one (accepted input and verification trace)",
                               "desktop_env.RealDesktopEvaluator.snapshot (external oracle only)"],
            "recommended_causal_record": {
                "split_key": ["run_id", "layout_family", "font_family", "seed_family"],
                "group_constraint": "No near-duplicate source episode, layout or paraphrased duplicate crosses train/holdout; preserve episode order; paired ablations reuse identical seeds.",
                "input": ["owned-window frame id", "capture_start", "capture_end", "prediction_source_seq", "prediction_source_start", "command epoch", "kind/target", "expected effect/payload for synthetic task only"],
                "actuation": ["issued_at", "accepted_at", "accepted count", "release-only/noop flag", "driver return time", "interruption/safety-block"],
                "outcome": ["post-frame ids captured strictly after dispatch return", "fresh encoded frame id", "app-owned event id", "separate before/after app oracle", "success, delayed, ignored, wrong-target, partial input or unknown/censored"],
                "policy_separation": "Use app-owned plain test data only. No desktop screenshots, unrelated text or oracle labels in runtime input. Paused/blocked actions are not success or clean retry labels.",
                "validation": "Separate native observed labels from mixup and paired-reset receipts. Report strict false-accept per event, false retry, count per action and per verdict, plus conditional receipt exact-payload failures; compare reset-2 vs full episode/skip-cache context on real heldout labels."
            },
            "temporal_horizon_probe": hidden_history_probe(),
            "val_all": summarize(va[3]), "val_corpus_combinatorial": summarize(va[3][:4000]),
            "val_supplement_only": summarize(va[3][4000:]), "effect_alias_probes": cases}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
