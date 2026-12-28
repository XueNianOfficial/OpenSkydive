"""End-to-end scoring contracts using tiny in-memory and temporary synthetic fixtures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.desktop_eval_audit import Isolation, inspect, provenance
from tools.desktop_eval_data import UNIT, action_reference
from tools.desktop_eval_metrics import Cluster
from tools.desktop_eval_protocol import (
    AGENT, CLASSES, GRID, KEYS, SHAPE, SPLITS, VIDEO, sha, write,
)
from tools.desktop_eval_score import score_kind


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def temporary():
    return TemporaryDirectory(prefix="test_desktop_eval_", dir=Path(__file__).resolve().parent)


def build_agent(root):
    folder = root / "processed/agentnet"
    (folder / "chunks").mkdir(parents=True)
    (root / "data-reports").mkdir()
    data, chunks, parts, images = [], [], {s: [] for s in SPLITS}, []
    click = dict(action="click", xy=[.25, .25], xy_valid=True)
    for j, split in enumerate(SPLITS):
        for source in range(4):
            tid = digest(f"{split} synthetic {source}")
            for step in range(3):
                event = dict(click) if step < 2 else dict(action="stop", xy=[0., 0.], xy_valid=False)
                row = dict(id=digest(f"{tid}:{step}"), trajectory=tid, step=step, os="Windows",
                           apps=["other"], instruction=f"demo {j}/{source}", instruction_valid=True,
                           box=[0, 0, 384, 224], source_size=[384, 224], history=[click] * step, **event)
                chunks.append(dict(_task=tid, _original_task=tid, **row))
                row.update(group=tid, split=split, previous_index=len(data) - 1 if step else -1)
                parts[split].append(dict(index=len(data), **row))
                data.append(row)
                images.append(np.full(SHAPE, 10 + 30*j + source, np.uint8))
    np.save(folder / "frames.npy", np.array(images), allow_pickle=False)
    file_table = {**parts, "rows": data, "chunks/rows": chunks}
    for name, records in file_table.items():
        (folder / (name + ".jsonl")).write_text(
            "".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    (folder / "frame-hashes.txt").write_text("".join(
        hashlib.sha256(memoryview(x)).hexdigest() + "\n" for x in images), encoding="ascii")
    dh = root / "data-reports/agentnet-dhash128.txt"
    dh.write_text(("0" * 32 + "\n") * len(data), encoding="ascii")
    write(root / "data-reports/components.json", {"dhash128_sha256": {"agentnet": sha(dh)}})
    return {p.name: sha(p) for p in folder.iterdir() if p.is_file()}


def save_predictions(root, kind, ref):
    files = {}
    idx = ref["index"]
    n = len(idx)
    out = dict(index=idx)
    if kind == "agentnet":
        for m in AGENT:
            out[m + "/logits"] = np.tile(np.eye(len(CLASSES))[:1], (n, 1))
            out[m + "/cell"] = np.full(n, 48 * 7 + 12)
            out[m + "/point"] = np.full((n, 2), .25, np.float32)
            out[m + "/offset"] = np.full((n, 2), -.5, np.float32)
    else:
        for m in VIDEO:
            out[m + "/change"] = ref["target_sum"] / UNIT
    np.savez(root / f"{kind}-reference.npz", **ref)
    for key in KEYS:
        name = f"{key}-{kind}.npz"
        np.savez(root / name, **out)
        files[name] = sha(root / name)
    with patch("tools.desktop_eval_score.Cluster",
               side_effect=lambda k, ids: Cluster(k, ids, draws=24)):
        return score_kind(root, kind, {"files": files})


class SyntheticSuite(unittest.TestCase):
    def test_audit_to_agent_score(self):
        with temporary() as temp:
            root = Path(temp)
            checks = build_agent(root)
            data, audit = inspect(root, "agentnet", Isolation(), {}, provenance(root), checks)
            self.assertEqual(audit["rows"], 36)
            ref = action_reference(data["test"], data["train"], "excluded")
            ref["prefix_collision"] = np.zeros(12, bool)
            result = save_predictions(root, "agentnet", ref)
            self.assertEqual(len(result["by_run"]), 12)
            self.assertEqual(result["groups"], 4)
            detail = result["by_run"][KEYS[0]]
            self.assertEqual(detail["full"]["all"]["eligible"], 8)
            self.assertEqual(detail["stale"]["all"]["n"], 8)
            self.assertEqual(detail["full"]["all"]["joint05"], 1.)
            for k, vals in result["paired"].items():
                if k.endswith("-plain") or k.endswith("-mixed"):
                    self.assertEqual(vals["accuracy"]["lower"], 0.)
            json.dumps(result, allow_nan=False)

    def test_video_score(self):
        with temporary() as temp:
            ref = dict(index=np.arange(8), group=np.repeat([0, 1], 4),
                       source=np.repeat([0, 1, 2, 3], 2), app=np.array(["excel"] * 8),
                       target_sum=np.full((8, *GRID), UNIT // 3, np.int32),
                       last_sum=np.zeros((8, *GRID), np.int32),
                       past_ms=np.full(8, 300.), future_ms=np.full(8, 800.),
                       train_mean=np.zeros(GRID), smaller_train_mean=np.zeros(GRID))
            result = save_predictions(Path(temp), "video", ref)
            self.assertEqual(result["groups"], 2)
            self.assertEqual(result["sources"], 4)
            raw = result["by_run"][KEYS[0]]["full"]
            self.assertEqual(raw["all"]["active_mae"], 0)
            self.assertAlmostEqual(result["baselines"]["zero"]["all"]["mae"], 1/3)
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
