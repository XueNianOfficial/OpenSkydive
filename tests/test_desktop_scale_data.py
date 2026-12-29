"""Synthetic frame matrices contain unapproved sentinel slots between selected trajectories."""

import hashlib
import json
import numpy as np
import pytest

from openskydive.desktop_data.actions import Action
from openskydive.desktop_data.common import SHAPE, box_for, digest, file_digest
from openskydive.desktop_scale import data
from openskydive.desktop_scale.data import Partition, Isolation
from openskydive.desktop_scale.protocol import PINS
from openskydive.desktop_scale.schedule import schedule, cycles, order_digest


def fabricate(root, monkeypatch, name, split="train", *, sources=2, length=None, edit=None):
    """Only generated color fields and toy action names. Every matrix has nonlocal row numbers."""
    folder = data.directory(root, name) / "processed" / ("video" if name == "video" else "agentnet")
    folder.mkdir(parents=True, exist_ok=True)
    rows, images = [], []
    base = {"v1": 10, "v2": 60, "video": 110}[name] + (0 if split == "train" else 120)
    for source_index in range(sources):
        tag = f"{name}-{split}-{source_index}"
        source = digest("source-" + tag)
        group = digest("group-" + tag)
        images.append(np.full(SHAPE, 255, dtype=np.uint8))  # Absent from the approved sidecar.
        steps = [0, 1, 3] if name == "v1" else list(range(length or 5))
        for step in steps:
            index = len(images)
            size = [288, 224] if name == "v1" and step == 1 else [384, 224]
            box = box_for(*size)
            x, y, w, h = box
            rgb = np.zeros(SHAPE, dtype=np.uint8)
            rgb[y:y+h, x:x+w] = (base, index, step)
            images.append(rgb)
            row = dict(index=index, step=step, id=digest(f"{source}:{step}"), group=group,
                       split=split, box=list(box), source_size=size,
                       previous_index=index-1 if step and (name != "v1" or step != 3) else -1)
            if name == "video":
                row.update(video=source, app="ignored", pts_s=1 + (step * step) / 16, sample_s=step)
            else:
                def click(k):
                    return Action("click", ((.125 + (k % 5) / 8) if name == "v2" else .25, .75))

                history = [click(k).canvas(box) for k in range(step)]
                if name == "v1" and step == 3:
                    history[-1] = Action().canvas(box)
                action = Action("stop") if step == steps[-1] else click(step)
                row.update(trajectory=source, os="Windows" if name == "v1" else "Ubuntu", apps=["ignored"],
                           instruction="Choose the icon " + tag, instruction_valid=True,
                           history=history[-32:], **action.canvas(box))
                if name == "v2":
                    row["time_valid"] = False
            rows.append(row)
    if edit is not None:
        edit(rows)
    manifest = folder / (split + ".jsonl")
    hashes = folder / "frame-hashes.txt"
    manifest.write_bytes(b"".join((json.dumps(x) + "\n").encode() for x in rows))
    hashes.write_bytes(b"".join(hashlib.sha256(memoryview(x)).hexdigest().encode() + b"\n" for x in images))
    np.save(folder / "frames.npy", np.array(images), allow_pickle=False)
    monkeypatch.setitem(PINS[name], split, file_digest(manifest))
    monkeypatch.setitem(PINS[name], "rgb", file_digest(hashes))
    return folder, len(rows)


class Guard:
    """The test fails on slices, negative indices, unapproved rows or whole-array conversion."""

    def __init__(self, matrix, permitted):
        self.matrix = matrix
        self.permitted = set(permitted)
        self.reads = []

    def __getitem__(self, rows):
        assert isinstance(rows, np.ndarray)
        assert rows.ndim == 1 and set(rows) <= self.permitted
        self.reads.extend(rows.tolist())
        return self.matrix[rows]


def test_local_indices_gaps_unknown_and_pixel_binding(tmp_path, monkeypatch):
    folder, n = fabricate(tmp_path, monkeypatch, "v1")
    part = Partition(tmp_path, "v1", "train", n, Isolation())
    assert part.indices.tolist() == [1, 2, 3, 5, 6, 7]
    guard = Guard(part._frames, part.indices)
    part._frames = guard
    x = part.observe([3, 1, 2])
    assert guard.reads == [1, 5, 2, 3]
    assert set(x) == {"rgb", "prev_rgb", "history", "tokens", "prev_valid", "dt_ms"}
    assert x["dt_ms"].tolist() == [0, 0, 0]
    assert x["prev_valid"].tolist() == [False, True, False]
    assert x["prev_rgb"][2].sum() == 0 and not x["history"][2, -1].any()
    assert x["history"][1, -1, 1] == pytest.approx((48 + 288 * .25) / 384)
    y = part.labels([0, 1, 2])
    assert y["next_valid"].tolist() == [True, False, False]
    assert guard.reads[-1] == 2 and part.io["frames"] == 5
    for bad in ([-1], [n], [1.5], [True]):
        with pytest.raises(IndexError):
            part.observe(bad)
    matrix = np.load(folder / "frames.npy", mmap_mode="r+", allow_pickle=False)
    matrix[0] = 0  # Unselected sentinel remains unread.
    matrix[2] = 0
    matrix.flush()
    part.observe([0])
    with pytest.raises(ValueError, match="RGB"):
        part.observe([1])
    with pytest.raises(ValueError, match="RGB"):
        part.labels([0])


def test_v2_strict_suffix_and_real_video_intervals(tmp_path, monkeypatch):
    _, n = fabricate(tmp_path, monkeypatch, "v2", sources=1, length=35)
    p = Partition(tmp_path, "v2", "train", n, Isolation())
    assert p.history.shape == (35, 8, 4) and not p.history[0].any()
    assert (p.history[-1, :, 0] == 1).all()
    np.testing.assert_allclose(p.history[-1, :, 1:3], p.xy[26:34])
    assert p.prev.tolist() == list(range(-1, 34))
    _, v = fabricate(tmp_path, monkeypatch, "video")
    video = Partition(tmp_path, "video", "train", v, Isolation())
    assert video.eligible.tolist() == [1, 2, 3, 6, 7, 8]
    x, y = video.observe([1, 2]), video.labels([1, 2])
    np.testing.assert_array_equal(x["dt_ms"], [62.5, 187.5])
    assert not x["tokens"].any() and not x["history"].any()
    assert not y["point"].any() and y["next_valid"].all() and (y["action"] == -100).all()


@pytest.mark.parametrize("edit", [
    lambda rows: rows[1].update(previous_index=-1),
    lambda rows: rows[0].update(index=-1),
    lambda rows: rows[1].update(step=0),
    lambda rows: rows[1].update(future=1),
    lambda rows: rows[0].update(split="dev"),
    lambda rows: rows[1].update(time_valid=True),
    lambda rows: rows[1]["history"][0].update(action="scroll"),
    lambda rows: rows[1]["history"][0].update(past_text="not allowed"),
    lambda rows: rows[-1].update(**Action("type").canvas((0, 0, 384, 224))),
    lambda rows: rows[0].update(**Action("stop").canvas((0, 0, 384, 224))),
])
def test_malformed_metadata(tmp_path, monkeypatch, edit):
    _, n = fabricate(tmp_path, monkeypatch, "v2", sources=1, edit=edit)
    with pytest.raises(ValueError):
        Partition(tmp_path, "v2", "train", n, Isolation())


def test_denied_partition_and_manifest_fail_before_matrix(tmp_path, monkeypatch):
    folder, n = fabricate(tmp_path, monkeypatch, "v1")
    (folder / "train.jsonl").write_bytes(b"{}\n")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("matrix accessed"))
    for name, split in (("v1", "test"), ("v2", "../dev"), ("anything", "train"), ("v1", "train")):
        with pytest.raises(ValueError):
            Partition(tmp_path, name, split, n, Isolation())


@pytest.mark.parametrize("field", range(4))
def test_no_reuse_of_identifiers_across_splits_or_releases(field):
    claims = Isolation()
    values = ["source", "component", "Look HERE!", "rgb"]
    claims.add("v1", *values)
    other = ["another source", "another component", "Other", "different"]
    other[field] = "look_here" if field == 2 else values[field]
    with pytest.raises(ValueError):
        claims.add("v2", *other)
    with pytest.raises(ValueError):
        Isolation(claims.witnesses().astype("U64")).add("v1", *other)


def test_cycle_boundaries_and_global_release_namespace(tmp_path, monkeypatch):
    for n, b in [(32, 32), (33, 32), (35, 19), (65, 32)]:
        pool = np.arange(n)
        order = cycles(pool, b, n, 123)
        assert all(len(set(x)) == b for x in order)
        assert all(sorted(x) == list(pool) for x in order.reshape(-1, n))
        np.testing.assert_array_equal(order, cycles(pool, b, n, 123))
    parts = {}
    for name, count in [("v1", 11), ("v2", 2), ("video", 6)]:
        _, rows = fabricate(tmp_path, monkeypatch, name, sources=count)
        parts[name] = Partition(tmp_path, name, "train", rows, Isolation())
    v, u = (parts[k] for k in ("v1", "v2"))
    assert v.indices[0] == u.indices[0] and order_digest([v], [0]) != order_digest([u], [0])
    plans = {arm: schedule(parts, arm, 4, 51271) for arm in ("LV", "XV", "LU", "XU", "X0")}
    for a, b in (("LV", "XV"), ("XU", "LU"), ("XU", "X0")):
        np.testing.assert_array_equal(plans[a].order, plans[b].order)
    assert all(np.array_equal(p.triples, plans["LV"].triples)
               for k, p in plans.items() if k != "X0")
    assert plans["X0"].triples is None
    x, y = plans["XU"].batch(0)
    assert x["rgb"].shape == (48, *SHAPE)
    expected = np.where(plans["XU"].order[0] < len(v), 10, 60)
    np.testing.assert_array_equal(x["rgb"][:32, 100, 100, 0], expected)
    assert (y["action"][:32] >= 0).all() and (y["action"][32:] == -100).all()
    assert y["next_valid"][32:].all()
    u.split = "dev"
    with pytest.raises(ValueError):
        schedule(parts, "XU", 4, 51271)


def build_release(root, monkeypatch):
    """Make one matrix per source with distinct training and development regions."""
    from openskydive.desktop_scale.protocol import AUDITS, TRAIN_ROWS, save

    reports = {}
    for name, sources, length in (("v1", 8, None), ("v2", 2, 5), ("video", 1, 11)):
        dest = data.directory(root, name) / "processed" / ("video" if name == "video" else "agentnet")
        dest.mkdir(parents=True)
        matrices, hashes, partitions = [], [], {}
        offset = 0
        for split in ("train", "dev"):
            part, n = fabricate(root / "generated" / split, monkeypatch, name, split,
                                sources=sources, length=length)
            if split == "train" and name != "video":
                monkeypatch.setitem(TRAIN_ROWS, name, n)
            partitions[split] = {"rows": n}
            matrix = np.load(part / "frames.npy", allow_pickle=False)
            matrices.append(matrix)
            hashes.append((part / "frame-hashes.txt").read_bytes())
            rows = [json.loads(line) for line in (part / (split + ".jsonl")).read_bytes().splitlines()]
            for row in rows:
                row["index"] += offset
                if row["previous_index"] != -1:
                    row["previous_index"] += offset
            manifest = dest / (split + ".jsonl")
            manifest.write_bytes(b"".join((json.dumps(x) + "\n").encode() for x in rows))
            monkeypatch.setitem(PINS[name], split, file_digest(manifest))
            offset += len(matrix)
        np.save(dest / "frames.npy", np.concatenate(matrices), allow_pickle=False)
        (dest / "frame-hashes.txt").write_bytes(b"".join(hashes))
        monkeypatch.setitem(PINS[name], "rgb", file_digest(dest / "frame-hashes.txt"))
        reports[name] = {
            "partitions": partitions, "sha256": {"frame-hashes.txt": PINS[name]["rgb"],
                "train.jsonl": PINS[name]["train"], "dev.jsonl": PINS[name]["dev"]},
        }
    for release in ("v1", "v2"):
        folder = data.directory(root, release) / "data-reports"
        folder.mkdir(parents=True)
        if release == "v1":
            report = {"agentnet": reports["v1"], "video": reports["video"]}
            key = "working-set.json"
            audit = {"passed": True}
        else:
            report = dict(**reports["v2"], schema="desktop-continuity/2")
            key = "published.json"
            audit = dict(passed=True, schema=report["schema"], old_sha256_hits=0,
                         old_dhash_unresolved=0, cross_component_visual_hits=0)
        sha = save(folder / key, report)
        if release == "v2":
            audit["published_sha256"] = sha
        monkeypatch.setitem(AUDITS[release], key, sha)
        monkeypatch.setitem(AUDITS[release], "audit.json", save(folder / "audit.json", audit))


def test_parameter_inventory_without_weight_allocation():
    import torch
    from openskydive.desktop_scale.model import ScalePolicy, inventory
    from openskydive.desktop_scale.protocol import PARAMETERS
    from openskydive.desktop_policy.model import Policy

    with torch.device("meta"):
        original = Policy("large")
        for name, dim in (("L", 256), ("X", 512)):
            net = ScalePolicy(name)
            stats = inventory(net)
            assert stats["total"] == stats["requires_grad"] == PARAMETERS[name]
            assert stats["structural_padding"] == dim
            assert all(p.is_meta for p in net.parameters())
            if name == "L":
                assert [(k, p.shape) for k, p in net.named_parameters()] == [
                    (k, p.shape) for k, p in original.named_parameters()]


def test_each_stage_opens_only_its_allowed_sidecars(tmp_path, monkeypatch):
    from pathlib import Path

    build_release(tmp_path, monkeypatch)
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.is_relative_to(tmp_path) and path.suffix == ".jsonl":
            opened.append(path.relative_to(tmp_path).as_posix())
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    expected = {"processed/agentnet", "processed/video", "continuity/v2/processed/agentnet"}
    train_data, witnesses = data.open_split(tmp_path, "train")
    assert set(opened) == {folder + "/train.jsonl" for folder in expected}
    assert all(part.io["frames"] == 0 for part in train_data.values())
    opened.clear()
    scored, _ = data.open_split(tmp_path, "dev", witnesses.astype("U64").tolist())
    assert set(opened) == {folder + "/dev.jsonl" for folder in expected}
    opened.clear()
    timed, _ = data.open_split(tmp_path, "dev", witnesses.astype("U64").tolist(), timing=True)
    assert set(opened) == {"processed/agentnet/dev.jsonl"} and set(timed) == {"v1"}
    assert all(set(train_data[k].indices).isdisjoint(part.indices) for k, part in scored.items())
    with pytest.raises(ValueError, match="collision"):
        data.open_split(tmp_path, "train", witnesses.astype("U64").tolist())
    with pytest.raises(ValueError, match="timing"):
        data.open_split(tmp_path, "train", timing=True)
    with pytest.raises(ValueError, match="unauthorized"):
        data.open_split(tmp_path, "test")


def test_rejected_release_audit_and_cross_release_identity(tmp_path, monkeypatch):
    from openskydive.desktop_scale.protocol import AUDITS

    build_release(tmp_path, monkeypatch)
    path = tmp_path / "continuity/v2/data-reports/audit.json"
    content = json.loads(path.read_bytes())
    content["old_dhash_unresolved"] = 1
    path.write_bytes(json.dumps(content).encode())
    with pytest.raises(ValueError, match="digest"):
        data.verify_audits(tmp_path)
    monkeypatch.setitem(AUDITS["v2"], "audit.json", file_digest(path))
    with pytest.raises(ValueError, match="quarantine"):
        data.verify_audits(tmp_path)


def tiny_widths(monkeypatch):
    from openskydive.desktop_scale.protocol import WIDTHS, PARAMETERS
    from openskydive.desktop_policy.model import Pyramid, Text, Memory, Heads

    for name, width, neck in (("L", 2, 4), ("X", 4, 8)):
        blocks = (0, 0, 0)
        monkeypatch.setitem(WIDTHS, name, (width, neck, 8, blocks))
        modules = (Pyramid(width, neck, blocks), Text(8), Memory(neck, 8), Heads(neck, 8))
        count = sum(p.numel() for m in modules for p in m.parameters())
        monkeypatch.setitem(PARAMETERS, name, count)
        assert count < 20_000


def test_tiny_study_and_sealed_receipts(tmp_path, monkeypatch):
    """Exercise all ten arms at two tiny CPU updates. No released matrices, weights or GPU APIs."""
    import shutil
    import torch
    from openskydive.desktop_scale import bench, checkpoints, evaluate, pilot, protocol, schedule as draws, train
    from openskydive.desktop_scale.__main__ import report
    from openskydive.desktop_scale.evidence import Stage, receipt, stage_state, utc
    from types import SimpleNamespace

    torch.set_num_threads(1)
    root = tmp_path / "source"
    build_release(root, monkeypatch)
    tiny_widths(monkeypatch)
    for module in (train, checkpoints, evaluate, bench):
        monkeypatch.setattr(module, "STEPS", 2)
        if module is not bench:
            monkeypatch.setattr(module, "HALF", 1)
    monkeypatch.setattr(train, "PILOT_STEPS", 2)
    monkeypatch.setattr(train, "PILOT_WARMUP", 1)
    monkeypatch.setattr(draws, "BATCH", 2)
    monkeypatch.setattr(draws, "VIDEO_BATCH", 1)
    monkeypatch.setattr(pilot, "EVAL_BATCH", 1)
    original = bench.trials
    monkeypatch.setattr(bench, "trials", lambda part: original(part, count=2))
    monkeypatch.setattr(train.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**11))

    class SyntheticBudget:
        device = torch.device("cpu")
        start = utc()
        deadline = start.timestamp() + 300

        def reset(self):
            pass

        def check(self):
            return {"fixture": True}

    out = tmp_path / "study"
    plan = protocol.fingerprint(protocol.protocol())

    def stage(kind, upstream):
        return Stage(out / kind, kind, plan, SyntheticBudget(), upstream, {"device": "fixture"})

    assert stage_state(out / "pilot") == "not_started"
    with stage("pilot", "synthetic") as part:
        pilot_sha = part.complete(train.train_stage(part, root, pilot=True))
    pilot_result = receipt(out / "pilot", pilot_sha, "pilot", plan)
    checkpoints.verify_training(out / "pilot", pilot_result, pilot=True)
    assert pilot_result["summary"]["projection"]["admitted"]
    assert not list((out / "pilot").rglob("*.pt"))
    with stage("train", pilot_sha) as part:
        train_sha = part.complete(train.train_stage(part, root, pilot=False))
    trained = receipt(out / "train", train_sha, "train", plan)
    checkpoints.verify_training(out / "train", trained)
    assert trained["summary"]["sequence"] == [protocol.run_name(*item) for item in protocol.RUNS]
    assert len(trained["summary"]["arms"]) == 10
    assert len(list((out / "train").rglob("*.pt"))) == 20
    assert trained["summary"]["arms"]["51271-X0"]["training_io"]["video"]["frames"] == 0
    with stage("evaluate", train_sha) as part:
        eval_sha = part.complete(evaluate.evaluate_stage(part, root, trained))
    evaluated = receipt(out / "evaluate", eval_sha, "evaluate", plan)
    assert evaluated["summary"]["contrasts"]["primary"] == "XU-LU"
    with stage("bench", train_sha) as part:
        bench_sha = part.complete(bench.bench_stage(part, root, trained))
    benchmark = receipt(out / "bench", bench_sha, "bench", plan)
    for model in benchmark["summary"]["models"].values():
        assert model["timing"]["all"]["n"] == 8
        assert model["timing"]["all"]["cache_check"]["action_disagreements"] == 0
        serial = model["timing"]["all"]["single_frame_check"]
        assert serial["action_disagreements"] == 0 and serial["xy_max_l2"] < 1e-6
        assert max(serial["max_abs"].values()) < 1e-6
    args = SimpleNamespace(out=out, sha256=plan)
    report(args, train_sha, eval_sha, bench_sha)
    assert json.loads((out / "study.json").read_bytes())["status"] == "complete"
    with pytest.raises(FileExistsError):
        with stage("train", pilot_sha):
            pytest.fail("study directory reused")
    with pytest.raises(ValueError):
        receipt(out / "evaluate", eval_sha, "bench", plan)
    with pytest.raises(ValueError):
        receipt(out / "train", train_sha, "train", "a different plan")
    with pytest.raises(RuntimeError):
        with stage("poison", "dummy"):
            raise RuntimeError("intentional fixture interruption")
    assert stage_state(out / "poison") == "failed"
    assert not (out / "poison" / "result.json").exists()
    damaged = tmp_path / "damaged"
    shutil.copytree(out / "train", damaged)
    (damaged / "51271-XU" / "step-2.pt").write_bytes(b"changed synthetic payload")
    with pytest.raises(ValueError, match="upstream records changed"):
        receipt(damaged, train_sha, "train", plan)
    with pytest.raises(ValueError, match="changed model"):
        checkpoints.load_model(damaged, trained, 51271, "XU", 2, torch.device("cpu"))
    assert receipt(out / "train", train_sha, "train", plan) == trained
