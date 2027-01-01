"""Sharded, resumable, integrity-checked frozen observations."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import torch

from ..revision_memory.time_worker import PROMPT_SHA
from ..tempo.intent_data import SPLITS, digest
from .backbone import SHAPE
from .train_data import POLICIES, ROOT, fixed_hash, serialize


BLOCK = 256
FORMAT = "speech-features-1"
MODEL_FILES = {
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def atomic_write(path: Path, writer):
    """Create immutable completed files. An interrupted partial is never resumed."""
    if path.exists():
        raise FileExistsError(path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    transient = path.with_name(path.name + f".{uuid4().hex}.partial")
    writer(transient)
    if path.exists():
        raise FileExistsError(path.name)
    transient.rename(path)


def write_json(path: Path, data):
    atomic_write(path, lambda p: p.write_text(serialize(data), encoding="utf8", newline="\n"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def source_ids():
    active = ["speech_intent/" + n + ".py" for n in
              ("backbone", "cache", "graph", "train_data", "train_extract", "train_store")]
    active += ["revision_memory/" + n + ".py" for n in ("time_worker", "language_run", "language_worker")]
    active += ["streaming/cache.py", "tempo/intent_data.py"]
    return {name: hashlib.sha256((ROOT / "openskydive" / name).read_text(encoding="utf8").encode()).hexdigest()
            for name in active}


def model_ids(home: Path):
    observed = {name: fixed_hash(home / name) for name in MODEL_FILES}
    if observed != MODEL_FILES:
        raise ValueError("Offline Qwen files changed since the token audit")
    return observed


def preparation(model: Path, corpus: Path):
    return dict(version=FORMAT, policies=POLICIES, prompt_sha256=PROMPT_SHA, sources=source_ids(),
                model_sha256=model_ids(model), corpus_sha256=fixed_hash(corpus / "manifest.json"),
                shape=list(SHAPE), block=BLOCK)


def lock(folder: Path, info: dict):
    path = folder / "lock.json"
    if not path.exists():
        write_json(path, info)
    if read_json(path) != info:
        raise ValueError("Refusing to mix incompatible feature runs")
    return fixed_hash(path)


def validate(chunk: dict, rows, start: int, end: int, run_hash: str):
    n = end-start
    if not (0 < n <= BLOCK and chunk["start"] == start and chunk["end"] == end
            and chunk["digest"] == digest(rows[start:end]) and chunk["run"] == run_hash):
        raise ValueError("Mismatched feature rows")
    for key, shape, dtype in (
        ("features", (n,) + SHAPE, torch.bfloat16), ("logits", (n, 6), torch.float32),
        ("token_ids", (n,), torch.long), ("lengths", (n,), torch.long),
    ):
        x = chunk[key]
        if tuple(x.shape) != shape or x.dtype != dtype or not torch.isfinite(x).all():
            raise ValueError("Corrupt observation tensor")
    if ((chunk["lengths"] < 2) | (chunk["lengths"] > 1024)).any():
        raise ValueError("Invalid token counts")
    if ((chunk["token_ids"] < 0) | (chunk["token_ids"] >= 248320)).any():
        raise ValueError("Invalid generation token")
    if sum(chunk["routes"].values()) != n or min(chunk["routes"].values()) <= 0:
        raise ValueError("Invalid execution-route counts")


def pack(readings, rows, start, end, run_hash):
    if len(readings) != end-start:
        raise ValueError("Wrong number of observations")
    block = dict(start=start, end=end, run=run_hash, digest=digest(rows[start:end]),
                 routes=dict(Counter(route for _, _, route in readings)),
                 lengths=torch.tensor([length for _, length, _ in readings], dtype=torch.long),
                 token_ids=torch.tensor([r.raw_id for r, _, _ in readings], dtype=torch.long),
                 logits=torch.tensor([r.logits for r, _, _ in readings], dtype=torch.float32),
                 features=torch.stack([r.features for r, _, _ in readings]))
    validate(block, rows, start, end, run_hash)
    return block


def ranges(n: int):
    for start in range(0, n, BLOCK):
        yield start, min(start+BLOCK, n)


def shard(folder, split, start):
    if split not in SPLITS:
        raise ValueError("Unknown feature split")
    return folder / split / f"{start:06d}.pt"


def verify(path, rows, start, end, run_hash, *, recovering=False):
    index = path.with_suffix(".json")
    sha = fixed_hash(path)
    if index.exists() and read_json(index)["sha256"] != sha:
        raise ValueError("Feature checksum mismatch")
    block = torch.load(path, map_location="cpu", weights_only=True)
    validate(block, rows, start, end, run_hash)
    item = dict(start=start, end=end, run=run_hash, sha256=sha, digest=block["digest"],
                routes=block["routes"], length_min=int(block["lengths"].min()),
                length_max=int(block["lengths"].max()), elapsed_ns=block["elapsed_ns"])
    if not index.exists() and recovering:
        write_json(index, item)
    if not index.exists() or read_json(index) != item:
        raise ValueError("Invalid feature sidecar")
    return block, item


def save(path, block, rows, start, end, run_hash):
    validate(block, rows, start, end, run_hash)
    atomic_write(path, lambda p: torch.save(block, p))
    return verify(path, rows, start, end, run_hash, recovering=True)[1]


def tensors(folder, split, rows):
    """Require completed manifest as well as all independent hashes before fitting."""
    run_hash = fixed_hash(folder / "lock.json")
    manifest = read_json(folder / "complete.json")
    if manifest["run"] != run_hash:
        raise ValueError("Feature manifest lock mismatch")
    x = torch.empty((len(rows),) + SHAPE, dtype=torch.bfloat16)
    logits = torch.empty((len(rows), 6), dtype=torch.float32)
    items = []
    for start, end in ranges(len(rows)):
        part, item = verify(shard(folder, split, start), rows, start, end, run_hash)
        x[start:end].copy_(part["features"])
        logits[start:end].copy_(part["logits"])
        items.append(item)
    if items != manifest["splits"][split]:
        raise ValueError("Feature sequence differs from the completed manifest")
    return x, logits
