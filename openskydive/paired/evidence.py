"""Offline input identification and append-only experiment output."""

import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

from ..relay import OUT as RELAY
from ..relay import ROOT
from ..relay.audit import audit
from . import OUT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    """Never replace a baseline, a previous run or a partial failure."""
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(text + "\n")


def run_path(name):
    if (
        not name
        or not name.isascii()
        or not name.replace("-", "").replace("_", "").isalnum()
    ):
        raise ValueError("choose a new run id with ASCII letters, digits, - or _")
    return OUT / name


def new_run(name):
    folder = run_path(name)
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def identify():
    base = ROOT / "research"
    spec = load(base / "backbone.json")
    model = Path(
        os.environ.get("OPENSKYDIVE_MODEL_DIR", "").strip()
        or ROOT / "models/Qwen3.5-4B"
    )
    index = load(model / "model.safetensors.index.json")
    if index["metadata"]["total_size"] != spec["weight_bytes"]:
        raise ValueError("unexpected Qwen tensor size")
    weights = {}
    for name in sorted(set(index["weight_map"].values())):
        actual = digest(model / name)
        metadata = model / ".cache/huggingface/download" / (name + ".metadata")
        if metadata.exists() and metadata.read_text().splitlines()[:2] != [
            spec["revision"],
            actual,
        ]:
            raise ValueError(
                f"local revision or SHA-256 disagrees with cached metadata: {name}"
            )
        weights[name] = {"sha256": actual, "matched_cached_metadata": metadata.exists()}
    recorded = audit(load(base / "relay_results.json"))
    if recorded != load(base / "relay_audit.json"):
        raise ValueError("published Relay audit does not reproduce")
    return {
        "python": platform.python_version(),
        "packages": {
            key: version(key)
            for key in ("torch", "transformers", "playwright", "numpy")
        },
        "backbone": spec,
        "shards": weights,
        "sha256": {
            p.name: digest(p)
            for p in (
                model / "tokenizer.json",
                model / "chat_template.jinja",
                RELAY / "observer.pt",
                RELAY / "receipt.pt",
                base / "relay_results.json",
                base / "relay_audit.json",
            )
        },
        "published_audit": {k: recorded[k] for k in ("n", "cases", "parallel")},
    }


if __name__ == "__main__":
    print(json.dumps(identify(), indent=2))
