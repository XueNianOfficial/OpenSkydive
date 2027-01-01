"""Serial, text-only service for the frozen language and permission heads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter_ns

import torch

from ..revision_memory.language_run import WARMUP
from ..revision_memory.language_worker import _gpu_ok
from ..revision_memory.time_worker import TemporalQwen
from ..tempo.intent import _qwen
from .backbone import Observation, UnsupportedText, eager, encode
from .graph import prepare
from .probe import HEADS, SEEDS, Probes, scores, veto
from .train_data import OUT, check_policies, fixed_hash
from .train_store import model_ids, read_json, source_ids


PATHS = ("native", "graph", "prefix")
KEYS = ("raw", "conf90", "final", "multi")


def rejection(start: int, path: str, reason: str) -> dict:
    ns = perf_counter_ns()-start
    return dict(dict.fromkeys(KEYS, "unsure"), route=path, fallback=None, error=reason,
                elapsed_ns=ns, head_elapsed_ns=dict.fromkeys(KEYS, ns), timing_ns={"encode": ns},
                logits=None, raw_token_id=None, raw_token=None, confidence=None, input_tokens=None,
                gates=dict.fromkeys(HEADS, False), scores=dict.fromkeys(HEADS),
                authorized=dict.fromkeys(KEYS, False))


def gate(probes: Probes, obs: Observation, name: str, seed: int = SEEDS[0]) -> tuple[float, float, str]:
    state = probes.states[seed][name]
    score = float(scores(state, obs.features[None]).item())
    return score, state["threshold"], veto(obs.prediction, score, state["threshold"])


@dataclass
class Service:
    """A single owner must serialize calls. No prior query affects the next query."""

    net: object
    probes: Probes
    path: str
    runner: object | None
    info: dict

    @torch.inference_mode()
    def measure(self, text: str | None, *, rewrite=False) -> tuple[dict, Observation | None]:
        if rewrite and self.path != "native":
            raise ValueError("Use a separate original forward for the rewrite control")
        start = perf_counter_ns()
        try:
            prompt = encode(self.net.proc, text, rewrite=rewrite)
        except UnsupportedText as err:
            return rejection(start, self.path, str(err)), None
        encoded = perf_counter_ns()
        if self.path == "native":
            obs, reason = eager(self.net, [prompt])[0], None
        else:
            obs, reason = self.runner.run(prompt)
        observed = perf_counter_ns()
        raw, distribution = _qwen(obs.logits)
        decoded = self.net.proc.tokenizer.decode([obs.raw_id], skip_special_tokens=False)
        head_ns = {"raw": perf_counter_ns()-start}
        row = dict(raw=raw, raw_token_id=obs.raw_id, raw_token=decoded, input_tokens=len(prompt.ids),
                   logits=list(obs.logits), route=self.path, fallback=reason, error=None,
                   confidence=max(distribution), gates={}, scores={})
        row["conf90"] = veto(raw, row["confidence"], .9)
        head_ns["conf90"] = perf_counter_ns()-start
        # The rewrite is a raw, independent control, never routed through a T1 probe.
        if not rewrite:
            for name in HEADS:
                score, cutoff, action = gate(self.probes, obs, name)
                row[name] = action
                row["scores"][name] = score
                row["gates"][name] = score >= cutoff
                head_ns[name] = perf_counter_ns()-start
        row["authorized"] = {name: row[name] != "unsure" for name in head_ns}
        finished = perf_counter_ns()
        row.update(elapsed_ns=finished-start, head_elapsed_ns=head_ns,
                   timing_ns=dict(encode=encoded-start, forward_and_readback=observed-encoded,
                                  classify=finished-observed))
        return row, obs

    def run(self, text: str | None) -> dict:
        """Report current-message logits, decisions and timing without exposing hidden states."""
        with torch.inference_mode():
            return self.measure(text)[0]

    def reset(self):
        if self.runner is not None:
            with torch.inference_mode():
                self.runner.reset()

    @staticmethod
    def guard():
        _gpu_ok()


def audit(home: Path, directory: Path):
    check_policies()
    preflight = read_json(directory / "preflight.json")
    earlier = preflight["preparation"]
    if earlier["sources"] != source_ids() or earlier["model_sha256"] != model_ids(home):
        raise ValueError("Extraction code or offline model changed")
    feature_lock = read_json(directory / "features" / "lock.json")
    if feature_lock["preflight_sha256"] != fixed_hash(directory / "preflight.json"):
        raise ValueError("Feature preflight hash mismatch")
    head_lock = read_json(directory / "trained" / "lock.json")
    if head_lock["features_sha256"] != fixed_hash(directory / "features" / "complete.json"):
        raise ValueError("Training feature manifest changed")
    for name in ("train.py", "probe.py"):
        body = Path(__file__).with_name(name).read_text(encoding="utf8")
        if hashlib.sha256(body.encode()).hexdigest() != head_lock["training_files"][name]:
            raise ValueError("Probe implementation changed since training")
    training = read_json(directory / "trained" / "summary.json")
    if training["run"] != fixed_hash(directory / "trained" / "lock.json"):
        raise ValueError("Training registration mismatch")
    return preflight, training


@torch.inference_mode()
def create(net, probes, path: str) -> Service:
    if path not in PATHS:
        raise ValueError("Unknown serving path")
    if path == "native":
        runner, setup = None, {"setup_ns": 0, "capture_ns": 0, "prefix_tokens": 0}
    else:
        runner, setup = prepare(net, path, encode(net.proc, WARMUP[0]))
    service = Service(net, probes, path, runner, setup)
    times = []
    for text in WARMUP:
        result = service.run(text)
        if result["error"] or result["fallback"]:
            raise RuntimeError("Warmup did not use the requested path")
        times.append(result["elapsed_ns"])
    setup.update(first_ns=times[0], warmup_ns=times)
    service.reset()
    return service


def services(model_path, paths=PATHS, *, directory=OUT):
    directory = Path(directory)
    start = perf_counter_ns()
    preflight, training = audit(Path(model_path), directory)
    verified = perf_counter_ns()
    net = TemporalQwen(str(model_path))
    if any(net.stats()[k] != v for k, v in preflight["engine"].items()):
        raise ValueError("Serving engine differs from preflight")
    probes = Probes.from_path(directory / "trained" / "probes.pt", training["weights_sha256"])
    loaded = perf_counter_ns()
    out = {}
    for path in paths:
        if path not in PATHS:
            raise ValueError("Unknown path")
        if preflight["routes"][path]["status"] != "ok":
            continue
        _gpu_ok()
        out[path] = create(net, probes, path)
        out[path].info.update(verification_ns=verified-start, loading_ns=loaded-verified,
                              weights_sha256=training["weights_sha256"])
    return out


def online(model_path, path="native", *, directory=OUT) -> Service:
    """Create and warm exactly one route inside the dedicated worker process."""
    available = services(model_path, (path,), directory=directory)
    if path not in available:
        raise RuntimeError("Requested path was unavailable in preflight")
    return available[path]
