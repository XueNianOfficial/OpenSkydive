"""Source-only deterministic episode pairing; no scorer/model/dataset loader."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random

from .matched_transaction_shadow import ARMS, ArmRunner, Limits, InputError, SourceTurn, source_turn

ORDER_SEED = 20261226
# Both primary A/B orderings appear equally often in a full permutation block.
_ORDERS = (("flat", "ast", "ledger"), ("ast", "flat", "ledger"),
           ("ledger", "flat", "ast"), ("ledger", "ast", "flat"),
           ("flat", "ledger", "ast"), ("ast", "ledger", "flat"))


def _json(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(content):
    return hashlib.sha256(_json(content).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Scheduled:
    arm: str
    turn: SourceTurn

    def key(self):
        return {"arm": self.arm, "episode_id": self.turn.episode_id,
                "turn_id": self.turn.turn_id, "source_sha256": self.turn.identity.source_sha256}


@dataclass(frozen=True)
class Pairing:
    source_manifest_sha256: str
    schedule_sha256: str
    seed: int
    sources: tuple[SourceTurn, ...]
    entries: tuple[Scheduled, ...]


def pair_source_only(rows, *, seed=ORDER_SEED):
    if type(seed) is not int:
        raise InputError("invalid frozen order seed")
    # Validate all rows *before* any injection. No gold fields accepted.
    turns = [source_turn(row) for row in rows]
    if not turns:
        raise InputError("no source rows")
    episodes = {}
    seen = set()
    from .matched_transaction_shadow import MAX_EPISODE_TURNS
    for turn in turns:
        key = turn.episode_id, turn.turn_id
        if key in seen:
            raise InputError("duplicate source turn")
        seen.add(key)
        seq = episodes.setdefault(turn.episode_id, [])
        if len(seq) >= MAX_EPISODE_TURNS:
            raise InputError("episode exceeds bounded replay budget")
        seq.append(turn)
    manifest_sha = _sha([turn.wire() for turn in turns])
    episode_ids = sorted(episodes)
    random.Random(seed).shuffle(episode_ids)
    entries = tuple(Scheduled(arm, turn) for i, episode in enumerate(episode_ids)
                    for arm in _ORDERS[i % len(_ORDERS)] for turn in episodes[episode])
    return Pairing(manifest_sha, _sha([entry.key() for entry in entries]), seed, tuple(turns), entries)


def validate_registered_pairing(pairing, *, expected_source_manifest_sha256, expected_schedule_sha256):
    """Pre-acquisition bound for a future registered pilot; no gold/labels."""
    if type(pairing) is not Pairing:
        raise InputError("registered acquisition requires frozen source pairing")
    expected = pair_source_only((turn.wire() for turn in pairing.sources), seed=pairing.seed)
    if (expected != pairing or pairing.source_manifest_sha256 != expected_source_manifest_sha256
            or pairing.schedule_sha256 != expected_schedule_sha256):
        raise InputError("registered acquisition source/schedule manifest mismatch")
    if not 48 <= len(pairing.sources) <= 72 or len(pairing.entries) != len(pairing.sources) * len(ARMS):
        raise InputError("registered acquisition source count outside frozen 48..72 budget")
    return pairing

def run_source_only(pairing, backend, limits, *, current_factory=None):
    """Inject a backend (fake in CPU preparation), never adjudication.

    Source stream and actual attempt order are frozen separately. The caller
    controls external resource admission; this does not load a model, access
    the desktop, execute a plan, or claim estimates from fake transport.
    """
    if type(pairing) is not Pairing or type(limits) is not Limits:
        raise InputError("invalid prepared pairing")
    expected = pair_source_only((turn.wire() for turn in pairing.sources), seed=pairing.seed)
    if expected != pairing:
        raise InputError("source manifest or schedule evidence mismatch")
    # Verify each arm receives the same exact source-only ordered turn per episode.
    by_arm = {}
    for entry in pairing.entries:
        by_arm.setdefault((entry.arm, entry.turn.episode_id), []).append(entry.turn.wire())
    if any(not all(by_arm.get((other, episode)) == group for other in ARMS)
           for (_, episode), group in by_arm.items()):
        raise InputError("arm source pairing mismatch")
    runners = {arm: ArmRunner(arm, limits) for arm in ARMS}
    attempts = []
    for entry in pairing.entries:
        current = current_factory(entry) if current_factory is not None else None
        attempts.append(runners[entry.arm].run(backend, entry.turn, current=current))
    return tuple(attempts)
