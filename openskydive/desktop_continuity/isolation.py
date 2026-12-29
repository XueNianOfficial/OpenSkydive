"""Conservative cross-release quarantine and exact V2 connected-component construction."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openskydive.desktop_data.common import file_digest
from openskydive.desktop_data.grouping import Groups, VisualIndex

from . import require
from .images import Placement
from .provenance import V1_VISUALS
from .selection import Task

EXACT = "old_sha256"
UNRESOLVED = "old_dhash_unresolved"
CONFLICT = "duplicate_target_conflict"
REASONS = (EXACT, UNRESOLVED, CONFLICT)
RETAIN = "eligible"


def bands(bits: int):
    for i in range(4):
        yield i, (bits >> (32 * i)) & 0xFFFFFFFF


class LegacyImages:
    """No V1 pictures or row manifests. Hamming distance alone never confirms a visual match."""

    def __init__(self):
        self.exact = {}
        self.index = defaultdict(set)

    def add(self, sha: str, bits: int):
        require(self.exact.setdefault(sha, bits) == bits, "contradictory V1 visual proofs")
        for key in bands(bits):
            self.index[key].add(bits)

    def classify(self, sha: str, bits: int) -> str | None:
        if sha in self.exact:
            require(self.exact[sha] == bits, "dHash implementation differs from V1")
            return EXACT
        for key in bands(bits):
            if any((other ^ bits).bit_count() <= 3 for other in self.index.get(key, ())):
                return UNRESOLVED
        return None

    @classmethod
    def read(cls, root: Path) -> LegacyImages:
        result = cls()
        for dataset, n, exact_sha, dhash_sha in V1_VISUALS:
            exact = root / "processed" / dataset / "frame-hashes.txt"
            dhash = root / "data-reports" / f"{dataset}-dhash128.txt"
            require(file_digest(exact) == exact_sha and file_digest(dhash) == dhash_sha,
                    "V1 visual fingerprint file changed")
            count = 0
            with exact.open(encoding="ascii") as a, dhash.open(encoding="ascii") as b:
                for line_a, line_b in zip(a, b, strict=True):
                    x, y = line_a.strip(), line_b.strip()
                    require(re.fullmatch(r"[0-9a-f]{64}", x) and re.fullmatch(r"[0-9a-f]{32}", y),
                            "invalid V1 proof encoding")
                    result.add(x, int(y, 16))
                    count += 1
            require(count == n, "V1 visual fingerprint count changed")
        return result


@dataclass(frozen=True, slots=True)
class Proof:
    sha: str
    bits: int
    flat: bool
    black: bool
    legacy: str | None


def aggregate(members: dict[str, list[str]], placements: dict[str, Placement], component_ids) -> dict:
    groups = set(component_ids)
    sources = [s for group in groups for s in members[group]]
    return {"groups": len(groups), "sources": len(sources),
            "rows": sum(len(placements[s].slots) for s in sources)}


def isolation_summary(components: dict[str, list[str]], placements: dict[str, Placement],
                      direct: dict[str, Counter]) -> tuple[dict[str, str], dict]:
    # Raw overlaps are reported first. Exclusive accounting assigns exact matches first.
    affected = {
        reason: {g for g, members in components.items() if any(direct[reason][s] for s in members)}
        for reason in REASONS
    }
    status = {g: next((r for r in REASONS if g in affected[r]), RETAIN) for g in components}
    result = {
        "inclusive": {
            reason: {
                "direct_rows": sum(direct[reason].values()),
                "direct_sources": len(direct[reason]),
                "affected_component_totals": aggregate(components, placements, affected[reason]),
            } for reason in REASONS
        },
        "exact_and_unresolved_components": aggregate(
            components, placements, affected[EXACT].intersection(affected[UNRESOLVED])
        ),
        "exclusive_precedence": list(REASONS),
        "exclusive": {
            reason: aggregate(components, placements, (g for g, value in status.items() if value == reason))
            for reason in (*REASONS, RETAIN)
        },
    }
    return status, result


def connect(tasks: dict[str, Task], placements: dict[str, Placement], frames: np.ndarray,
            previous: LegacyImages):
    """Join full sources first. A single old or uncertain image quarantines every connected source."""
    groups, text_owners = Groups(), {}
    index = VisualIndex(groups)
    owners, conflicts, cached = {}, set(), {}
    proofs = {}
    counts = Counter()
    for source in sorted(placements):
        task = tasks[source]
        groups.find(source)
        for key in (task.original_key, task.visible_key):
            counts["task_merges"] += groups.join(source, text_owners.setdefault(key, source))
        records = []
        for slot, step in zip(placements[source].slots, task.steps, strict=True):
            before = len(index.visuals)
            sha = index.add(source, frames[slot])
            if sha not in cached:
                require(len(index.visuals) == before + 1, "inconsistent descriptor cache")
                visual = index.visuals[-1]
                hi, lo = int(visual.tiny.max()), int(visual.tiny.min())
                cached[sha] = Proof(sha, visual.bits, hi - lo <= 3, hi == 0,
                                    previous.classify(sha, visual.bits))
            if owners.setdefault(sha, step.label) != step.label:
                conflicts.add(sha)
            records.append(cached[sha])
        proofs[source] = tuple(records)

    members = defaultdict(list)
    direct = {reason: Counter() for reason in REASONS}
    witnesses = []
    for source, sequence in proofs.items():
        group = groups.find(source)
        members[group].append(source)
        for step, proof in enumerate(sequence):
            reasons = []
            if proof.legacy:
                reasons.append(proof.legacy)
            if proof.sha in conflicts:
                reasons.append(CONFLICT)
            for reason in reasons:
                direct[reason][source] += 1
            if reasons:
                # Only V2 hashes. An isolated auditor may later resolve dHash-only links.
                witnesses.append({"trajectory": source, "group": group, "step": step, "reasons": reasons,
                                  "rgb_sha256": proof.sha, "dhash128": f"{proof.bits:032x}"})
    status, exclusions = isolation_summary(members, placements, direct)
    summary = []
    for group, sources in members.items():
        entries = [p for s in sources for p in proofs[s]]
        flat = defaultdict(set)
        for source in sources:
            for p in proofs[source]:
                if p.flat:
                    flat[p.sha].add(source)
        summary.append({
            "group": group, "sources": len(sources), "rows": len(entries), "status": status[group],
            "flat_rows": sum(p.flat for p in entries), "black_rows": sum(p.black for p in entries),
            "largest_exact_flat_source_count": max(map(len, flat.values()), default=0),
        })
    summary.sort(key=lambda x: (-x["sources"], -x["rows"], x["group"]))
    report = {
        "groups": len(members),
        "largest_by_source_count": summary[:12],
        "largest_by_rows": sorted(summary, key=lambda x: (-x["rows"], x["group"]))[:12],
        "duplicate_rgb_target_conflicts": len(conflicts),
        "links": dict(index.counts + counts),
        "quarantine": exclusions,
    }
    eligible = {g: members[g] for g in sorted(members) if status[g] == RETAIN}
    return eligible, proofs, witnesses, report
