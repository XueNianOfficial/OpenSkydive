"""Pure transcript diagnostics. No alignment is an input to the policy."""

from __future__ import annotations

from ..tempo.intent_data import identity

OPS = ("substitution", "deletion", "insertion")
KINDS = ("unchanged", "deletion", "substitution", "insertion", "mixed", "missing")


def edit_counts(original: str, transcript: str | None) -> dict[str, int]:
    """Unit-cost Levenshtein edits from original to ASR, with a fixed tie order.

    Align left to right. Compare suffixes so ties at the earliest position
    favor match, substitution, deletion and insertion, in that order.
    Absence is separately flagged by edit_kind instead of graded as deletion.
    """
    source, target = identity(original), identity(transcript or "")
    if not source:
        raise ValueError("A non-empty reference utterance is required")
    if not target:
        return dict.fromkeys(OPS, 0)
    width = len(target)
    below = [(0, 0, width-j) for j in range(width+1)]
    for i in reversed(range(len(source))):
        row = [(0, 0, 0)] * width + [(0, len(source)-i, 0)]
        for j in reversed(range(width)):
            if source[i] == target[j]:
                row[j] = below[j+1]
                continue
            s, d, a = below[j+1], below[j], row[j+1]
            row[j] = min((s[0]+1, s[1], s[2]), (d[0], d[1]+1, d[2]),
                         (a[0], a[1], a[2]+1), key=sum)
        below = row
    return dict(zip(OPS, below[0], strict=True))


def edit_kind(original: str, transcript: str | None) -> str:
    """Classify punctuation-insensitive word changes. No text is logged."""
    counts = edit_counts(original, transcript)
    if not identity(transcript or ""):
        return "missing"
    active = [operation for operation in OPS if counts[operation]]
    if len(active) == 1:
        return active[0]
    return "mixed" if active else "unchanged"
