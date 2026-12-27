"""Causal selection of direct opens in a single request's observation stream."""

from collections.abc import Iterable, Iterator

from .source_pairs import Read, check, validate_read

MODES = ("direct", "change", "renew")
PERIOD_NS = 32_000_000


def _emissions(stream: Iterable[tuple[int, Read]], mode: str) -> Iterator[int]:
    cursor = 0
    last_at = None
    support = None
    for event in stream:
        try:
            at, read = event
        except (TypeError, ValueError) as error:
            raise ValueError("expected a decision time and a Read") from error
        check(
            type(at) is int and (last_at is None or at >= last_at),
            "invalid decision time",
        )
        validate_read(read, cursor)
        # Delivery order includes caches. The renewal clock only tracks outputs.
        cursor, last_at = read.seq, at
        if read.kind != "open":
            support = None
            continue

        key = (read.generation, read.goal, read.xy)
        if support is not None and key != support[0]:
            support = None
        if read.cached:
            continue
        if (
            mode == "direct"
            or support is None
            or (mode == "renew" and at - support[1] >= PERIOD_NS)
        ):
            support = (key, at)
            yield read.seq


def selected(stream: Iterable[tuple[int, Read]], mode: str) -> tuple[int, ...]:
    """Select sequence IDs in one pass, starting cold and retaining one key.

    Direct emits each uncached open. Change suppresses matching repeats until
    any conflict. Renew also allows a matching direct open at least 32 ms after
    the last emission. This interval says nothing about the source image's age.
    """
    check(type(mode) is str and mode in MODES, "unknown selection mode")
    return tuple(_emissions(stream, mode))
