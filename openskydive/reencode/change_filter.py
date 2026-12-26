"""Causal selection of direct opens in a single request's observation stream."""

from collections.abc import Iterable, Iterator

from .source_pairs import Read, check

MODES = ("direct", "change", "renew")
PERIOD_NS = 32_000_000


def _validate(read: Read, cursor: int) -> None:
    check(isinstance(read, Read), "expected a Read")
    check(
        type(read.seq) is type(read.source) is int
        and 0 < read.source <= read.seq
        and cursor < read.seq,
        "invalid sequence order",
    )
    check(read.cached is (read.source != read.seq), "inconsistent cache identity")
    check(type(read.generation) is int and read.generation >= 0, "invalid generation")
    check(type(read.goal) is str and read.goal.strip(), "empty goal")
    check(type(read.kind) is str and read.kind.strip(), "empty decision kind")
    if read.kind == "open" or read.xy is not None:
        check(
            type(read.xy) is tuple
            and len(read.xy) == 2
            and type(read.xy[0]) is type(read.xy[1]) is int,
            "expected an integer coordinate pair",
        )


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
        _validate(read, cursor)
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
