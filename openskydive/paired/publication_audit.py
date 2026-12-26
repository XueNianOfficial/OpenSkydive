"""Optional host-side pulse publication receipts. No model, GUI, or device API."""

import math
from decimal import Decimal


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _time(value):
    _check(type(value) in (float, int) and math.isfinite(value) and value >= 0,
           "invalid publication timestamp")
    return value


def verify_publications(row):
    """Bind exactly one explicit publication per reading when prospectively enabled.

    The producer uses the same Journal clock for publication, capture and reads.
    This verifies their consistency, not independent clock calibration or pixels.
    Legacy archives without the opt-in flag remain unchanged.
    """
    enabled = row.get("publication_audit", False)
    _check(type(enabled) is bool, "invalid publication opt-in")
    if not enabled:
        _check("publications" not in row, "unannounced publication evidence")
        return None
    pubs = row.get("publications")
    readings = row["readings"]
    captures = row["captures"]
    _check(type(pubs) is list and len(pubs) == len(readings), "publication coverage")
    _check(all(type(c["seq"]) is int and c["seq"] > 0 for c in captures)
           and all(type(r["seq"]) is type(r["source"]) is type(r["generation"]) is int
                   and 0 < r["source"] <= r["seq"] and r["generation"] >= -1
                   for r in readings), "non-integral source or reading identity")
    by_capture = {c["seq"]: c for c in captures}
    by_reading = {r["seq"]: r for r in readings}
    _check(len(by_capture) == len(captures) and len(by_reading) == len(readings),
           "duplicate publication source or reading")
    result = {}
    previous_at = 0
    previous_seq = 0
    previous_generation = 0
    closing_seen = False
    for i, (pub, reading) in enumerate(zip(pubs, readings, strict=True)):
        _check(type(pub) is dict and set(pub) == {
            "seq", "source", "generation", "fresh_generation", "closing", "published_at"
        }, "invalid publication fields")
        seq, source = pub["seq"], pub["source"]
        generation, current = pub["generation"], pub["fresh_generation"]
        _check(type(seq) is int and type(source) is int and 0 < source <= seq
               and previous_seq < seq and type(generation) is int and type(current) is int
               and -1 <= generation <= current and current >= 0
               and type(pub["closing"]) is bool, "invalid publication identity")
        _check(seq == reading["seq"] and source == reading["source"]
               and generation == reading["generation"], "publication identity mismatch")
        _check(previous_generation <= current and (not closing_seen or pub["closing"]),
               "publication generation/closing regressed")
        _check(source in by_capture and source in by_reading and seq in by_capture,
               "publication source missing")
        original = by_reading[source]
        _check(original["reason"] != "cache" and original["source"] == source
               and original["generation"] == generation
               and _time(by_capture[source]["start"]) == _time(reading["source_start"]),
               "publication rebinds original source")
        if reading["reason"] == "cache":
            _check(source < seq, "cached publication masquerades as fresh")
        else:
            _check(source == seq, "fresh publication source mismatch")
        at = _time(pub["published_at"])
        _check(previous_at <= at and _time(by_capture[source]["end"]) <= _time(reading["end"]) <= at,
               "publication precedes completion or prior publication")
        if i + 1 < len(readings):
            _check(at <= _time(readings[i+1]["entry"]), "publication follows next encode entry")
        result[seq] = pub
        previous_at, previous_seq = at, seq
        previous_generation, closing_seen = current, pub["closing"]
    # Consumer observations must follow publication. A closing/stale publication
    # may be recorded while draining, but cannot be returned as fresh evidence.
    for consumed in row["reads"]:
        _check(type(consumed["seq"]) is type(consumed["source"]) is type(consumed["generation"]) is int,
               "non-integral consumer identity")
        pub = result.get(consumed["seq"])
        _check(pub is not None and not pub["closing"]
               and pub["generation"] == pub["fresh_generation"] == consumed["generation"]
               and pub["source"] == consumed["source"]
               and pub["published_at"] <= _time(consumed["end"]),
               "consumer before/without valid publication")
    return result


def published_before(readings, publications, right):
    """First reported matching observation actually published before a window edge.

    The 1 ns (0.000001 ms) strict margin covers the two six-decimal Journal
    stamps' combined rounding at a tied boundary; an equality is inconclusive.
    This is a separate diagnostic, never a replacement for the original score.
    """
    edge = Decimal(str(_time(right)))
    for reading in readings:
        pub = publications[reading["seq"]]
        stamp = Decimal(str(_time(pub["published_at"])))
        if (not pub["closing"] and pub["generation"] == pub["fresh_generation"]
                and stamp + Decimal("0.000001") < edge):
            return reading["seq"]
    return None
