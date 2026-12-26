"""Optional host-side pulse publication receipts. No model, GUI, or device API."""

import math
from decimal import Decimal

PUBLICATION_SCHEMA = "openskydive.paired-publication.v2"
_TERMINAL_REASONS = {"closing", "stale_generation", "producer_stopped",
                     "producer_cancelled", "producer_fault"}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _time(value):
    _check(type(value) in (float, int) and math.isfinite(value) and value >= 0,
           "invalid publication timestamp")
    return value


def verify_publications(row):
    """Bind one disposition per completed reading when prospectively enabled.

    Legacy flag-only archives retain their original published-only shape. The
    v2 schema additionally permits the last completed reading to be explicitly
    unpublished at producer termination, and forbids closing publications under
    the integrated producer contract. Neither an unpublished result nor an
    incomplete/ambiguous audit is evidence of actual visibility or readiness.
    """
    enabled = row.get("publication_audit", False)
    _check(type(enabled) is bool, "invalid publication opt-in")
    if not enabled:
        _check(not any(k in row for k in ("publications", "publication_schema", "publication_audit_error")),
               "unannounced publication evidence")
        return None
    _check("publication_audit_error" not in row, "publication instrumentation outcome unknown")
    version = row.get("publication_schema")
    _check(("publication_schema" not in row) or version == PUBLICATION_SCHEMA,
           "unknown publication schema")
    v2 = version == PUBLICATION_SCHEMA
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
        _check(type(pub) is dict, "invalid publication fields")
        status = pub.get("status") if v2 else "published"
        fields = {"seq", "source", "generation", "fresh_generation", "closing"}
        if v2:
            fields.add("status")
        if status == "published":
            fields.add("published_at")
        elif v2 and status == "terminal_unpublished":
            fields.update(("terminal_at", "terminal_reason"))
        else:
            raise ValueError("invalid publication disposition")
        _check(set(pub) == fields, "invalid publication fields")
        terminal = status == "terminal_unpublished"
        if terminal:
            reason = pub["terminal_reason"]
            _check(i + 1 == len(readings) and type(reason) is str and reason in _TERMINAL_REASONS,
                   "unpublished result is not a terminal reading")
            _check((reason != "closing" or pub["closing"] is True)
                   and (reason != "stale_generation" or
                        (pub["closing"] is False and pub["generation"] != pub["fresh_generation"]))
                   and (reason != "producer_stopped" or
                        (pub["closing"] is False and pub["generation"] == pub["fresh_generation"])),
                   "unpublished terminal reason conflicts with disposition")
        seq, source = pub["seq"], pub["source"]
        generation, current = pub["generation"], pub["fresh_generation"]
        _check(type(seq) is int and type(source) is int and 0 < source <= seq
               and previous_seq < seq and type(generation) is int and type(current) is int
               and -1 <= generation <= current and current >= 0
               and type(pub["closing"]) is bool, "invalid publication identity")
        _check(not v2 or terminal or pub["closing"] is False,
               "v2 closing publication violates producer contract")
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
            _check(source < seq and source in result and
                   result[source].get("status", "published") == "published",
                   "cache source was not published")
        else:
            _check(source == seq, "fresh publication source mismatch")
        at = _time(pub["terminal_at"] if terminal else pub["published_at"])
        _check(previous_at <= at and _time(by_capture[source]["end"]) <= _time(reading["end"]) <= at,
               "publication/disposition precedes completion or prior publication")
        if not terminal and i + 1 < len(readings):
            _check(at <= _time(readings[i+1]["entry"]), "publication follows next encode entry")
        result[seq] = pub
        previous_at, previous_seq = at, seq
        previous_generation, closing_seen = current, pub["closing"]
    # Consumer observations must follow publication. A legacy closing or any
    # stale publication cannot be returned as fresh evidence.
    for consumed in row["reads"]:
        _check(type(consumed["seq"]) is type(consumed["source"]) is type(consumed["generation"]) is int,
               "non-integral consumer identity")
        pub = result.get(consumed["seq"])
        _check(pub is not None and pub.get("status", "published") == "published"
               and not pub["closing"]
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
        if pub.get("status", "published") != "published":
            continue
        stamp = Decimal(str(_time(pub["published_at"])))
        if (not pub["closing"] and pub["generation"] == pub["fresh_generation"]
                and stamp + Decimal("0.000001") < edge):
            return reading["seq"]
    return None
