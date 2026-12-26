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


def verify_reading_entries(row, *, required=False):
    """Check the captured frame passed at entry, not the paced replacement.

    New v2 receipts must retain the actual entry ID/time. Legacy rows with no
    entry ID remain historical evidence; if any ID is supplied, it must bind.
    """
    readings = row["readings"]
    if not required and not any("entry_seq" in r for r in readings):
        return
    captures = {f["seq"]: f for f in row["captures"]}
    previous = 0
    for r in readings:
        entry_seq = r.get("entry_seq")
        _check(type(entry_seq) is int and type(r["seq"]) is int
               and previous < entry_seq <= r["seq"] and entry_seq in captures,
               "invalid reading entry identity")
        _check("entry" in r and "start" in r, "missing reading entry time")
        _check(_time(captures[entry_seq]["end"]) <= _time(r["entry"]) <= _time(r["start"]),
               "invalid reading entry chronology")
        previous = r["seq"]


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
    verify_reading_entries(row, required=v2)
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
        # A native pulse's observed_ms is sampled before context exit. It is
        # a lower bound for closing dispositions, not an exact closing stamp.
        if v2 and terminal and pub["closing"] and "observed_ms" in row:
            _check(at >= _time(row["observed_ms"]),
                   "terminal closing disposition precedes observation measurement cutoff")
        _check(previous_at <= at and _time(by_capture[source]["end"]) <= _time(reading["end"]) <= at,
               "publication/disposition precedes completion or prior publication")
        if not terminal and i + 1 < len(readings):
            _check(at <= _time(readings[i+1]["entry"]), "publication follows next encode entry")
        result[seq] = pub
        previous_at, previous_seq = at, seq
        previous_generation, closing_seen = current, pub["closing"]
    # A consumer and an attempted cache-source rejection both came through
    # live get(). Neither can refer to an observation that was never published.
    # A legacy closing or any stale publication cannot be returned by get().
    for label, records in (("consumer", row["reads"]), ("rejection", row.get("rejects", []))):
        for received in records:
            _check(type(received["seq"]) is type(received["source"]) is type(received["generation"]) is int,
                   f"non-integral {label} identity")
            pub = result.get(received["seq"])
            _check(pub is not None and pub.get("status", "published") == "published"
                   and not pub["closing"]
                   and pub["generation"] == pub["fresh_generation"] == received["generation"]
                   and pub["source"] == received["source"]
                   and pub["published_at"] <= _time(received["end"]),
                   f"{label} before/without valid publication")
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
