"""Recover only what the loop actually exposed to one live receipt validation."""

from operator import itemgetter

from . import require
from .ledger import VISIBLE, ns


def prefix(rows, n, stamp, low, high):
    """A count settles equal stamps. Neither endpoint can contradict that count."""
    require(
        type(n) is int
        and 0 <= n <= len(rows)
        and low <= high
        and (not n or stamp(rows[n - 1]) <= high)
        and (n == len(rows) or stamp(rows[n]) >= low),
        "impossible evidence prefix",
    )
    return rows[:n]


def revision(journal, version):
    """Submissions, retained commands, save expectations and earlier state exchanges."""
    # No other writer can start until consume returns. Commands lost at the
    # synchronous exchange never entered j.commands. A receipt command itself
    # does not advance the state a second time.
    return (
        version
        + sum(
            c["version"] <= version and c["purpose"] != "receipt"
            for c in journal["commands"]
        )
        + sum(
            a["version"] <= version and a["kind"] == "save" for a in journal["actions"]
        )
        + sum(
            t["version"] < version
            and t["delivery"] is not None
            and t["delivery"]["result"] == "committed"
            for t in journal["transactions"]
        )
    )


def snapshot(journal, captures, tx, event):
    """Exclude future events, future invalidations and the post-drain lifecycle."""
    size = event["visible"]
    now = event["journal_at"]
    k, version = tx["ordinal"], tx["version"]
    require(
        set(size) == set(VISIBLE)
        and all(type(size[field]) is int and size[field] >= 0 for field in VISIBLE)
        and event["terminal"] is False
        and type(k) is int
        and k >= 0
        and event["action"] == k == tx["delivery"]["ordinal"]
        and tx["delivery"]["version"] == version
        and event["version"] == size["requests"] == version
        and type(event["revision"]) is int
        and event["revision"] == revision(journal, version)
        and tx["receipt_at"]
        <= tx["delivery"]["queued"]
        <= tx["delivery"]["start"]
        <= now
        <= tx["delivery"]["end"]
        and size["actions"] == k + 1
        and size["boundaries"] == 2 * (k + 1),
        "different live ticket owner or lifecycle",
    )
    live = {
        key: journal[key]
        for key in ("run", "format", "publication", "publication_lifecycle")
    }
    for name, field in (
        ("requests", "submitted_at"),
        ("actions", "issue"),
        ("boundaries", "at"),
        ("readings", "end"),
        ("reads", "end"),
        ("receipts", "end"),
    ):
        live[name] = prefix(journal[name], size[name], itemgetter(field), now, now)
    request = live["requests"][-1].copy()
    require(
        request["version"] == version
        and not request.get("error")
        and request["submitted_at"]
        <= request["registered_at"]
        <= live["actions"][k]["issue"]
        <= now
        and (request["invalidated_at"] is None or now <= request["invalidated_at"]),
        "receipt validated outside registration",
    )
    request.pop("end", None)
    request["invalidated_at"] = None
    live["requests"][-1] = request
    require(
        all(
            "published_at" in r and r["end"] <= r["published_at"] <= now
            for r in live["readings"]
        ),
        "unpublished or future validation evidence",
    )
    # The captures in Actor.evidence are a copy made synchronously between
    # receipt_at and queued. A newer forward can finish during the candidate.
    live["captures"] = prefix(
        captures,
        size["captures"],
        lambda f: f["end"],
        tx["receipt_at"],
        tx["delivery"]["queued"],
    )
    return live


def inspect_ticket(live, tx):
    """Rejoin only the live prefix. No torch, weights or terminal producer record.

    VisionAudit has already proved generation transitions, latest consumption
    and signal order in the full session. This pass additionally requires the
    sources, returns and comparisons to have existed at this particular use.
    """
    action = live["actions"][-1]
    issue, sent = live["boundaries"][-2:]
    require(
        live["format"] == "openskydive.online.v1"
        and live["publication"] is live["publication_lifecycle"] is True
        and "producer_end" not in live
        and action["version"] == issue["version"] == sent["version"] == tx["version"]
        and action["kind"] == "save"
        and action["goal"] == tx["goal"]
        and issue["phase"] == "issue"
        and sent["phase"] == "sent"
        and live["requests"][-1]["registered_at"]
        <= issue["at"]
        <= sent["at"]
        <= tx["receipt_at"]
        and (issue["at"], sent["at"]) == (action["issue"], action["sent"]),
        "receipt identity or action boundary changed",
    )
    if action.get("interrupted"):
        return "interrupted", ()
    require(
        not action.get("timed_out")
        and issue["at"] < action["draft_at"] < sent["at"] <= tx["receipt_at"]
        and action["draft_seq"] > action["seq"],
        "incomplete or untimely ticket",
    )
    captures = {f["seq"]: f for f in live["captures"]}
    observations = {o["seq"]: o for o in live["readings"]}
    reads = {(r["seq"], r["min_seq"]): r for r in live["reads"]}
    require(
        len(captures) == len(live["captures"])
        and len(observations) == len(live["readings"])
        and len(reads) == len(live["reads"]),
        "ambiguous ticket evidence",
    )
    proof = []
    previous = 0
    floor = issue["at"]
    generation = issue["generation"]
    for n in range(len(action["checks"]) + 1):
        if n == 0:
            seq, deadline, earliest = (
                action["draft_seq"],
                action["draft_at"],
                issue["at"],
            )
        else:
            check = action["checks"][n - 1]
            seq, deadline, earliest = check["seq"], check["at"], sent["at"]
            is_last = n == len(action["checks"])
            probs = check["raw"]
            require(
                not check.get("interrupted")
                and check["verdict"] == ("accept" if is_last else "wait")
                and len(probs) == 3
                and all(type(x) is float and 0 <= x <= 1 for x in probs)
                and abs(sum(probs) - 1) < 0.001
                and floor <= deadline <= tx["receipt_at"],
                "broken accepted wait chain",
            )
            if probs.index(max(probs)) != (0 if is_last else 1):
                return "verdict", tuple(proof)
        require((seq, previous) in reads, "return absent from validation prefix")
        r = reads[seq, previous]
        src = r["source"]
        require(
            previous < src <= seq
            and src in observations
            and seq in observations
            and generation <= r["generation"]
            and earliest <= r["after"] <= r["boundary"]
            and ns(floor) - 501 <= ns(r["start"]) <= ns(r["end"]) <= ns(deadline) + 501
            and r["after"] <= r["start"],
            "missing or stale validation observation",
        )
        source, result = observations[src], observations[seq]
        require(
            src == source["source"] == result["source"]
            and source["reason"] == "normal"
            and (result["reason"] == "cache") == (seq != src)
            and r["boundary"] <= source["source_start"] == result["source_start"]
            and source["published_at"] <= result["published_at"] <= r["end"]
            and (src == seq or source["published_at"] <= result["entry"])
            and (not proof or proof[-1][0] <= source["entry"]),
            "unproven live publication or original source",
        )
        signals = []
        for reading in (source, result):
            key, entry = reading["seq"], reading["entry_seq"]
            last_encoded = max((s for s in observations if s < key), default=0)
            require(
                max(previous, last_encoded) < entry <= key
                and entry in captures
                and key in captures
                and 0
                <= captures[entry]["start"]
                <= captures[entry]["end"]
                <= reading["entry"]
                <= reading["start"]
                and captures[src]["start"]
                <= captures[key]["start"]
                <= captures[key]["end"]
                <= reading["start"]
                <= reading["end"]
                <= reading["published_at"]
                and captures[src]["start"] == reading["source_start"]
                and reading["generation"]
                == reading["signal_generation"]
                == r["generation"]
                and reading["signal_closing"] is False,
                "signal or capture absent at validation",
            )
            signals.append(
                (
                    key,
                    entry,
                    reading["entry"],
                    reading["start"],
                    reading["end"],
                    reading["published_at"],
                    reading["generation"],
                    captures[entry]["start"],
                    captures[entry]["end"],
                    captures[key]["start"],
                    captures[key]["end"],
                )
            )
        scores = source["scores"]
        require(
            len(scores) == 29 and all(type(x) is float and 0 <= x <= 1 for x in scores),
            "invalid ticket scores",
        )
        proof.append(
            (
                result["published_at"],
                tuple(signals),
                r["start"],
                r["end"],
                tuple(scores),
            )
        )
        foreground = [i for i, p in enumerate(scores[13:25]) if p >= 0.5]
        if foreground != [ord(tx["goal"]) - ord("A")]:
            return "foreground", tuple(proof)
        previous, generation, floor = seq, r["generation"], deadline
        if n == 0:
            require(generation <= sent["generation"], "draft after sent generation")
            if not action["checks"] or action["checks"][-1]["verdict"] != "accept":
                return "not_accepted", tuple(proof)
            generation, floor = sent["generation"], sent["at"]
    comparisons = [
        c
        for c in live["receipts"]
        if ns(r["end"]) <= ns(c["start"]) <= ns(c["end"]) <= ns(floor) + 501
    ]
    require(
        len(comparisons) == 1
        and 0 <= comparisons[0]["mismatch"] == action["checks"][-1]["mismatch"] < 0.5
        and all(read["generation"] <= generation for read in live["reads"]),
        "comparison missing, changed or superseded",
    )
    return None, tuple(proof)


def verify_validations(journal, captures, tx, events):
    """A new producer result may append between checks. It cannot repair an earlier prefix."""
    d = tx["delivery"]
    prior = proof = None
    require(len(events) <= 2, "unexpected staging pass")
    for n, event in enumerate(events):
        live = snapshot(journal, captures, tx, event)
        reason, identity = inspect_ticket(live, tx)
        if prior is not None:
            require(
                events[0]["id"] < event["id"]
                and events[0]["journal_at"] <= event["journal_at"]
                and all(live[key] == prior[key] for key in prior if key != "readings")
                and live["readings"][: len(prior["readings"])] == prior["readings"]
                and proof == identity
                and reason is None,
                "changed evidence between validations",
            )
        elif reason is not None:
            require(
                n == 0
                and len(events) == 1
                and d["result"] == reason
                and not {
                    "gate_logits",
                    "candidate_logits",
                    "worker_start",
                    "computed",
                    "worker_end",
                }
                & d.keys(),
                "incorrect receipt rejection",
            )
            return
        prior, proof = live, identity
    gate, candidate = "gate_logits" in d, "candidate_logits" in d
    require(
        bool(events) == gate
        and (not candidate or gate)
        and (
            (not events and d["result"] == "obsolete")
            or (
                len(events) == 1
                and d["result"] == ("obsolete" if candidate else "visual_gate")
            )
            or (
                len(events) == 2
                and candidate
                and d["result"] in ("committed", "obsolete")
            )
        ),
        "gate skipped, missing validation or impossible consumer result",
    )
