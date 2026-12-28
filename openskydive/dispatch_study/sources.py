"""Join eligible frames and consumed sources in a previously verified projection."""

from bisect import bisect_right

from .clocks import differences, live, number, one, ordered, require


def acquisition(f):
    start, end = number(f["start_ns"]), number(f["end_ns"])
    journal_start, journal_end = number(f["frame_start"]), number(f["frame_end"])
    ordered(journal_start, journal_end)
    first, last = start - journal_start, end - journal_end
    require(abs(first) <= 1 and abs(last) <= 1, "capture calibration")
    spans = differences(
        start,
        {
            "before_cdp": f["start"],
            "cdp": f["cdp_end"],
            "before_decode": f["decode_start"],
            "decode": f["decode_end"],
            "after_decode": f["returned"],
            "finish": end,
        },
    )
    require(
        None not in spans.values()
        and sum(spans.values()) + first - last == journal_end - journal_start,
        "incomplete host acquisition",
    )
    return {"host_minus_journal": [first, last], "host_spans": spans}


def disposition(t, q, guards):
    """Separate absent returns, denied returns and expiry after a granted return."""
    ordered(t["work"], q["after"], q["start"], q["exit"], t["handled"])
    matches = [g for g in guards if g["point"] == "return" and g["call"] == q["id"]]
    if q["raw"] is None:
        require(
            not matches
            and q["error"] in ("TimeoutError", "CancelledError")
            and not {"frame", "source", "read", "returned", "classified"} & q.keys(),
            "unwitnessed return",
        )
        use = "aborted"
    else:
        guard = one(matches, "return permission")["permission"]
        ordered(
            q["exit"],
            q["returned"],
            guard["at"],
            guard["finished"],
            q["classified"],
            t["handled"],
        )
        require(q["error"] is None and number(q["read"]) >= 0, "invalid return")
        use = "available"
        if guard["reasons"]:
            use = "discard" if q["purpose"] in ("initial", "reread") else "cleanup"
    valid = use == "available" and live(t, q["classified"])
    strict = valid and q["frame"] == q["source"]
    require(
        q["use"] == use
        and q["valid"] is valid
        and q["strict"] is strict
        and q["effective"] == (q["exit"] if valid else None)
        and q["used"] == q.get("source")
        and q["effective_source"] == (q["source"] if valid else None),
        "inconsistent read disposition",
    )
    return "expired_after_grant" if use == "available" and not valid else use


class Sources:
    """The frame index is one-based. The journal begins at its offset from T0."""

    def __init__(self, session):
        self.offset = number(session["journal_offset"])
        self.closing = number(session["producer_end"]["closing_at"])
        self.ends, self.floors = [], [self.offset]
        previous = self.offset
        for i, g in enumerate(session["generations"], 1):
            ordered(previous, g["start"], g["end"])
            require(
                number(g["number"]) == i
                and self.floors[-1] <= number(g["boundary"]) <= g["end"],
                "bad generation",
            )
            self.ends.append(g["end"])
            self.floors.append(g["boundary"])
            previous = g["end"]
        self.frames = {}
        self.signals = []
        last_host = last_frame = last_signal = self.offset
        for seq, f in enumerate(session["frames"], 1):
            require(number(f["seq"]) == seq, "broken frame sequence")
            ordered(last_host, f["start_ns"], f["end_ns"])
            ordered(last_frame, f["frame_start"], f["frame_end"])
            last_host, last_frame = f["end_ns"], f["frame_end"]
            self.frames[seq] = f
            o = f["output"]
            if o is None:
                continue
            require(number(o["seq"]) == seq, "wrong output frame")
            if "published_at" in o:
                at = o["published_at"]
                ordered(last_signal, o["entry"], o["start"], o["end"], at)
                require(
                    o["signal_closing"] is False
                    and number(o["signal_generation"]) == self.generation(at),
                    "inconsistent publication",
                )
                self.signals.append((at, seq))
                last_signal = at

    def generation(self, at):
        return bisect_right(self.ends, number(at))

    def eligible(self, f, q):
        o = f["output"]
        if o is None or o["reason"] != "normal" or "published_at" not in o:
            return False
        at = o["published_at"]
        gen = self.generation(max(q["start"], at))
        return (
            number(o["source"]) == f["seq"]
            and at <= q["exit"]
            and at < self.closing
            and number(o["generation"]) == o["signal_generation"] == gen
            and f["frame_start"]
            == number(o["source_start"])
            >= max(q["after"], self.floors[gen])
        )

    def candidates(self, q):
        minimum = number(q["minimum"])
        require(minimum >= 0, "invalid frame floor")
        candidates = []
        for k in range(minimum + 1, len(self.frames) + 1):
            f = self.frames[k]
            if f["frame_end"] > q["exit"]:
                break
            if f["frame_start"] >= q["after"]:
                candidates.append(f)
        real = [f["seq"] for f in candidates if self.eligible(f, q)]
        first = candidates[0] if candidates else None
        after = next(
            (f["seq"] for f in candidates if f["frame_end"] >= q["start"]), None
        )
        require(
            q["first"] == (first["seq"] if first else None)
            and q["first_after"] == after
            and q["first_real"] == (real[0] if real else None),
            "candidate or publication disagreement",
        )
        return first, real

    def publication(self, q, raw, *, rejected):
        """A rejected delivery clears the frame floor but fails the source floor."""
        frame, source = number(raw["seq"]), number(raw["source"])
        end = number(raw["end"])
        seq = bisect_right(self.signals, (end, len(self.frames))) - 1
        require(
            seq >= 0
            and self.signals[seq][1] == frame
            and q["start"] <= end <= q["exit"]
            and end < self.closing
            and 0 < source <= frame
            and q["minimum"] < frame
            and (source <= q["minimum"]) is rejected,
            "nonlatest, absent or stale source",
        )
        used, delivered = self.frames[source], self.frames[frame]["output"]
        original = used["output"]
        gen = self.generation(end)
        floor = max(q["after"], self.floors[gen])
        require(
            original is not None
            and original["reason"] == "normal"
            and number(original["source"]) == number(delivered["source"]) == source
            and original["source_start"] == used["frame_start"]
            and number(original["published_at"]) <= delivered["published_at"]
            and (delivered["reason"] == "cache") == (frame != source)
            and number(raw["min_seq"]) == q["minimum"]
            and number(raw["start"]) == q["start"]
            and number(raw["after"]) == q["after"]
            and number(raw["boundary"]) == floor <= used["frame_start"]
            and delivered["source_start"] == used["frame_start"]
            and number(raw["generation"])
            == gen
            == original["generation"]
            == original["signal_generation"]
            == delivered["generation"]
            == delivered["signal_generation"],
            "read provenance",
        )
        return used, delivered

    def rejected(self, q):
        result = []
        previous, last = q["start"], q["minimum"]
        for r in q["rejections"]:
            used, delivered = self.publication(q, r, rejected=True)
            frame = self.frames[delivered["seq"]]
            ordered(previous, r["end"])
            require(
                last < frame["seq"]
                and frame["rejected"] == q["id"]
                and frame["entry"]["result"] == frame["seq"]
                and frame["entry"]["call"] == r["marked_call"]
                and frame["entry"]["cache"]["changed"] is False
                and r["result"] == q.get("source")
                and r["entry_to_reject"] == r["end"] - frame["entry"]["at"],
                "unbound rejected reuse",
            )
            previous, last = r["end"], frame["seq"]
            result.append(
                {
                    "frame": last,
                    "source": used["seq"],
                    "at": previous,
                    "marked_call": r["marked_call"],
                    "same_call": r["marked_call"] == q["id"],
                    "to_raw_return": q["exit"] - previous if q["raw"] else None,
                    "to_valid_return": q["exit"] - previous if q["valid"] else None,
                }
            )
        return result

    def consumed(self, q, real):
        raw = q["raw"]
        frame, source = number(q["frame"]), number(q["source"])
        used, delivered = self.publication(q, raw, rejected=False)
        require(
            raw["seq"] == frame
            and raw["source"] == source
            and raw["end"] == q["exit"]
            and source in real
            and used["source_read"] == q["id"],
            "read provenance",
        )
        original = used["output"]
        key = number(original["entry_seq"])
        require(1 <= key <= source, "invalid encoder entry")
        entry = self.frames[key]["entry"]
        require(
            entry is not None
            and number(entry["entry_seq"]) == key
            and entry["at"] == original["entry"]
            and number(entry["result"]) == number(entry["source"]) == source,
            "result without original entry",
        )
        ordered(self.frames[key]["frame_end"], entry["at"], original["start"])
        worker = original["worker"]
        ordered(
            used["frame_end"],
            original["start"],
            worker["start"],
            worker["end"],
            original["end"],
            original["published_at"],
            delivered["published_at"],
            q["exit"],
        )
        return used, delivered

    def inspect(self, row, q, guards):
        t = row["times"]
        purpose = q["purpose"]
        require(
            q["request"] == row["request"]
            and q["version"] == row["version"]
            and purpose in ("initial", "reread", "draft", "verify"),
            "wrong call owner",
        )
        use = disposition(t, q, guards)
        command = purpose in ("initial", "reread")
        if command:
            require(
                q["action"] is q["check"] is None
                and q["minimum"] == 0
                and not q["rejections"],
                "invalid command read",
            )
        else:
            require(q["action"] in row["actions"], "unbound action read")
        first, real = self.candidates(q)
        output = first["output"] if first else None
        published = self.frames[real[0]]["output"] if real else None
        view = {
            "call": q["id"],
            "purpose": purpose,
            "use": use,
            "valid": q["valid"],
            "strict": q["strict"],
            "after": q["after"],
            "entry": q["start"],
            "exit": q["exit"],
            "classified": q.get("classified"),
            "error": q["error"],
            "first": q["first"],
            "first_after": q["first_after"],
            "first_real": q["first_real"],
            "first_capture": first["end_ns"] if first else None,
            "first_signal": published["published_at"] if published else None,
            "first_unencoded": output is None if first else None,
            "first_real_unused": real[0] != q.get("source") if real else None,
            "unused_publications": [k for k in real if k != q.get("source")],
            "rejections": self.rejected(q),
            "source": q.get("source"),
            "frame": q.get("frame"),
        }
        if purpose == "initial":
            require(
                t.get("read_entry") == q["start"]
                and t.get("first_capture") == view["first_capture"]
                and t.get("first_signal") == view["first_signal"]
                and t.get("read") == q["effective"],
                "initial endpoint disagreement",
            )
        if q["raw"] is None:
            return view
        used, delivered = self.consumed(q, real)
        if not command:
            return view
        # Encoder entry can precede the replacement frame. Only the actual
        # source's capture and forward belong to the additive path.
        o = used["output"]
        ends = {
            "read_request": q["after"],
            "await_candidate": first["frame_start"],
            "to_source": used["frame_start"],
            "capture": used["frame_end"],
            "to_reader": o["worker"]["start"],
            "reader": o["worker"]["end"],
            "publish": o["published_at"],
            "to_delivery": delivered["published_at"],
            "return": q["exit"],
        }
        previous = self.frames.get(first["seq"] - 1)
        crossed = bool(
            previous and previous["frame_start"] < q["after"] < previous["frame_end"]
        )
        split = {"next_start": first["frame_start"]}
        if crossed:
            split = {"remaining": previous["frame_end"], **split}
        view.update(
            ends=ends,
            entry_seq=o["entry_seq"],
            encoder_entry=o["entry"],
            replaced=o["entry_seq"] != used["seq"],
            reused=used["seq"] != q["frame"],
            straddler=previous["seq"] if crossed else None,
            await_parts=differences(q["after"], split),
            **acquisition(used),
        )
        ordered(*ends.values())
        return view
