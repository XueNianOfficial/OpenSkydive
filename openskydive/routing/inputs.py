"""Join the two immutable public inputs. No producer, browser or model imports."""

import gzip
import json
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from ..demand import archive as page
from ..demand import evidence, timeline
from ..demand.timeline import ns
from .marker import Probe, Real, ordered, require, scan

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "bd1917488875601b5cb7cb8591e82340c0d2e282"
PROTOCOL = "198dda51126779d119c0a46ce33f9b10f73179f9"
DOCS = {
    "CHECK_ROUTING_PROTOCOL.md": "a56226e6157bcf2eef84d5f522c0ed8a17d4bdccd4f5143676c8ba7e4274728b",
    "CHECK_ROUTING_PROTOCOL.en.md": "64fd1c2884fa17694fd177eff55643d90ac7a77fe7449de69ddf4d48e4fea086",
}
DEMAND = "c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a"
PAGE = "8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7"


def sessions():
    """Only the page record reader is reused. Do not repeat window analysis."""
    for name, pin in DOCS.items():
        path = ROOT / "research" / name
        require(sha256(path.read_bytes()).hexdigest() == pin, "protocol changed")
    require(PAGE == page.ARCHIVE, "different page source")
    raw = page.OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == DEMAND, "different demand source")
    with gzip.GzipFile(fileobj=BytesIO(raw)) as src:
        top = json.loads(next(src), parse_float=Decimal)
        require(
            top["source_sha256"] == PAGE
            and top["format"] == page.FORMAT
            and top["protocol"] == page.PROTOCOL
            and top["primary"] == "V12"
            and top["clock"] == "original_session_ns",
            "different demand header",
        )
        count = 0
        for (key, row), line in zip(page.read(), src, strict=True):
            other = json.loads(line, parse_float=Decimal)
            require(
                all(
                    type(other[k]) is type(v) and other[k] == v for k, v in key.items()
                ),
                "session mismatch",
            )
            count += 1
            yield key, row, other
        require(count == 48, "wrong number of sessions")


def at_entry(readings, starts, ends):
    """Check both identities, including when pacing selected a different frame."""
    previous = 0
    for obs in readings:
        entry, final = obs.get("entry_seq"), obs["seq"]
        require(
            type(entry) is int
            and type(final) is int
            and previous < entry <= final <= len(starts)
            and "entry" in obs
            and ends[entry - 1] <= ns(obs["entry"]) <= ns(obs["start"])
            and ends[final - 1] <= ns(obs["start"]),
            "missing or unbound entry",
        )
        previous = final
        yield Probe(ns(obs["entry"]), "E", entry, starts[entry - 1])


def label(row):
    """Only project events. Do not expose final IDs or rejections to the scan."""
    starts, ends = timeline.capture_times(row["captures"])
    probes = [Probe(t, "T", i, starts[i - 1]) for i, t in enumerate(ends, 1)]
    probes.extend(at_entry(row["readings"], starts, ends))
    calls = []
    for read in row["reads"]:
        item = timeline.Call.parse(read)
        calls.append((item.start, item.end, item.after, item.minimum))
    real = [
        Real(ns(o["published_at"]), o["seq"], starts[o["seq"] - 1])
        for o in row["readings"]
        if "published_at" in o and o["reason"] != "cache"
    ]
    return scan(ordered(calls, real, probes, ns(row["producer_end"]["closing_at"])))


def shared(row, other):
    """Check provenance on both sides after causal marking, without a model."""
    sites = evidence.roles(row)
    obs, spans = evidence.observations(row)
    flags = evidence.flags(row, sites, obs, spans)
    calls, rejections, _ = timeline.calls(row["reads"], row["rejects"])
    require(
        ns(row["producer_end"]["closing_at"]) == other["closing"]
        and other["sites"] == {str(k): v for k, v in sites.items()}
        and other["rejects"] == [list(entry) for entry in rejections]
        and other["total"] == evidence.counts(flags, flags),
        "mismatched lifecycle, rejection, role or frame count",
    )
    for f, stored in zip(row["captures"], other["frames"], strict=True):
        i = f["seq"]
        require(
            stored
            == {
                "seq": i,
                "start": ns(f["start"]),
                "end": ns(f["end"]),
                "rgb": f["rgb"],
                "flags": [k for k, active in flags[i].items() if active],
                "observation": page.observation(obs.get(i), spans.get(i)),
            },
            "mismatched frame or prediction",
        )
    for r, saved, call in zip(row["reads"], other["calls"], calls, strict=True):
        require(
            {k: r[k] for k in ("seq", "source", "min_seq")}
            | {k: ns(r[k]) for k in ("start", "end", "boundary", "after")}
            == saved
            and (sites[r["seq"]] == "check") == (call.minimum > 0)
            and r["seq"] == r["source"],
            "different call, role or actual cached consumption",
        )
    for a, saved in zip(row["actions"], other["actions"], strict=True):
        require(
            saved
            == {"kind": a["kind"], "issue": ns(a["issue"]), "sent": ns(a["sent"])},
            "different action",
        )
    return flags, rejections
