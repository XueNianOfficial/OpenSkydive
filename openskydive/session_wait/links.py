"""Check each receipt append on both absolute monotonic and UTC clocks."""

from dataclasses import asdict
from datetime import datetime, timedelta
from json import loads

from ..check_forward.chain import utc
from .accounting import NAMES
from .binding import Link
from .interval import nonnegative, require
from .streams import line, valid_pin


class Chain:
    """The completed append is timed after the caller's durable write returns."""

    def __init__(self, manifest, *, send, now, wall):
        require(
            valid_pin(manifest) and all(map(callable, (send, now, wall))),
            "missing manifest or chain writer",
        )
        self._root = manifest
        self._send, self._now, self._wall = send, now, wall
        self._links = []
        self._last_wall = None
        self._valid = True

    @property
    def entries(self):
        return tuple(self._links)

    @property
    def prior(self):
        return self._links[-1].receipt if self._links else self._root

    @property
    def last_wall(self):
        """The last confirmed receipt append, before its timestamp marker was sent."""
        require(self._valid and self._links, "missing confirmed link clock")
        return self._last_wall

    def _append(self, value):
        data = line(value)
        n = self._send(data)
        require(type(n) is int and n == len(data), "incomplete chain append")

    def link(self, index, prior, receipt):
        require(self._valid, "previously damaged chain")
        self._valid = False
        require(
            nonnegative(index)
            and index == len(self._links) < len(NAMES)
            and prior == self.prior
            and valid_pin(receipt)
            and receipt != self._root
            and all(receipt != k.receipt for k in self._links),
            "repeated or unrelated receipt",
        )
        self._append(["receipt", index, prior, receipt])
        item = Link(index, prior, receipt, self._now())
        require(
            not self._links or item.at > self._links[-1].at,
            "reversed receipt clock",
        )
        stamp = self._wall()
        require(
            type(stamp) is datetime
            and stamp.utcoffset() == timedelta(0)
            and (self._last_wall is None or stamp >= self._last_wall),
            "reversed or missing link UTC",
        )
        self._append(["linked", asdict(item), stamp.isoformat()])
        self._links.append(item)
        self._last_wall = stamp
        self._valid = True
        return item


def timed(raw, manifest):
    """Read the independent append stream; the exit list is checked separately."""
    require(type(raw) is bytes and valid_pin(manifest), "missing raw chain")
    lines = raw.splitlines(keepends=True)
    require(len(lines) % 2 == 0 and len(lines) <= 2 * len(NAMES), "incomplete chain")
    prior = manifest
    seen = {prior}
    items = []
    for i in range(len(lines) // 2):
        first, second = lines[2 * i : 2 * i + 2]
        item = loads(second)
        require(
            type(item) is list
            and len(item) == 3
            and type(item[1]) is dict
            and type(item[2]) is str,
            "invalid link marker",
        )
        link = Link(**item[1])
        stamp = utc(item[2])
        require(
            first == line(["receipt", i, prior, link.receipt])
            and second == line(["linked", asdict(link), stamp.isoformat()])
            and link.index == i
            and link.prior == prior
            and link.receipt not in seen
            and (not items or (link.at > items[-1][0].at and stamp >= items[-1][1])),
            "ambiguous chain order, identity or write",
        )
        prior = link.receipt
        seen.add(prior)
        items.append((link, stamp))
    return tuple(items)


def recover(raw, manifest):
    """Project into the original binding API only after checking both clocks."""
    return tuple(link for link, _ in timed(raw, manifest))
