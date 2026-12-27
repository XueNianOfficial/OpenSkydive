"""Append-only call journal; equal files may share storage but calls never do."""

from hashlib import sha256
from re import fullmatch

from ..overlap.disclosure import strict_json
from ..page_study.archive import encoded
from ..paired.evidence import require

SUFFIX = {"rgb": ".rgb", "jpeg": ".jpg", "grid": ".f32"}


def path(folder, kind, key):
    require(
        kind in SUFFIX and type(key) is str and fullmatch("[0-9a-f]{64}", key),
        "unrecognized evidence file",
    )
    return folder / kind / (key + SUFFIX[kind])


def rows(file):
    with file.open("rb") as src:
        return [strict_json(line) for line in src]


def emit(file, row):
    file.write(encoded(row))
    file.flush()


class Store:
    def __init__(self, folder, stream):
        self.folder, self.stream = folder, stream
        self.seen = set()
        for kind in SUFFIX:
            (folder / kind).mkdir()

    def keep(self, kind, data):
        key = sha256(data).hexdigest()
        file = path(self.folder, kind, key)
        if (kind, key) in self.seen:
            require(file.read_bytes() == data, "different bytes for repeated content")
        else:
            with file.open("xb") as out:
                out.write(data)
            self.seen.add((kind, key))
        return key

    def event(self, *record):
        emit(self.stream, list(record))


def events(episodes):
    """Rebuild the ordered journal from complete episode records."""
    for row in episodes:
        spec = row["spec"]
        yield ["reset", spec, row["start"]]
        yield ["ready", spec["episode"], row["reset_return"], row["settle"]]
        for q in row["requests"]:
            key = [spec["episode"], q["index"]]
            yield ["before", key, q["snapshot_start"], q["pre"]]
            yield ["frame", q["B"]]
            yield ["choice", key, q["query_start"], q["point"], q["armed"]]
            if q["point"] is not None:
                yield ["dispatch", key, q["issue"], q["sent"]]
                yield ["paced", key, q["settle"]]
            yield ["frame", q["V"]]
            if q["effect"] is not None:
                yield ["effect", q["effect"]]
            yield ["after", key, q["settle"], q["post"], q["end"]]
        yield ["finished", spec["episode"], row["end"]]


def verify(folder, episodes):
    for name, expected in (
        ("episodes.jsonl", episodes),
        ("journal.jsonl", events(episodes)),
    ):
        with (folder / name).open("rb") as src:
            for line, row in zip(src, expected, strict=True):
                require(line == encoded(row), "missing, reordered or changed evidence")
