"""Private append-only files. No deserialization of Python objects or external paths."""

import hashlib
import json
import os
import re

from . import require

KINDS = ("rgb", "jpeg", "png", "grid", "gray")


def stable(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(stable(value))


def digest(path):
    require(path.is_file() and not path.is_symlink(), "missing regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    content = stable(value) + b"\n"
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(content)


def read(path):
    require(path.is_file() and not path.is_symlink(), "missing evidence")
    data = path.read_bytes()
    decoded = json.loads(data)
    require(stable(decoded) + b"\n" == data, "ambiguous or noncanonical record")
    return decoded


def blob_path(folder, kind, key):
    require(
        kind in KINDS and re.fullmatch("[a-f0-9]{64}", key), "invalid blob identity"
    )
    path = folder / "raw" / kind
    require(path.resolve() == folder.resolve() / "raw" / kind, "redirected evidence")
    return path / key


class Store:
    """One instance per new session. Duplicate references point to identical bytes."""

    def __init__(self, folder):
        self.folder = folder
        self.inventory = {k: {} for k in KINDS}
        (folder / "raw").mkdir()
        for kind in KINDS:
            (folder / "raw" / kind).mkdir()

    def keep(self, kind, data):
        key = sha(data)
        files = self.inventory[kind]
        if key not in files:
            path = blob_path(self.folder, kind, key)
            with path.open("xb") as stream:
                stream.write(data)
            files[key] = len(data)
        else:
            require(files[key] == len(data), "inconsistent blob length")
        return key


def blob(folder, kind, key):
    path = blob_path(folder, kind, key)
    require(path.is_file() and not path.is_symlink(), "missing blob")
    data = path.read_bytes()
    require(sha(data) == key, "changed blob")
    return data


def verify_files(folder, inventory):
    root = folder / "raw"
    require(
        set(inventory) == set(KINDS) == {p.name for p in root.iterdir()},
        "wrong raw folders",
    )
    for kind, index in inventory.items():
        require(
            {p.name for p in (root / kind).iterdir()} == set(index),
            "wrong blob inventory",
        )
        for key, size in index.items():
            path = blob_path(folder, kind, key)
            require(
                type(size) is int
                and path.stat().st_size == size > 0
                and digest(path) == key,
                "changed raw evidence",
            )
