"""Offline comparison for force01. Private image access is opt-in and requires its own admission."""

import re
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import require
from .chain import directory
from .disclosure import sha as checked_hash
from .release import PUBLIC, inspect, privacy, stable_hash
from .store import blob, digest, read, sha, stable, write
from .supervise import FOLDER, contained

LOCAL = FOLDER.with_name("trace-raw-force01-replay")
METADATA = FOLDER.with_name("trace-raw-force01-timeline")
FORMAT = "openskydive.check_forward.replay.v1"
ARCHIVE = "force01.zip"
ENTRY = "index.html"
RECEIPT = "replay.json"
ASSET = re.compile(r"(images|checks)/([a-f0-9]{64})\.png")


def document(bundle, pin, *, pixels, synthetic):
    """The sole executable script is hash-pinned. Records occupy a separate inert block."""
    require(type(pixels) is type(synthetic) is bool, "missing replay provenance")
    privacy(bundle)
    payload = stable(
        {
            "bundle": bundle,
            "receipt": checked_hash(pin),
            "pixels": pixels,
            "synthetic": synthetic,
        }
    ).decode("utf8")
    payload = (
        payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    program = Path(__file__).with_name("viewer.js").read_text(encoding="utf8")
    require(
        "</script" not in program.lower()
        and "@@DATA@@" not in program
        and all(
            template.count(tag) == 1
            for tag in ("@@HASH@@", "@@PROGRAM@@", "@@DATA@@", "@@IMAGES@@")
        ),
        "invalid replay source",
    )
    signature = b64encode(sha256(program.encode("utf8")).digest()).decode("ascii")
    return (
        template.replace("@@HASH@@", signature)
        .replace("@@IMAGES@@", "file:" if pixels else "'none'")
        .replace("@@PROGRAM@@", program)
        .replace("@@DATA@@", payload)
        .encode("utf8")
    )


def images(bundle):
    """Only fully audited sessions can reference local assets. Failures keep their position."""
    sessions = set()
    for s in bundle["sessions"]:
        require(type(s["verified"]) is bool, "ambiguous replay audit")
        name = s["name"]
        require(
            type(name) is str
            and re.fullmatch(r"P(?:0[1-9]|1[0-2])[CF]", name)
            and name not in sessions,
            "unknown or repeated replay session",
        )
        sessions.add(name)
        if not s["verified"]:
            continue
        refs = set()
        for f in s["frames"]:
            key = checked_hash(f["rgb"])
            refs.add(("rgb", key, f"images/{key}.png"))
        for d in s["draws"]:
            rgb = checked_hash(d["rgb"])
            refs.add(("png", checked_hash(d["png"]), f"images/{rgb}.png"))
        for a in s["actions"]:
            for c in (*a["checks"], a["comparison_timeout"]):
                if c is not None and c["receipt"] is not None:
                    key = checked_hash(c["receipt"]["gray"])
                    refs.add(("gray", key, f"checks/{key}.png"))
        for kind, key, path in sorted(refs):
            yield name, kind, key, path


def unpack(png, shape, mode):
    from PIL import Image

    with Image.open(BytesIO(png)) as image:
        require(
            image.format == "PNG"
            and image.mode == mode
            and image.size == shape
            and not getattr(image, "is_animated", False),
            "unexpected replay image",
        )
        return image.tobytes()


def shape(path):
    match = ASSET.fullmatch(path)
    require(match, "invalid replay image name")
    # Receipt records two successive 240 × 144 planes, earlier one on top.
    size, mode = ((240, 288), "L") if match[1] == "checks" else ((960, 576), "RGB")
    return size, mode, match[2]


def lossless(path, raw):
    from PIL import Image

    size, mode, expected = shape(path)
    require(
        len(raw) == size[0] * size[1] * len(mode) and sha(raw) == expected,
        "different replay pixel identity",
    )
    memory = BytesIO()
    with Image.frombytes(mode, size, raw) as image:
        image.save(memory, format="PNG", compress_level=6)
    encoded = memory.getvalue()
    require(unpack(encoded, size, mode) == raw, "replay changed pixels")
    return encoded


def materialize(bundle, pin, *, pixels, synthetic, raw_root=None):
    """Metadata mode does not open any raw file or import an image library."""
    require(pixels == (raw_root is not None), "ambiguous asset source")
    members = {ENTRY: document(bundle, pin, pixels=pixels, synthetic=synthetic)}
    if pixels:
        contained(raw_root)
        for name, kind, key, path in images(bundle):
            folder = raw_root / name
            contained(folder)
            data = blob(folder, kind, key)
            size, mode, target = shape(path)
            raw = unpack(data, size, mode) if kind == "png" else data
            require(sha(raw) == target, "different captured or painted pixels")
            if path not in members:
                members[path] = lossless(path, raw)
    return dict(sorted(members.items()))


def store(folder, members, pin, *, pixels, synthetic):
    """Exclusive write. Even an interrupted directory cannot be silently replaced."""
    contained(folder)
    checked_hash(pin)
    require(
        type(pixels) is type(synthetic) is bool
        and ENTRY in members
        and all(name == ENTRY or (pixels and ASSET.fullmatch(name)) for name in members)
        and all(type(data) is bytes and data for data in members.values()),
        "unexpected replay member",
    )
    folder.mkdir(exist_ok=False)
    with ZipFile(folder / ARCHIVE, "x") as stream:
        for name in sorted(members):
            data = members[name]
            dest = folder / name
            if dest.parent != folder:
                dest.parent.mkdir(exist_ok=True)
            contained(dest.parent)
            with dest.open("xb") as output:
                output.write(data)
            info = ZipInfo(name)
            info.create_system = 0
            info.external_attr = 0o600 << 16
            stream.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return write(
        folder / RECEIPT,
        {
            "format": FORMAT,
            "evidence": pin,
            "pixels": pixels,
            "synthetic": synthetic,
            "zip": digest(folder / ARCHIVE),
            "members": {k: sha(v) for k, v in members.items()},
        },
    )


def verify(folder, bundle, pin, expected, *, pixels, synthetic):
    """Read the sealed copy and ZIP without extracting or accessing the collection."""
    require(type(pixels) is type(synthetic) is bool, "missing replay provenance")
    contained(folder)
    require(
        digest(folder / RECEIPT) == checked_hash(expected), "unbound replay receipt"
    )
    seal = read(folder / RECEIPT)
    names = {ENTRY}
    if pixels:
        names.update(path for _, _, _, path in images(bundle))
    require(
        set(seal) == {"format", "evidence", "synthetic", "pixels", "zip", "members"}
        and stable_hash(seal) == expected
        and type(seal["members"]) is dict
        and seal["format"] == FORMAT
        and seal["synthetic"] is synthetic
        and seal["pixels"] is pixels
        and seal["evidence"] == checked_hash(pin)
        and names == set(seal["members"])
        and seal["zip"] == digest(folder / ARCHIVE)
        and sha(document(bundle, pin, pixels=pixels, synthetic=synthetic))
        == seal["members"][ENTRY],
        "different replay data, program or assets",
    )
    dirs = {name.split("/")[0] for name in names if "/" in name}
    directory(folder, {ENTRY, ARCHIVE, RECEIPT, *dirs})
    for part in dirs:
        directory(
            folder / part,
            {name.split("/")[1] for name in names if name.startswith(part + "/")},
        )
    with ZipFile(folder / ARCHIVE) as stream:
        require(
            not stream.comment and stream.namelist() == sorted(names),
            "unlisted or repeated ZIP member",
        )
        for item in stream.infolist():
            name = item.filename
            path = folder / name
            contained(path)
            require(
                item.compress_type == ZIP_DEFLATED
                and not item.comment
                and not item.extra
                and item.orig_filename == name
                and item.create_system == 0
                and item.external_attr == 0o600 << 16
                and not item.flag_bits
                and item.file_size == path.stat().st_size
                and item.date_time == (1980, 1, 1, 0, 0, 0),
                "invalid replay entry",
            )
            raw = path.read_bytes()
            require(
                sha(raw) == checked_hash(seal["members"][name])
                and stream.read(item) == raw,
                "directory and ZIP differ",
            )
            if name != ENTRY:
                size, mode, key = shape(name)
                require(
                    sha(unpack(raw, size, mode)) == key,
                    "image differs from original RGB or gray",
                )
    require(
        digest(folder / RECEIPT) == expected
        and digest(folder / ARCHIVE) == seal["zip"],
        "replay changed during verification",
    )
    return {
        "members": len(names),
        "zip": seal["zip"],
        "receipt": expected,
        "pixels": pixels,
    }


def create(evidence_pin, *, private_pixels):
    """Separate authorized offline stage. No CLI, automatic browser launch or model call."""
    require(type(private_pixels) is bool, "explicit replay mode required")
    folder = LOCAL if private_pixels else METADATA
    contained(folder)
    require(not folder.exists(), "replay name consumed")
    bundle = inspect(PUBLIC, evidence_pin)
    options = {"pixels": private_pixels, "synthetic": False}
    members = materialize(
        bundle, evidence_pin, raw_root=FOLDER if private_pixels else None, **options
    )
    pin = store(folder, members, evidence_pin, **options)
    del members
    return verify(folder, bundle, evidence_pin, pin, **options)


def review(evidence_pin, replay_pin, *, private_pixels):
    """Check a previously created replay in place. A missing replay stays missing."""
    require(type(private_pixels) is bool, "explicit replay mode required")
    bundle = inspect(PUBLIC, evidence_pin)
    return verify(
        LOCAL if private_pixels else METADATA,
        bundle,
        evidence_pin,
        replay_pin,
        pixels=private_pixels,
        synthetic=False,
    )
