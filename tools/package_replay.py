"""Package only Atlas's isolated test frames and the offline viewer."""

import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts" / "atlas" / "live"
OUT = BASE.parent / "OpenSkydive-Atlas-replay.zip"


def package():
    data = json.loads(
        (ROOT / "research" / "atlas_results.json").read_text(encoding="utf8")
    )
    files = ["index.html"]
    for run in data["checks"] + data["tasks"]:
        name = run["name"]
        if not re.fullmatch(r"(?:rail|bar|orbit)-(?:[0-9]{2}|memory|redirect)", name):
            raise ValueError(name)
        files.extend(f"{name}/{i:03d}.png" for i in range(len(run["steps"])))
    if len(files) != len(set(files)):
        raise ValueError("Duplicate frame")
    with ZipFile(OUT, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            local = BASE / path
            if not local.resolve().is_relative_to(BASE.resolve()):
                raise ValueError(path)
            archive.writestr(path, local.read_bytes())
    with ZipFile(OUT) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive check failed")
    print(OUT, len(files) - 1, "frames", sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
