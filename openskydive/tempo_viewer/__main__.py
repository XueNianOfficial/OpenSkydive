"""Rebuild the single-file offline viewer using only Python's standard library."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT / "research" / "tempo_evidence" / "replay"
DATA = EVIDENCE / "tempo.json.gz"
OUT = ROOT / "artifacts" / "tempo" / "viewer" / "index.html"
DIGEST = "f92e7c3d669604b005cc4126c7e40cdcae8e99c8c8f4e77802f638c8f603307e"


def packed(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected replay packet {path.name}")
    return data


def build(*, with_refer=False):
    data = packed(DATA, DIGEST)
    rows = json.loads(gzip.decompress(data))
    if (rows["schema"] != "tempo-viewer-v1" or len(rows["A"]) != 10 or len(rows["B"]) != 144
            or any(len(case["branches"]) != 8 or any(len(v) != 4 for v in case["branches"].values())
                   for case in rows["B"])):
        raise ValueError("Incomplete viewer packet")
    encoded = base64.b64encode(data).decode()
    template = (HERE / "viewer.html").read_text(encoding="utf8")
    if template.count("@@TEMPO_DATA@@") != 1:
        raise ValueError("Unexpected viewer template")
    for key, filename in (("@@TEMPO_STYLE@@", "viewer.css"), ("@@TEMPO_JS@@", "viewer.js")):
        if template.count(key) != 1:
            raise ValueError(f"Missing {key}")
        source = (HERE / filename).read_text(encoding="utf8").strip()
        template = template.replace(key, source)
    if with_refer:
        from .refer_extension import extend
        template = extend(template, packed)
    return template.replace("@@TEMPO_DATA@@", encoded).encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--with-refer", action="store_true", help="Include the selected Refer dialogue replays")
    args = ap.parse_args()
    data = build(with_refer=args.with_refer)
    if args.verify_only:
        if args.output.read_bytes() != data:
            raise ValueError("Supplied HTML differs from the offline rebuild")
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as f:
            f.write(data)
    print(f"OpenSkydive · {len(data):,} bytes · SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
