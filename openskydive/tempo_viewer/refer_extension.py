"""Optional C extension for the existing single-file Tempo viewer."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKET = HERE.parents[1] / "research/refer_evidence/replay/refer.json.gz"
DIGEST = "4ea36232e3d04320c339bafe77e1b3ed653678bfb556d2895aa74384a186ddc6"


def extend(template, read_packed):
    data = read_packed(PACKET, DIGEST)
    rows = json.loads(gzip.decompress(data))
    samples = rows["samples"]
    if (rows["schema"] != "refer-viewer-v1" or len(samples) != 8
            or sum(len(x["lanes"]) * 12 for x in samples) != 5232):
        raise ValueError("Incomplete Refer replay packet")
    # The default A/B artifact stays byte-stable. Install C only on explicit request.
    blocks = {
        "</style>": (HERE/"refer.css").read_text(encoding="utf8") + "\n</style>",
        "</main>": (HERE/"refer.html").read_text(encoding="utf8") + "\n</main>",
        "  const box=$('quick')": "  refer.addTab(tabs)\n  const box=$('quick')",
        "  const revisionId=++revision": "  refer.hide()\n  const revisionId=++revision",
        "function help() {": "function help() {\n  if (refer.active) return refer.guide()",
        "language=!language; localize(); setupCase()":
            "language=!language; localize(); if (refer.active) refer.render(); else setupCase()",
        "    if (e.key==='ArrowLeft') jumpTo(tick-1)":
            "    if (refer.active) return refer.key(e)\n    if (e.key==='ArrowLeft') jumpTo(tick-1)",
        "function fromHash() {":
            "function fromHash() {\n  const ref=/^#C(?:-(\\d{1,3}))?$/i.exec(location.hash)\n"
            "  if (ref) return refer.open(Number(ref[1]||5))",
        "start().catch(problem)": (HERE/"refer.js").read_text(encoding="utf8") + "\nstart().catch(problem)",
    }
    for anchor, text in blocks.items():
        if template.count(anchor) != 1:
            raise ValueError(f"Unexpected extension point {anchor!r}")
        template = template.replace(anchor, text)
    if template.count("@@REFER_DATA@@") != 1:
        raise ValueError("Missing additional Refer payload")
    return template.replace("@@REFER_DATA@@", base64.b64encode(data).decode())
