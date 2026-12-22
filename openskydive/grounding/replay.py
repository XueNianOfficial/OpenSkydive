"""Reuse the desktop player with the actual screenshot behind each click."""

import json

from . import OUT, ROLES, ROOT

LABELS = (
    "收件箱",
    "库存",
    "资料库",
    "调度台",
    "搜索框",
    "预留数量",
    "预留库存",
    "释放库存",
    "打开文件",
    "选择文件",
    "移动归档",
    "北岸站",
    "东港站",
    "松林站",
    "南湾站",
    "封签码",
    "确认按钮",
    "归档目录",
    "选择批次",
)


def main():
    root = OUT / "replay"
    data = {}
    for path in sorted(root.glob("*/trace.json")):
        row = json.loads(path.read_text())
        clicks = [a[1] for a in row["actions"] if a[0] == "click"]
        trace = []
        for i, point in enumerate(clicks):
            p = row["points"][i]
            if p["point"] != point or not (path.parent / f"{i:02d}.png").exists():
                raise ValueError(path)
            trace.append({**p, "skill": p["role"]})
        data[path.parent.name] = {
            "scenario": row["scenario"],
            "seed": row["seed"],
            "success": row["success"],
            "trace": trace,
        }
    html = (ROOT / "openskydive/pilot/viewer.html").read_text(encoding="utf8")
    html = html.replace("/*EPISODES*/", json.dumps(data)).replace(
        "/*LABELS*/", json.dumps(dict(zip(ROLES, LABELS, strict=True)))
    )
    (root / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
