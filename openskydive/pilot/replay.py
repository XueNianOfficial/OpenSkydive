"""Offline viewer for recorded policy observations, no web server needed."""

import json
from pathlib import Path

from . import ACTIONS, OUT

LABELS = (
    "查找库存",
    "按可用数量预留",
    "关闭超时提示并重试",
    "按单号和版本检索",
    "打开凭证",
    "读取封签码与站点，进入调度台",
    "选择站点，填写封签码",
    "填写封签码并申请撤回",
    "确认请求",
    "等待后台处理",
    "查看改派后的新通知",
    "申请释放库存",
    "查找撤单凭证",
    "查找签收回执",
    "发起归档",
    "归入撤单记录",
    "归入签收记录",
    "结束操作",
)


def main():
    root = OUT / "live"
    episodes = {}
    for path in sorted(root.glob("*/episode.json")):
        row = json.loads(path.read_text())
        episodes[path.parent.name] = {
            k: row[k] for k in ("scenario", "seed", "success", "trace", "stride")
        }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    template = template.replace("/*EPISODES*/", json.dumps(episodes))
    template = template.replace(
        "/*LABELS*/", json.dumps(dict(zip(ACTIONS, LABELS, strict=True)))
    )
    (root / "index.html").write_text(template, encoding="utf8")


if __name__ == "__main__":
    main()
