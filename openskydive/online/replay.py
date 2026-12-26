"""Build a local HTML/PNG viewer for audited, versioned browser memory trials."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..paired.evidence import require, run_path
from ..recall import COMMANDS
from ..relay import APPS
from .archive import local


def timeline(row, k):
    tx, out = row["transactions"][k], row["outcomes"][k]
    actions = row["actions"]
    seq = tx["seq"]
    version = tx["version"]
    end = out["queries"][-1]["settled"]
    events = []

    def add(at, seq, ver, title, kind, data=None):
        events.append(
            {
                "at": at,
                "seq": seq,
                "version": ver,
                "title": title,
                "kind": kind,
                "data": data,
            }
        )

    for cmd in row["commands"]:
        if cmd["purpose"] == "receipt" or cmd["version"] < version or cmd["end"] > end:
            continue
        choice = (APPS + "–")[cmd["proposal"]]
        add(
            cmd["end"],
            cmd["seq"],
            cmd["version"],
            f"{COMMANDS[cmd['event']]} → {choice}",
            "command",
            cmd,
        )
    for attempt in row["attempts"]:
        if (
            attempt["owner"] >= version
            and attempt["at"] <= end
            and attempt["reason"] != "ready"
        ):
            add(
                attempt["at"],
                attempt["seq"],
                attempt["current"],
                "阻止派发 · " + attempt["reason"],
                "block",
                attempt,
            )
    for a in actions:
        if a["version"] < version or a["issue"] > end:
            continue
        label = {"save": "写入草稿", "page": "翻页", "open": "打开"}[a["kind"]]
        add(
            a["issue"],
            a["seq"],
            a["version"],
            label + " · " + a["goal"],
            "action",
            {
                key: a[key]
                for key in ("issue", "sent", "input", "kind", "goal", "seq", "version")
            },
        )
        if "draft_seq" in a:
            add(
                a["draft_at"],
                a["draft_seq"],
                version,
                "草稿 · Enter 已阻止" if a.get("interrupted") else "草稿 · 等待确认",
                "block" if a.get("interrupted") else "action",
                a["guards"],
            )
        for c in a["checks"]:
            if trace := c.get("comparison"):
                add(
                    trace["forward_at"],
                    c["seq"],
                    version,
                    "内容比对 · 前向结束",
                    "worker",
                    trace,
                )
            add(
                c["at"],
                c["seq"],
                a["version"],
                "画面复核 · " + c["verdict"],
                "check",
                c,
            )
    d = tx["delivery"]
    if d:
        a = actions[tx["ordinal"]]
        seq = a["checks"][-1]["seq"] if a["checks"] else a["draft_seq"]
        add(d["queued"], seq, version, "回执排队", "worker", d.get("redelivery"))
        add(
            d["start"],
            seq,
            version,
            "开始消费回执",
            "worker",
            {"receipt_publication_schema": d.get("receipt_publication_schema")},
        )
        if "computed" in d:
            add(d["computed"], seq, version, "候选记忆计算完成", "worker", d)
        add(
            d["end"],
            seq,
            version,
            "写入判定 · " + d["result"],
            "commit" if d["result"] == "committed" else "block",
            d,
        )
    else:
        add(out["settled"], seq, version, "未发起保存", "block")
    for q in row["queries"][2 * k : 2 * k + 2]:
        if q["version"] != row["commands"][q["first_command"]]["version"]:
            add(
                row["requests"][q["version"] - 1]["submitted_at"],
                q["initial_seq"],
                q["version"],
                "点击前再次改口",
                "revision",
            )
    if tx["revision"]:
        r = row["requests"][tx["revision"] - 1]
        revision = next(c for c in row["commands"] if c["version"] == tx["revision"])
        add(
            r["submitted_at"],
            revision["seq"],
            r["version"],
            "改口 · 原版本失效",
            "revision",
            r,
        )
    events.sort(key=lambda item: item["at"])
    require(events and events[-1]["at"] <= end, "event after job")
    return events


def review(row, summary):
    readings = {o["seq"]: o for o in row["readings"]}
    reads = {r["seq"]: r for r in row["reads"]}
    forwards = dict(
        zip(
            (o["seq"] for o in row["readings"] if o["reason"] != "cache"),
            row["timings"]["cpu_reader"],
            strict=True,
        )
    )
    shadow = {
        kind: {o["index"]: o for o in outputs}
        for kind, outputs in row["shadow"].items()
    }
    jobs = []
    result = summary["runs"][row["run"]]
    for i, tx in enumerate(row["transactions"]):
        events = timeline(row, i)
        for e in events:
            require(
                e["seq"] in reads and reads[e["seq"]]["end"] <= e["at"],
                "event before read",
            )
        pairs = [
            pair
            for pair in summary["pairs"]
            if row["run"] in pair["runs"] and pair["job"] == i
        ]
        queries = row["queries"][i * 2 : i * 2 + 2]
        commands = [q["command"] for q in queries]
        chain = []
        if tx["ordinal"] is not None:
            save = row["actions"][tx["ordinal"]]
            chain.append(["draft", save["draft_seq"]])
            chain.extend([c["verdict"], c["seq"]] for c in save["checks"])
        jobs.append(
            {
                **result["jobs"][i],
                "run": row["run"],
                "index": i,
                "seed": row["schedule"]["seed"],
                "work": row["schedule"]["work"],
                "backup": row["schedule"]["backup"],
                "goal": tx["goal"],
                "events": events,
                "receipt_chain": chain,
                "delivery": tx["delivery"],
                "outcome": row["outcomes"][i],
                "targets": result["targets"][i * 2 : i * 2 + 2],
                "decisions": [row["commands"][idx] for idx in commands],
                "shadow": {
                    kind: [lookup[idx] for idx in commands]
                    for kind, lookup in shadow.items()
                },
                "proposals": {
                    arm: value["proposed"][2 * i : 2 * i + 2]
                    for arm, value in result["arms"].items()
                },
                "pair": pairs[0] if pairs else None,
                "start": row["requests"][tx["version"] - 1]["submitted_at"],
            }
        )
    frames = {}
    scopes = (
        dict(zip(forwards, row["reader_affinity"], strict=True))
        if "reader_affinity" in row
        else {}
    )
    for seq, rd in reads.items():
        source = rd["source"]
        frames[seq] = {
            "frame": row["captures"][seq - 1],
            "source": row["captures"][source - 1],
            "prediction": readings[source],
            "published": readings[seq].get("published_at"),
            "signal_generation": readings[seq].get("signal_generation"),
            "signal_closing": readings[seq].get("signal_closing"),
            "reader_forward": forwards[source],
            "read": rd,
        }
        if scopes:
            frames[seq]["reader_affinity"] = scopes[source]
    shutdown = None
    if "producer_end" in row:
        end = row["producer_end"]
        shutdown = {
            **end,
            "session_end": row["end"],
            "probe": row.get("close_probe"),
            "published": sum("published_at" in x for x in row["readings"]),
            "read": len(reads),
            "discarded": [
                {"frame": row["captures"][seq - 1], "prediction": readings[seq]}
                for seq in end["unpublished"]
            ],
        }
    return {"jobs": jobs, "frames": frames, "shutdown": shutdown}


def export(name, package=False):
    folder = run_path(name)
    meta, rows, summary = local(name)
    runs = {row["run"]: review(row, summary) for row in rows}
    payload = {
        "id": name,
        "runs": runs,
        "passed": summary["passed"],
        "clicks": summary["clicks"],
        "queries": summary["queries"],
        "receipt_publication_schema": meta["manifest"].get(
            "receipt_publication_schema"
        ),
    }
    if "reader_affinity" in meta["manifest"]:
        payload["reader_affinity"] = meta["manifest"]["reader_affinity"]
    data = json.dumps(
        payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    require(html.count("/*REPLAY*/") == 1, "viewer placeholder")
    target = folder / "index.html"
    target.write_text(
        html.replace("/*REPLAY*/", data.replace("<", r"\u003c")),
        encoding="utf8",
        newline="\n",
    )
    keys = {
        frame[field]["rgb"]
        for r in runs.values()
        for frame in r["frames"].values()
        for field in ("frame", "source")
    }
    keys.update(
        d["frame"]["rgb"]
        for r in runs.values()
        if r["shutdown"]
        for d in r["shutdown"]["discarded"]
    )
    if package:
        archive = folder / f"{name}.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
            z.write(target, "index.html")
            for key in sorted(keys):
                rel = f"images/{key}.png"
                z.write(folder / rel, rel)
        with ZipFile(archive) as z:
            require(z.testzip() is None, "damaged replay")
    print(name, len(runs), "sessions", len(keys), "distinct images", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    for name in args.ids:
        export(name, args.zip)
