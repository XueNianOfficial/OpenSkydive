"""Verify the sealed snap04 Edge measurements offline, without browser or weights."""

import argparse
import base64
import gzip
import json
import re
import subprocess
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, pairwise
from statistics import median

from ..duplex.device_overlap_audit import typed_equal
from ..online.publication_study import raw_digest
from ..online.reader_plan import git_digests
from ..overlap.disclosure import fields, fingerprint, strict_json
from ..overlap.proof import private
from ..paired import ROOT
from ..paired.evidence import digest, require, run_path, write
from ..paired.exposure import MAX_GAP_NS, stamp_ns
from ..relay.evaluate import percentiles
from ..studio.capture import decode
from ..transient import channels, pixels
from ..transient.consumption_archive import numbers, stamp
from ..transient.report import timing
from . import admission as cold_gate
from . import breakdown, probe, snap_paths, snap_proof
from .page import AUTOMATION, FLAGS
from .timeline import LIMIT

REVISION = "3862b2a2eac8501615b644f2e24ffdc4859e05a9"
SOURCES = "2b6723e4c3affa81b115ab099f31c941afede1b234a27c2f9e6a64b6382a168f"
CONFIG = "e730aa49b5e387f39c30b88270e4fef3bf7050d4bbdc698196c942388c5652a2"
FILES = "2f899022c468a0357053630c0ab58654bb6e2f22d2372ccc86b87599ac7505f1"
COMPLETION = "4a5bb831e2035ecd8e397e11a91d3aaff608d121e54a37607b1e0dd5ccfb7fa8"
RAW = "d7eb04a43f2b475401d514cea7eb19df69b641f1e763e4bdf1b3cba3a436192c"
REPORT = "780ff03458534cff4d50b10aa4bbfcecae6a8137cba3a9b29c9052f7c43f5807"
EDGE = "159.0.4402.78"
ARCHIVE = ROOT / "research" / "capture"
FORMAT = "openskydive.snap04.development.v1"
CONTRASTS = tuple(combinations(FLAGS, 2))


def paths():
    return ARCHIVE / "snap04.jsonl.gz", ARCHIVE / "snap04.json"


def audit_git():
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REVISION, "openskydive"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    files = git_digests(REVISION, [name for name in names if name.endswith(".py")])
    original = {
        k: v for k, v in files.items() if k != "openskydive/capture_study/probe.py"
    }
    require(
        len(files) == 394
        and fingerprint(files) == SOURCES
        and git_digests(REVISION, probe.PLAN)
        == git_digests(probe.BASE, probe.PLAN)
        == probe.PLAN
        and fingerprint(original) == probe.FROZEN
        and git_digests(probe.BASE, original) == original,
        "wrong snap04 sources or baseline",
    )
    frozen = {
        f"openskydive/{p}.py": original[f"openskydive/{p}.py"]
        for p in (
            "capture_study/instrument",
            "capture_study/breakdown",
            "capture_study/timeline",
            "paired/pulse",
            "paired/record",
            "studio/capture",
            "relay/environment",
            "relay/desk",
            "paired/hardware",
            "transient/consumption_run",
            "transient/pixels",
            "transient/channels",
        )
    }
    require(
        git_digests("071db26561c4864b85662c0e0fb3f0b0c9decd97", frozen) == frozen
        and git_digests(
            "4fbc118e8bb3e8394249a8df418af4605b781794",
            [*frozen, "openskydive/capture_study/page.py"],
        ).items()
        <= original.items(),
        "capture or scoring changed since snap01",
    )


def admission(telemetry, cold, outer):
    """Check samples locally; publish summaries and only threshold flags for the cold run."""
    fields(telemetry, ("start", "end", "checks", "samples", "active_ms"))
    fields(cold, ("time", "at"))
    start, ready, end = (
        stamp(t) for t in (telemetry["start"], cold["time"], telemetry["end"])
    )
    require(
        stamp(snap_proof.OPEN) <= stamp(outer["start"])
        and (stamp(outer["stop"]) - stamp(outer["start"])).total_seconds() > 250
        and stamp(outer["start"])
        <= start
        < ready
        < end
        <= stamp(outer["end"])
        < stamp(outer["stop"])
        == stamp(snap_proof.CUTOFF)
        and numbers([telemetry["active_ms"]])
        and 0 < telemetry["active_ms"] <= 55000
        and (ready - start).total_seconds() <= 180
        and type(outer["outer_status"]) is int
        and outer["outer_status"] == 0
        and outer["revision"] == REVISION,
        "unverified private launch",
    )
    readings = telemetry["samples"]
    count = cold["at"]
    require(
        type(count) is int
        and 2 <= count <= len(readings)
        and all(len(s) == 6 and numbers(s) and s[1] <= 100 for s in readings)
        and all(a[0] < b[0] for a, b in pairwise(readings)),
        "telemetry order",
    )
    good = []
    for i, sample in enumerate(readings[:count]):
        if (
            sample[1] > 15
            or sample[3] < 20480
            or (i and sample[0] - readings[i - 1][0] > 3)
        ):
            good.clear()
        else:
            good.append(sample)
    require(
        good
        and good[-1][0] - good[0][0] >= 30
        and 0 <= (ready - start).total_seconds() - good[-1][0] <= 3,
        "invalid cold admission",
    )
    checks = telemetry["checks"]
    cursor = count - 1
    last_at = -1
    for check, item in zip(checks, probe.schedule(), strict=True):
        fields(check, ("run", "age_ms", "sample"))
        values = check["sample"]
        require(
            check["run"] == item["run"]
            and len(values) == 5
            and numbers([check["age_ms"], *values])
            and check["age_ms"] <= 3000
            and values[2] >= 12288
            and values[3] < 85,
            "lost request admission",
        )
        for i in range(cursor, len(readings)):
            observed = readings[i][0] + check["age_ms"] / 1000
            if observed >= last_at and typed_equal(values, readings[i][1:]):
                cursor, last_at = i, observed
                break
        else:
            raise ValueError("sample not found in order")
    return {
        "start": telemetry["start"],
        "ready": cold["time"],
        "end": telemetry["end"],
        "cold_samples": count,
        "samples": len(readings),
        "active_ms": telemetry["active_ms"],
        "cold_max_busy_pct": max(s[1] for s in good),
        "valid_tail_seconds": round(good[-1][0] - good[0][0], 6),
        "cold_min_free_mib": min(s[3] for s in good),
        "checks": len(checks),
        "max_age_ms": max(c["age_ms"] for c in checks),
        "min_free_mib": min(c["sample"][2] for c in checks),
        "max_temperature": max(c["sample"][3] for c in checks),
        "outer_status": 0,
    }


def local_images(folder, rows):
    public = pixels.check_images(rows, folder)
    planes = channels.read_channels(rows, folder)
    payloads = {}
    for row in rows:
        if not row["spans"]:
            continue
        for f, s in zip(row["captures"], row["spans"], strict=True):
            key = s["jpeg"]
            require(re.fullmatch("[a-f0-9]{64}", key), "unknown payload")
            if key not in payloads:
                raw = (folder / "jpeg" / (key + ".jpg")).read_bytes()
                rgb = decode(base64.b64encode(raw))
                require(sha256(raw).hexdigest() == key, "JPEG digest mismatch")
                payloads[key] = (len(raw), sha256(rgb).hexdigest())
            require(payloads[key] == (s["bytes"], f["rgb"]), "JPEG decode mismatch")
    require(
        {p.name for p in (folder / "jpeg").iterdir()} == {k + ".jpg" for k in payloads}
        and {p.name for p in (folder / "images").iterdir()}
        == {f["rgb"] + ".png" for r in rows for f in r["captures"]},
        "unexpected image inventory",
    )
    return public, planes


def originals():
    folder = run_path(probe.NAME)
    completed = private(folder / "complete.json")
    files = {
        p.name: digest(p) for p in folder.glob("*.json") if p.name != "complete.json"
    }
    logs = ROOT / "artifacts/agent2-publication-checks"
    outer = private(logs / "snap04-outer.json")
    probe_log = logs / "snap04-precheck.log"
    output = logs / "snap04-parent.log"
    require(
        digest(probe_log) == outer["preflight_sha"]
        and probe_log.read_text(encoding="utf8").strip() == CONFIG
        and digest(output) == outer["stdout_sha"]
        and output.read_text(encoding="utf8").splitlines()[-1]
        == "snap04 complete " + FILES
        and digest(folder / "complete.json") == outer["completion"] == COMPLETION
        and fingerprint(files) == FILES == outer["files"]
        and files == completed["files"],
        "changed original bytes",
    )
    rows = [private(folder / (s["run"] + ".json")) for s in probe.schedule()]
    require(
        output.read_text(encoding="utf8").splitlines()[:-1]
        == [f"{row['run']} {len(row['captures'])}" for row in rows],
        "incomplete outer log",
    )
    public, planes = local_images(folder, rows)
    telemetry = private(folder / "telemetry.json")
    cold = private(folder / "admitted.json")
    return {
        "format": FORMAT,
        "manifest": private(folder / "manifest.json"),
        "admission": admission(telemetry, cold, outer),
        "cold": cold_gate.project(telemetry["samples"][: cold["at"]]),
        "supervision": snap_proof.originals(),
        "complete": completed,
        "pixels": public,
        "channels": planes,
    }, rows


def group_summary(values):
    return {k: timing([q[k] for q in values]) for k in values[0]}


def compare(left, right):
    """Match seed, duration and window. Count misses before taking timing differences."""
    require(left.keys() == right.keys() and left, "incomplete capture pairs")
    all_pairs = [(left[k], right[k]) for k in left]
    pairs = [
        (x, y) for x, y in all_pairs if abs(x["exposure"] - y["exposure"]) <= MAX_GAP_NS
    ]

    def contrast(rows):
        def stage(name):
            differences = []
            wins = [0] * 4
            for x, y in rows:
                a, b = x[name], y[name]
                if a is not None and b is not None:
                    differences.append(b - a)
                wins[
                    2 * int(a is None or a >= LIMIT) + int(b is None or b >= LIMIT)
                ] += 1
            return {
                "timely_both_left_right_neither": wins,
                "both_returned": len(differences),
                "median_right_minus_left_ms": median(differences) / 1e6
                if differences
                else None,
            }

        return {
            "n": len(rows),
            **{key: stage(key) for key in ("first_match", "second_match")},
        }

    return {"all": contrast(all_pairs), "within_1_5_ms": contrast(pairs)}


def score(rows, table):
    events = {}
    groups = defaultdict(dict)
    for row in rows:
        if row["kind"] != "pulse":
            continue
        values = breakdown.changes(row, table[str(row["seed"])])
        events[row["run"]] = values
        group = groups[row["arm"]]
        for e in values:
            key = (row["duration_ms"], row["seed"], e["index"])
            require(key not in group, "duplicate pulse")
            group[key] = e
    return {
        "events": events,
        "changes": {
            arm: {
                str(ms): breakdown.summarize(
                    [v for k, v in group.items() if ms == "all" or k[0] == ms]
                )
                for ms in ("all", 40, 75)
            }
            for arm, group in groups.items()
        },
        "paired": {f"{y}-{x}": compare(groups[x], groups[y]) for x, y in CONTRASTS},
    }


def analyze(rows):
    stages = defaultdict(list)
    by_block = defaultdict(dict)
    controls = defaultdict(lambda: defaultdict(list))
    browsers = {}
    layouts = {}
    n = 0
    for item, r in zip(probe.schedule(), rows, strict=True):
        fields(
            r,
            (
                *item,
                "edge",
                "automation",
                "headless",
                "switches",
                "expected_centers",
                "windows",
                "background_at",
                "stop",
                "drained",
                "spans",
                "captures",
            ),
        )
        require(
            typed_equal(item, {k: r[k] for k in item})
            and r["automation"] is True
            and r["headless"] is True
            and r["edge"] == EDGE
            and r["switches"] == list(FLAGS[item["arm"]])
            and len(r["expected_centers"]) == 2
            and all(
                len(pair) == 2
                and all(
                    type(c) is int and 28 <= c <= bound - 28
                    for c, bound in zip(pair, (960, 576), strict=True)
                )
                for pair in r["expected_centers"]
            ),
            "unrecognized run or browser",
        )
        arm, kind = item["arm"], item["kind"]
        require(
            browsers.setdefault(str(item["block"] + 1), r["switches"]) == r["switches"]
            and layouts.setdefault(str(item["seed"]), r["expected_centers"])
            == r["expected_centers"]
            and r["expected_centers"][0] != r["expected_centers"][1],
            "inconsistent observed switches or stimulus layout",
        )
        captures = r["captures"]
        require(captures and len(captures) <= probe.BOUND, "invalid capture count")
        n += len(captures)
        times = breakdown.durations(
            captures, r["spans"], timed=kind in ("pulse", "timed")
        )
        require(
            stamp_ns(captures[-1]["start"])
            <= stamp_ns(r["stop"])
            <= stamp_ns(r["drained"])
            and stamp_ns(captures[-1]["end"]) <= stamp_ns(r["drained"]),
            "bad final frame",
        )
        if kind == "pulse":
            stages[arm].extend(times)
            by_block[str(item["block"] + 1)][str(r["duration_ms"])] = group_summary(
                times
            )
        else:
            require(
                r["windows"] == []
                and r["background_at"] is None
                and len(captures) >= (4 if kind == "warm" else 12),
                "incomplete static control",
            )
            if kind != "warm":
                controls[arm][kind].extend(x["total"] for x in times[1:12])
    return {
        "captures": n,
        "observed_switches": browsers,
        "distinct_rgb": len({f["rgb"] for r in rows for f in r["captures"]}),
        "distinct_jpeg": len({s["jpeg"] for r in rows for s in r["spans"]}),
        "timed": sum(len(r["spans"]) for r in rows),
        "arms": {arm: group_summary(v) for arm, v in stages.items()},
        "by_block": dict(by_block),
        "static": {
            arm: {
                "plain": timing(v["plain"]),
                "timed": timing(v["timed"]),
                "paired_delta_ms_p50_p95": percentiles(
                    [(b - a) / 1e6 for a, b in zip(v["plain"], v["timed"], strict=True)]
                ),
            }
            for arm, v in controls.items()
        },
    }


def verify(meta, rows, *, git=False):
    fields(
        meta,
        (
            "format",
            "manifest",
            "complete",
            "admission",
            "pixels",
            "channels",
            "cold",
            "supervision",
        ),
    )
    cfg = meta["manifest"]
    complete = meta["complete"]
    fields(complete, ("files", "imports"))
    imports = complete["imports"]
    require(
        type(imports) is list
        and all(
            type(p) is str
            and re.fullmatch(r"openskydive/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", p)
            for p in imports
        )
        and sorted(set(imports)) == imports
        and all(
            f"openskydive/capture_study/{n}.py" in imports
            for n in ("probe", "page", "instrument", "breakdown")
        ),
        "invalid import receipt",
    )
    if git:
        git_digests(REVISION, imports)
    files = complete["files"]
    require(
        meta["format"] == FORMAT
        and fingerprint(cfg) == CONFIG
        and cfg["revision"] == REVISION
        and cfg["sources"] == SOURCES
        and cfg["plan"] == probe.PLAN
        and cfg["common"] == AUTOMATION
        and cfg["requested"] == {k: list(v) for k, v in FLAGS.items()}
        and typed_equal(cfg["schedule"], probe.schedule())
        and raw_digest(complete) == COMPLETION
        and fingerprint(files) == FILES
        and files.keys()
        == {
            "admitted.json",
            "telemetry.json",
            "manifest.json",
            *(i["run"] + ".json" for i in probe.schedule()),
        }
        and raw_digest(cfg) == files["manifest.json"]
        and all(
            raw_digest(r) == files[i["run"] + ".json"]
            for r, i in zip(rows, probe.schedule(), strict=True)
        ),
        "unrecognized snap04 evidence",
    )
    if git:
        audit_git()
    proof = meta["admission"]
    fields(
        proof,
        (
            "start",
            "ready",
            "end",
            "cold_samples",
            "samples",
            "active_ms",
            "cold_max_busy_pct",
            "valid_tail_seconds",
            "cold_min_free_mib",
            "checks",
            "max_age_ms",
            "min_free_mib",
            "max_temperature",
            "outer_status",
        ),
    )
    require(
        stamp(snap_proof.OPEN)
        < stamp(proof["start"])
        < stamp(proof["ready"])
        < stamp(proof["end"])
        < stamp(snap_proof.CUTOFF)
        and numbers(v for k, v in proof.items() if k not in ("start", "ready", "end"))
        and type(proof["outer_status"])
        is type(proof["cold_samples"])
        is type(proof["checks"])
        is type(proof["samples"])
        is int
        and 2 <= proof["cold_samples"] <= proof["samples"]
        and 0 < proof["active_ms"] <= 55000
        and sum(stamp_ns(r["drained"]) for r in rows) <= stamp_ns(proof["active_ms"])
        and proof["cold_max_busy_pct"] <= 15
        and (stamp(proof["ready"]) - stamp(proof["start"])).total_seconds() <= 180
        and proof["valid_tail_seconds"] >= 30
        and proof["cold_min_free_mib"] >= 20480
        and proof["checks"] == len(rows)
        and proof["outer_status"] == 0
        and proof["min_free_mib"] >= 12288
        and proof["max_age_ms"] <= 3000
        and proof["max_temperature"] < 85
        and raw_digest({"time": proof["ready"], "at": proof["cold_samples"]})
        == files["admitted.json"],
        "unrecognized admission",
    )
    cold = cold_gate.summarize(meta["cold"])
    require(
        cold["first_eligible"] is not None
        and len(meta["cold"]) == proof["cold_samples"]
        and cold["longest_eligible_inclusive_sample_range"][1] == len(meta["cold"])
        and abs(cold["longest_eligible_seconds"] - proof["valid_tail_seconds"])
        <= 0.00000051
        and meta["cold"][-1][0] < 180 * cold_gate.SECOND,
        "changed cold streak",
    )
    screens = snap_proof.verify(meta["supervision"], proof)
    used = defaultdict(set)
    for row in rows:
        used[str(row["seed"])].update(f["rgb"] for f in row["captures"])
    primary = meta["pixels"]
    require(
        primary.keys() == used.keys()
        and all(primary[k].keys() == v for k, v in used.items()),
        "unmatched images",
    )
    for images in primary.values():
        for p in images.values():
            fields(p, ("site_l1_sums", "state"))
            require(
                typed_equal(p["state"], pixels.judge(p["site_l1_sums"])),
                "invalid state",
            )
    alternate = channels.states(primary, meta["channels"])
    stats = score(rows, primary)
    secondary = score(rows, alternate)
    return {
        "scope": cfg["scope"],
        "admission": proof,
        "cold": cold,
        "screens": screens,
        **analyze(rows),
        **stats,
        "diagnostics": snap_paths.diagnostics(rows, stats["events"]),
        "unclassified": {
            name: sum(
                table[str(r["seed"])][f["rgb"]]["state"] is None
                for r in rows
                for f in r["captures"]
            )
            for name, table in (("pooled", primary), ("six_planes", alternate))
        },
        "six_planes_same": typed_equal(primary, alternate)
        and typed_equal(stats, secondary),
        "six_planes": None if typed_equal(stats, secondary) else secondary,
    }


def encoded(meta, rows):
    """Prepare the deterministic JSONL bytes before opening either public file."""
    buf = BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as out:
        for obj in (meta, *rows):
            data = json.dumps(
                obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            out.write(data + b"\n")
    return buf.getvalue()


def study(*, create=False, local=False, git=False):
    raw, report = paths()
    if create:
        require(not raw.exists() and not report.exists(), "archive exists")
        m, rows = originals()
        stats = verify(m, rows, git=True)
        payload = encoded(m, rows)
        result = {"archive_sha256": sha256(payload).hexdigest(), **stats}
        require(
            result["archive_sha256"] == RAW and raw_digest(result) == REPORT,
            "projection differs from reviewed evidence",
        )
        with raw.open("xb") as f:
            f.write(payload)
        write(report, result)
    require(
        digest(raw) == RAW and digest(report) == REPORT,
        "unrecognized published archive",
    )
    with gzip.open(raw, "rb") as f:
        meta = strict_json(next(f))
        rows = [strict_json(line) for line in f]
    stats = verify(meta, rows, git=git)
    require(
        typed_equal(private(report), {"archive_sha256": digest(raw), **stats}),
        "result changed",
    )
    if local or create:
        old, original = originals()
        require(
            typed_equal(old, meta) and typed_equal(original, rows), "originals changed"
        )
    return meta, rows, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("create", "local", "git"):
        parser.add_argument("--" + arg, action="store_true")
    meta, rows, data = study(**vars(parser.parse_args()))
    print(
        "verified",
        probe.NAME,
        len(rows),
        data["captures"],
        data["timed"],
        data["six_planes_same"],
    )
    for arm, t in data["arms"].items():
        events = data["changes"][arm]["all"]
        print(
            arm,
            t["total"],
            events["first_status"],
            events["first_match"],
            events["second_match"],
        )
    print(*map(digest, paths()))
