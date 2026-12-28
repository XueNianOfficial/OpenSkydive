"""One explicit, offline stage of a new desktop policy reproduction."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FORMAL = "2dca5c0458177608c9cd210f45d936f8ce7abbee39c996a99afec9b885b719be"
SOURCE = "54f11226968ac5d9a44a42e2b3a4b32695a82c9679301695c6871ec31383ea25"
PACKAGE = "6bb547a5d5d323cec1a467f994e1c68bdcbcf1bbc52732e0587e98123d3b534a"
PAIRED = "4124e42a39b451514daa749f7bc8e7451a49e946c3a662ceed9c053f698141a6"
PROTOCOL = "64340a6761d48ffd443ff9287855cfc05b879efd9461e2617f941bbed4f5eba2"
HISTORY = "863a878235ec346cfac56833b8908e097c1386f25c5074cbd5cf7d31f31cdf8a"
# Source files from evaluator revision 8809e21820c6f0ebb55407d979051965083d52b9.
EVALUATOR = {
    "desktop_eval": "37637cae50922c2054d14084b43fb6cf979b3be2a57adf61934e33da17c6f408",
    "desktop_eval_audit": "b4475e354d5b97993c6fd61204b7a041211309ce49cad574c16a0b9845cd3b22",
    "desktop_eval_capture": "73f1595a191ed9985f8b28e4e7712584a08456f20dca3993de990896475c749b",
    "desktop_eval_data": "81e72c2d16b37d3fffcd564dbdffb23c0b579b777cfba64fa48c91215352dc48",
    "desktop_eval_history": "bc60985c1247fe2e273f746a18dbd36a365de6e6fa697ac7ecae18f81c1b5ed2",
    "desktop_eval_latency": "bfeaac2dade2f89a054d9b02602e988a3dbee502413e51a12de3179cda13297d",
    "desktop_eval_metrics": "43cfa67943b4ae760adb59b6a47d270dce63b091fda42a6f357f9dfc0afcaf7f",
    "desktop_eval_protocol": "a2c5fccb894c768baf6a6a50c9c559c0957ff4a03cfd9a2e677fb29e937eae0b",
    "desktop_eval_score": "19286319e9b4e610f00adfb47fada80f67a359cbd7673733b0ffa2c5fc0bd71f",
}
EVAL_STAGES = ("seal", "audit", "capture", "score", "recount", "history-capture",
               "history-score", "latency")
STAGES = ("init", "register", "check", "train", "report", "verify", "dev", "pairs",
          "bench", *EVAL_STAGES)
ORIGIN = "new-local-reproduction-v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def private_root(value):
    require(not str(value).replace("\\", "/").startswith("//"), "use a local study directory")
    root = Path(os.path.abspath(value))
    require(not root.drive.startswith("\\\\"), "use a local study directory")
    require(root != root.parent and not root.is_relative_to(REPO)
            and not REPO.is_relative_to(root), "use a private directory outside the checkout")
    for part in (*reversed(root.parents), root):
        check_node(part)
    require(root.is_dir(), "create the private study directory first")
    return root


def check_node(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    require(not reparse and (stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)), "linked or nonregular input")


def under(base, relative):
    """Only fixed, local paths. Reject links and junctions in every component."""
    path = base
    for part in relative.split("/"):
        require(re.fullmatch(r"[a-zA-Z0-9_.-]+", part) and part not in (".", ".."),
                "invalid relative component")
        path = path / part
        check_node(path)
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locked_bytes(path, expected):
    with path.open("rb") as stream:
        data = stream.read(2**20 + 1)
    require(len(data) <= 2**20 and hashlib.sha256(data).hexdigest() == expected,
            "source or registration mismatch: " + path.name)
    return data


def load(path):
    return json.loads(path.read_bytes())


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def create(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def methods(folder):
    spec = json.loads(locked_bytes(under(folder, "formal-v1.json"), FORMAL))
    source = json.loads(locked_bytes(under(folder, "source-v1.json"), SOURCE))
    require(spec["source_sha256"] == SOURCE and len(spec["runs"]) == 12, "wrong study")
    return spec, source


def project_files(spec, source, *, evaluation=False, paired=False):
    files = {"openskydive/__init__.py": PACKAGE}
    files.update({"openskydive/" + name: h for name, h in source.items()})
    files.update({"openskydive/desktop_policy/" + name: h
                  for name, h in spec["evaluation_code"].items()})
    if evaluation:
        files.update({"tools/" + name + ".py": h for name, h in EVALUATOR.items()})
    if paired:
        files["tools/desktop_reproduction/paired.py"] = PAIRED
    return files


def verify_sources(files, repo=REPO):
    for name, expected in files.items():
        locked_bytes(under(repo, name), expected)


def initialize(root):
    spec, source = methods(HERE)
    verify_sources(project_files(spec, source))
    folder = under(root, "policy")
    folder.mkdir()
    for name, pin in (("formal-v1.json", FORMAL), ("source-v1.json", SOURCE)):
        create(folder / name, locked_bytes(under(HERE, name), pin))
    create(folder / "reproduction.json", encode({"origin": ORIGIN, "runner": digest(Path(__file__))}))
    print("fresh registration", FORMAL, SOURCE)


def check_methods(root):
    folder = under(root, "policy")
    spec, source = methods(folder)
    marker = load(under(folder, "reproduction.json"))
    require(marker == {"origin": ORIGIN, "runner": digest(Path(__file__))},
            "different reproduction runner")
    return spec, source


class LockedLoader(SourceFileLoader):
    """Compile the verified bytes directly, including when a stale .pyc exists."""
    def __init__(self, name, path, pin):
        super().__init__(name, str(path))
        self.pin = pin

    def get_code(self, fullname):
        return self.source_to_code(locked_bytes(Path(self.path), self.pin), self.path)


class LockedProject:
    """Resolve project imports from the trusted checkout only, without touching sys.path."""
    def __init__(self, files):
        self.mapping = {k.removesuffix(".py").removesuffix("/__init__").replace("/", "."): (k, v)
                        for k, v in files.items()}

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] not in ("openskydive", "tools"):
            return None
        if fullname in ("tools", "tools.desktop_reproduction"):
            return ModuleSpec(fullname, loader=None, is_package=True)
        require(fullname in self.mapping, "project module outside the source lock")
        name, pin = self.mapping[fullname]
        file = under(REPO, name)
        return spec_from_file_location(fullname, file, loader=LockedLoader(fullname, file, pin))


@contextmanager
def imports(files):
    require(not any(k.split(".")[0] in ("openskydive", "tools") for k in sys.modules),
            "start a fresh isolated Python process")
    finder = LockedProject(files)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def invoke(module, *args):
    """One in-process module call. No shell, script path or user-selected executable."""
    original = sys.argv
    try:
        sys.argv = [module, *map(str, args)]
        importlib.import_module(module).main()
    finally:
        sys.argv = original


def check_data_paths(root, *, holdout=False):
    # The frozen modules check metadata digests. Check for local redirection first.
    for name in ("working-set.json", "audit.json"):
        under(root, "data-reports/" + name)
    for kind in ("agentnet", "video"):
        for name in ("train.jsonl", "dev.jsonl", "frames.npy"):
            under(root, f"processed/{kind}/{name}")
        if holdout:
            for name in ("test.jsonl", "rows.jsonl", "frame-hashes.txt"):
                under(root, f"processed/{kind}/{name}")
            under(root, f"data-reports/{kind}-dhash128.txt")
    if holdout:
        under(root, "processed/agentnet/chunks/rows.jsonl")
        under(root, "data-reports/components.json")


def find_run(spec, key):
    for run in spec["runs"]:
        if run["key"] == key:
            return run
    raise ValueError("unregistered run key")


def checkpoint(folder, step, record):
    name = f"step-{step:06d}.pt"
    require(record["step"] == step and record["file"] == name, "checkpoint name or step")
    file = under(folder, name)
    require(file.stat().st_size == record["bytes"] > 0 and digest(file) == record["sha256"],
            "checkpoint integrity")
    return file


def train(root, spec, run, until):
    deadline = datetime.fromisoformat(until)
    start = datetime.now(timezone.utc)
    require(deadline.tzinfo is not None and (deadline - start).total_seconds() >= 180,
            "specify a zoned deadline with at least 180 seconds remaining")
    key = run["key"]
    folder = under(root, "policy/" + key)
    receipt = under(root, "policy/" + key + ".exit.json")
    require(not folder.exists() and not receipt.exists(), "existing training output")
    args = ["--root", root, "--out", folder, "--lock", root / "policy/source-v1.json",
            "--device", "cuda:0", "--until", until]
    for field in ("size", "mode", "seed"):
        args.extend(["--" + field, run[field]])
    for field, value in spec["training"].items():
        args.extend(["--" + field.replace("_", "-"), value])
    invoke("openskydive.desktop_policy.train", *args)
    # A raised exception leaves the partial run intact and never emits success.
    result = load(under(root, "policy/" + key + "/result.json"))
    require(result["complete"] is True and result["stop_reason"] is None, "incomplete training")
    final = result["model_hashes"][-1]
    checkpoint(folder, spec["training"]["steps"], final)
    status = dict(**run, origin=ORIGIN, completion="module-return", code=0, eligible=True,
                  registration=FORMAL, start=start.isoformat(), end=datetime.now(timezone.utc).isoformat(),
                  step=final["step"], file=final["file"], sha256=final["sha256"])
    create(receipt, encode(status))


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "invalid numeric measurement")
    return value


def audit_run(root, spec, source, run):
    key = run["key"]
    folder = under(root, "policy/" + key)
    exit_file = under(root, "policy/" + key + ".exit.json")
    status = load(exit_file)
    manifest = under(folder, "run.json")
    result_file = under(folder, "result.json")
    curve_file = under(folder, "curve.jsonl")
    config, result = load(manifest), load(result_file)
    train_args = config["arguments"]
    budget = spec["training"]
    mixed = run["mode"] == "mixed"
    params = spec["parameters"][run["size"]]
    expected = {**budget, **{k: run[k] for k in ("size", "mode", "seed")}}
    require(all(train_args[k] == v for k, v in expected.items())
            and train_args["device"] == "cuda:0" and config["precision"] == "autocast bfloat16 with FP32 weights",
            "training configuration")
    require(all(status[k] == v for k, v in run.items()) and status["registration"] == FORMAL
            and status["origin"] == ORIGIN and status["completion"] == "module-return"
            and type(status["code"]) is int and status["code"] == 0 and status["eligible"] is True
            and result["complete"] is True and result["stop_reason"] is None, "training completion")
    require(config["source"] == source and config["proofs"] == spec["proofs"]
            and config["classes"] == spec["classes"], "training provenance")
    require(digest(manifest) == result["manifest"] and digest(curve_file) == result["curve_sha256"],
            "training log integrity")
    require(config["parameters"] == result["parameters_with_grad"] == params, "gradient coverage")
    require(config["agent"]["sidecar"] == spec["sidecars"]["agentnet"], "training partition")
    require(re.fullmatch("[0-9a-f]{64}", config["agent_order"]), "invalid agent schedule")
    if mixed:
        require(config["video"]["sidecar"] == spec["sidecars"]["video"]
                and re.fullmatch("[0-9a-f]{64}", config["video_order"]), "video partition or schedule")
    else:
        require(config["video"] is None and config["video_order"] is None
                and config["unique_video"] == 0, "unexpected video stream")

    curve = [json.loads(line) for line in curve_file.read_bytes().splitlines()]
    first = curve[0]
    require(first["phase"] == "init" and first["manifest"] == result["manifest"]
            and all(first[k] == run[k] for k in ("size", "mode", "seed"))
            and first["parameters"] == params and first["agent_order"] == config["agent_order"]
            and first["video_order"] == config["video_order"], "run initialization")
    steps = budget["steps"]
    saves = sorted({100, steps, *range(budget["save_every"], steps + 1, budget["save_every"])})
    updates = sorted({1, *saves, *range(budget["report"], steps + 1, budget["report"])})
    schedule = [(phase, i) for i in updates for phase in
                (("train", "saved") if i in saves else ("train",))]
    require([(r["phase"], r["step"]) for r in curve[1:]] == schedule, "training schedule")
    logged = [r for r in curve if r["phase"] == "saved"]
    for step, event, record in zip(saves, logged, result["model_hashes"], strict=True):
        require(set(record) == {"step", "file", "bytes", "sha256"}
                and all(event[k] == v for k, v in record.items()), "checkpoint log")
        checkpoint(folder, step, record)
    progress = [r for r in curve if r["phase"] == "train"]
    prior, seconds = 0, 0.0
    for row in progress:
        step = row["step"]
        require(row["parameters_with_grad"] == params and row["agent_examples"] == step * budget["batch"]
                and row["video_examples"] == step * (budget["video_batch"] if mixed else 0), "training budget")
        require(all(math.isfinite(v) for v in row.values() if isinstance(v, float)), "non-finite training log")
        require(number(row["update_ms"]) > 0, "invalid update duration")
        seconds += row["update_ms"] * (step - prior) / 1000.0
        prior = step
    require(abs(seconds - number(result["update_s"])) < 1e-5, "update time mismatch")
    final = result["model_hashes"][-1]
    require(all(final[k] == status[k] for k in ("step", "file", "sha256")), "last checkpoint mismatch")
    wall = (datetime.fromisoformat(status["end"]) - datetime.fromisoformat(status["start"])).total_seconds()
    require(wall >= 0, "negative wall time")
    labeled, video = progress[-1]["agent_examples"], progress[-1]["video_examples"]
    counts = {k: config[k] for k in ("unique_agent", "unique_video", "agent_pairs", "agent_change_targets")}
    require(all(type(v) is int and v >= 0 for v in counts.values()), "invalid training counts")
    return dict(**run, **final, **counts, parameters=params, agent_examples=labeled, video_examples=video,
                agent_order=config["agent_order"], video_order=config["video_order"],
                update_s=seconds, wall_s=wall, update_ms=1000 * seconds / steps,
                anchors_per_s=(labeled + video) / seconds, labeled_per_s=labeled / seconds,
                peak_mib=max(number(r["peak_allocated_mib"]) for r in progress),
                reserved_mib=max(number(r["peak_reserved_mib"]) for r in progress),
                last_window={k: number(progress[-1][k]) for k in
                             ("loss", "gradient_norm", "accuracy", "hit05", "change_mae")},
                curve_sha256=result["curve_sha256"], manifest=result["manifest"],
                result=digest(result_file), exit=digest(exit_file))


def report_bytes(root, spec, source):
    runs = [audit_run(root, spec, source, run) for run in spec["runs"]]
    require(len({r["sha256"] for r in runs}) == 12, "reused final checkpoint")
    for seed in {r["seed"] for r in runs}:
        subset = [r for r in runs if r["seed"] == seed]
        for name in ("agent_order", "agent_examples", "unique_agent", "agent_pairs", "agent_change_targets"):
            require(len({r[name] for r in subset}) == 1, "different supervised schedules")
        for name in ("video_order", "video_examples", "unique_video"):
            require(len({r[name] for r in subset if r["mode"] == "mixed"}) == 1, "different video schedules")
    return encode(dict(schema="desktop_policy_v1", scope=spec["scope"], origin=ORIGIN,
                       registration=FORMAL, source=SOURCE, runs=runs,
                       total_agent_examples=sum(r["agent_examples"] for r in runs),
                       total_video_examples=sum(r["video_examples"] for r in runs),
                       wall_s=sum(r["wall_s"] for r in runs),
                       note="New reproduction from successful module returns. "
                            "Last-window metrics describe training batches only."))


def checked_report(root, spec, pin, *, need_runs=True):
    require(pin and re.fullmatch("[0-9a-fA-F]{64}", pin), "independently verified report SHA-256 required")
    file = under(root, "policy/report-v1.json")
    report = json.loads(locked_bytes(file, pin.lower()))
    require(report["registration"] == FORMAL and report["source"] == SOURCE
            and report["origin"] == ORIGIN and report["scope"] == spec["scope"]
            and report["schema"] == "desktop_policy_v1", "wrong training report")
    for known, row in zip(spec["runs"], report["runs"], strict=True):
        require(all(row[k] == v for k, v in known.items()), "unregistered report row")
        require(row["step"] == spec["training"]["steps"] and row["file"] == "step-003000.pt",
                "unexpected report checkpoint")
        require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), "invalid model fingerprint")
        if not need_runs:
            continue
        key = known["key"]
        folder = under(root, "policy/" + key)
        for name, field in (("run.json", "manifest"), ("result.json", "result"), ("curve.jsonl", "curve_sha256")):
            require(digest(under(folder, name)) == row[field], "changed training logs")
        receipt = under(root, "policy/" + key + ".exit.json")
        require(digest(receipt) == row["exit"], "changed completion receipt")
        last = load(folder / "result.json")["model_hashes"][-1]
        require(all(last[k] == row[k] for k in ("step", "file", "bytes", "sha256"))
                and load(receipt)["sha256"] == row["sha256"], "inconsistent selected checkpoint")
        under(folder, row["file"])
    require(len({row["sha256"] for row in report["runs"]}) == 12, "reused final checkpoint")
    return report


def development(root, spec, report, pin, key, device):
    run = find_run(spec, key)
    record = next(row for row in report["runs"] if row["key"] == run["key"])
    folder = under(root, "policy/" + run["key"])
    model = checkpoint(folder, spec["training"]["steps"], record)
    destination = under(root, "policy/dev/" + run["key"])
    require(not destination.exists(), "development run already exists")
    invoke("openskydive.desktop_policy.dev", "--root", root, "--checkpoint", model,
           "--device", device, "--batch", 64, "--out", destination)
    scores = under(destination, "scores.json")
    record = load(scores)
    require(record["checkpoint"] == digest(model) and record["split"] == "dev"
            and record["script"] == spec["evaluation_code"]["dev.py"]
            and record["outputs"] == digest(under(destination, "predictions.npz")),
            "development output integrity")
    create(destination / "reproduction.json", encode({"report": pin, "scores": digest(scores)}))


def paired_dev(root, spec, report, pin):
    destination = under(root, "policy/dev-pairs.json")
    require(not destination.exists(), "existing paired summary")
    devices = set()
    for run in report["runs"]:
        base = under(root, "policy/dev/" + run["key"])
        scores = under(base, "scores.json")
        receipt = load(under(base, "reproduction.json"))
        require(receipt == {"report": pin, "scores": digest(scores)}, "development receipt")
        row = load(scores)
        require(row["script"] == spec["evaluation_code"]["dev.py"] and row["batch"] == 64
                and row["checkpoint"] == run["sha256"] and row["split"] == "dev"
                and row["outputs"] == digest(under(base, "predictions.npz")), "incorrect development input")
        devices.add(row["device"])
    require(len(devices) == 1, "mixed development devices")
    module = importlib.import_module("tools.desktop_reproduction.paired")
    create(destination, encode(module.aggregate(root, report, pin, load, digest)))
    print("paired development", digest(destination))


def benchmark(root, report, device):
    destination = under(root, "policy/bench-" + ("cpu" if device == "cpu" else "cuda"))
    require(not destination.exists(), "existing benchmark output")
    for run in report["runs"]:
        checkpoint(under(root, "policy/" + run["key"]), 3000, run)
    invoke("openskydive.desktop_policy.bench", "--root", root, "--report", root / "policy/report-v1.json",
           "--device", device, "--count", 96, "--out", destination)


def check_eval_tree(folder):
    """The old evaluator may revisit previous outputs. Never follow private links."""
    if not folder.exists():
        return
    for item in folder.iterdir():
        check_node(item)
        if item.is_dir():
            check_eval_tree(item)


def register(root):
    base = under(root, "eval")
    require(not base.exists(), "use a fresh eval directory")
    appendix = locked_bytes(under(REPO, "research/DESKTOP_EVAL_HISTORY_v1.json"), HISTORY)
    protocol = importlib.import_module("tools.desktop_eval_protocol")
    data = protocol.registered(root)
    require(hashlib.sha256(encode(data)).hexdigest() == PROTOCOL, "different evaluation registration")
    base.mkdir()
    protocol.write(base / "desktop-v1.json", data)
    create(base / "desktop-history-v1.json", appendix)
    invoke("tools.desktop_eval", "lock", root)


def evaluation(root, stage, pin):
    base = under(root, "eval")
    locked_bytes(under(base, "desktop-v1.json"), PROTOCOL)
    locked_bytes(under(base, "desktop-history-v1.json"), HISTORY)
    under(base, "desktop-tools-v1.json")
    if stage == "check":
        invoke("tools.desktop_eval", "check", root)
        return
    run = under(base, "desktop-v1")
    if stage == "seal":
        invoke("tools.desktop_eval", stage, root, "--report-sha256", pin)
        return
    check_eval_tree(run)
    seal = load(run / "seal.json")
    require(seal["report"] == pin and seal["formal"] == FORMAL and seal["registration"] == PROTOCOL,
            "changed evaluation seal")
    if stage == "recount":
        names = load(run / "scores/checksums.json")
        require(set(names) == {"summary.json", "agentnet.csv", "video.csv"}, "invalid recount paths")
    invoke("tools.desktop_eval", stage, root)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in STAGES:
        command = sub.add_parser(stage, allow_abbrev=False)
        command.add_argument("root", type=private_root)
        if stage in ("dev", "train"):
            command.add_argument("--key", required=True)
        if stage == "train":
            command.add_argument("--until", required=True, help="ISO 8601 deadline with time zone")
            command.add_argument("--device", required=True, choices=("cuda:0",))
        if stage in ("bench", "dev"):
            command.add_argument("--device", required=True, choices=("cpu", "cuda:0"))
        if stage in ("verify", "dev", "pairs", "bench", *EVAL_STAGES):
            command.add_argument("--report-sha256", required=True, type=str.lower)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    stage, root = args.stage, args.root
    if stage == "init":
        initialize(root)
        return
    spec, source = check_methods(root)
    evaluator = stage in ("register", "check", *EVAL_STAGES)
    files = project_files(spec, source, evaluation=evaluator, paired=stage == "pairs")
    verify_sources(files)
    if stage == "report":
        path = under(root, "policy/report-v1.json")
        require(not path.exists(), "existing report")
        create(path, report_bytes(root, spec, source))
        print("new training report", digest(path))
        return
    pin = getattr(args, "report_sha256", None)
    if pin is not None:
        report = checked_report(root, spec, pin,
                                need_runs=stage not in ("score", "recount", "history-score", "pairs"))
        if stage == "verify":
            require(hashlib.sha256(report_bytes(root, spec, source)).hexdigest() == pin,
                    "different audited report")
            print("verified 12 runs", pin)
            return
    if stage == "register":
        for name in ("working-set.json", "audit.json"):
            under(root, "data-reports/" + name)
    elif stage not in ("score", "recount", "history-score", "check"):
        check_data_paths(root, holdout=stage in ("audit", "capture", "history-capture", "latency"))
    if evaluator:
        # The evaluator lock also records all matching test files and its guide.
        for pattern in ("tools/desktop_eval*.py", "tests/test_desktop_eval*.py",
                        "research/DESKTOP_EVAL.md", "research/DESKTOP_EVAL_HISTORY_v1.json"):
            under(REPO, pattern.split("/")[0])
            for file in REPO.glob(pattern):
                check_node(file)
    with imports(files):
        if stage == "train":
            train(root, spec, find_run(spec, args.key), args.until)
        elif stage == "dev":
            development(root, spec, report, pin, args.key, args.device)
        elif stage == "pairs":
            paired_dev(root, spec, report, pin)
        elif stage == "bench":
            benchmark(root, report, args.device)
        elif stage == "register":
            register(root)
        else:
            evaluation(root, stage, pin)


if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("Run this entry point with python -I -B in a new process.")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_COMPILE_DISABLE="1")
    main()
