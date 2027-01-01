"""Append-only local speech collection. The suite keeps one waveform across conditions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

from .voice_client import BASE, VoiceClient
from .voice_worker import fingerprint
from .synth import CONTROLS, GAPS, VOICES

VOICE_DIR = BASE / "artifacts/voice"
MODES = ("quiet600", "quiet400", "file")
SCHEMA = "speech-audio-1"


def _json(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                       sort_keys=True, allow_nan=False) + "\n").encode()


def _append(file, row):
    file.write(_json(row))
    file.flush()
    os.fsync(file.fileno())


def _write(path, row):
    with path.open("xb") as file:
        _append(file, row)


def _sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read_lines(path, *, allow_truncated=False):
    with path.open("rb") as file:
        for line in file:
            if not line.endswith(b"\n"):
                if not allow_truncated:
                    raise ValueError("Truncated issue journal. Manual inspection required.")
                break
            yield json.loads(line)


def _lookup(items, ids):
    seen = set()
    for item in items:
        ident, control = item["id"], item.get("control")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Anonymized speech IDs must be unique, nonempty strings")
        seen.add(ident)
        onset = item["onset_ms"]
        if type(onset) is not int or not 0 <= onset <= 10_000 or onset % 10:
            raise ValueError("Speech onsets must be on the 10 ms grid")
        if set(item) - {"id", "text", "voice", "control", "onset_ms"}:
            raise ValueError("Do not pass labels to the speech collector")
        if control in CONTROLS:
            if "text" in item or "voice" in item:
                raise ValueError("Unvoiced control carries a script")
        elif item.get("voice") not in VOICES:
            raise ValueError("Unknown Windows voice")
        elif control in GAPS:
            if "text" in item:
                raise ValueError("Pauses use only the registered development phrase")
        elif (control is not None or not isinstance(item.get("text"), str)
              or not item["text"].strip() or len(item["text"]) > 256):
            raise ValueError("Unknown control or invalid script")
    if not items or not ids <= {x["id"] for x in items if x.get("control") is None}:
        raise ValueError("Missing speech item or bad paced diagnostics ID")


def plan(items, selection, paced, ids):
    _lookup(items, ids)
    if selection not in (*MODES, "suite") or (selection != "suite" and ids):
        raise ValueError("Select one registered mode or the paired suite")
    jobs = []
    for index, item in enumerate(items):
        if selection != "suite":
            settings = [(selection, paced)]
        else:
            settings = [("quiet600", True)]
            if not item.get("control"):
                settings.extend([("quiet400", False), ("file", False)])
                if item["id"] in ids:
                    settings.extend([("quiet400", True), ("file", True)])
        for mode, realtime in settings:
            jobs.append(dict(job=len(jobs), index=index, id=item["id"], mode=mode,
                             paced=realtime, onset_ms=item["onset_ms"]))
    return jobs


def _prior(previous, jobs, lock):
    if not previous:
        return dict(issued=0, completed=0, files={}, fingerprints={})
    info = json.loads((previous / "manifest.json").read_bytes())
    if info["lock"] != lock:
        raise ValueError("Input, schedule, code or engine changed since the previous run")
    inherited = info["prior"]
    issued, completed = inherited["issued"], inherited["completed"]
    known = dict(inherited["fingerprints"])
    started, records = previous / "started.jsonl", previous / "rows.jsonl"
    for job in _read_lines(started):
        if job["job"] != issued or any(job[k] != v for k, v in jobs[issued].items()):
            raise ValueError("Unexpected prior issue order")
        issued += 1
    for index, row in enumerate(_read_lines(records, allow_truncated=True), inherited["issued"]):
        if index >= issued or any(row[k] != v for k, v in jobs[index].items()):
            raise ValueError("A recorded reply has no matching issue")
        if known.setdefault(row["id"], row["pcm"]) != row["pcm"]:
            raise ValueError("Inconsistent prior waveform hashes")
        completed += 1
    return dict(issued=issued, completed=completed, fingerprints=known, files={
        f.name: _sha(f) for f in (previous / "manifest.json", started, records)
    })


def audit(row, job):
    """Check every source block was observed, even when an endpoint fired early."""
    if any(row[k] != v for k, v in job.items() if k not in ("job", "index")):
        raise ValueError("Different speech record returned")
    hops = row["dispatch_ns"]
    if len(hops)*row["period_ms"] != row["source_eof_chunk_ms"]+row["tail_ms"]:
        raise ValueError("Incomplete speech delivery")
    for index, (arrival, detected, submitted) in enumerate(hops, 1):
        scheduled = row["t0_ns"] + index*row["period_ms"]*1_000_000
        if arrival > detected or detected > submitted or (row["paced"] and scheduled > arrival):
            raise ValueError("Noncausal audio arrival")
    for idx, event in enumerate(row["events"]):
        j = event["chunk_ms"] // row["period_ms"] - 1
        if (idx != event["order"] or not 0 <= j < len(hops)
                or not hops[j][0] <= event["computed_ns"] <= event["available_ns"]
                <= event["worker_sent_ns"] <= event["received_ns"]):
            raise ValueError("Speech event preceded its samples")
    if row["control"] != "silence" and row["first_loud_ms"] is not None:
        if row["first_loud_ms"] != row["onset_ms"]:
            raise ValueError("Synthetic onset was moved to a different chunk")
    if row["asr_error"] is None:
        decoded = [v[0] for v in row["asr_steps"] if not v[-1]]
        if decoded != [(i+1)*row["period_ms"] for i in range(len(hops))]:
            raise ValueError("ASR dropped an audio chunk")


def collect(args):
    items = [json.loads(line) for line in args.inputs.read_text(encoding="utf-8-sig").splitlines()]
    ids = args.paced_ids.read_text(encoding="utf-8-sig").splitlines() if args.paced_ids else []
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate real-clock diagnostic")
    jobs = plan(items, args.mode, args.paced, set(ids))
    with VoiceClient(args.engine_python, args.model_dir) as client:
        info = client.info
        if info["files"] != fingerprint():
            raise ValueError("The host and audio process use different code")
        lock = dict(schema=SCHEMA, inputs_sha256=_sha(args.inputs),
                    plan_sha256=hashlib.sha256(_json(jobs)).hexdigest(),
                    host_sha256=_sha(Path(__file__)), files=info["files"],
                    engine={k: v for k, v in info.items()
                            if k not in ("load_ns", "warmup_ns", "files")})
        prior = _prior(args.resume_from, jobs, lock)
        if prior["issued"] == len(jobs):
            raise ValueError("All planned requests were already issued. Do not retry missing replies.")
        args.out.mkdir(parents=True, exist_ok=False)
        manifest = args.out / "manifest.json"
        started, records = args.out / "started.jsonl", args.out / "rows.jsonl"
        _write(manifest, dict(lock=lock, prior=prior, setup=info, count=len(jobs)))
        known = dict(prior["fingerprints"])
        completed = prior["completed"]
        with started.open("xb") as sent, records.open("xb") as rows:
            for job in jobs[prior["issued"]:]:
                index, number = job["index"], job["job"]
                retain = number+1 < len(jobs) and jobs[number+1]["index"] == index
                item = {k: v for k, v in items[index].items() if k != "onset_ms"}
                _append(sent, {**job, "issued_ns": now()})
                client.prepare(item, mode=job["mode"], retain=retain)
                t0 = now() + (100_000_000 if job["paced"] else 0)
                client.start(t0, job["onset_ms"], paced=job["paced"])
                row = client.get_last()
                # Persist the actual result even if a subsequent audit rejects it.
                _append(rows, {**job, **row})
                audit(row, job)
                if known.setdefault(job["id"], row["pcm"]) != row["pcm"]:
                    raise ValueError("Waveform changed across conditions")
                completed += 1
                print(f"{number+1}/{len(jobs)}", flush=True)
        _write(args.out / "sealed.json", dict(
            schema=SCHEMA, planned=len(jobs), issued=len(jobs), completed=completed,
            missing=len(jobs)-completed, files={p.name: _sha(p) for p in (manifest, started, records)},
        ))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine-python", type=Path, default=VOICE_DIR / "env/Scripts/python.exe")
    ap.add_argument("--model-dir", type=Path, default=VOICE_DIR / "paraformer")
    ap.add_argument("--mode", choices=(*MODES, "suite"), default="quiet600")
    ap.add_argument("--paced", action="store_true", help="Use real time outside suite mode")
    ap.add_argument("--paced-ids", type=Path, help="One anonymous ID per line for paired diagnostics")
    ap.add_argument("--resume-from", type=Path, help="Prior immutable collection directory")
    collect(ap.parse_args())


if __name__ == "__main__":
    main()
