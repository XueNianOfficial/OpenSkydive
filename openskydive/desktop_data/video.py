"""Sample actual PTS from local, vetted MP4 paths with software FFmpeg."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from .common import HEIGHT, SHAPE, WIDTH, box_for, digest, file_digest, write_json

REVISION = "b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9"
OFFSETS = (0.0, 0.10, 0.25, 0.50, *map(float, range(1, 10)))
MAX_FRAMES = 73 * len(OFFSETS)
MP4 = re.compile(r"data/(excel|vscode|blender)/([a-zA-Z0-9_-]{11})\.mp4")
TIMEBASE = re.compile(rb"config in time_base:\s*(\d+)/(\d+)")
PTS = re.compile(rb"showinfo[^]]*\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
INPUT_FLAGS = [
    "-hide_banner", "-threads", "1", "-protocol_whitelist", "file",
    "-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0",
]


def threshold(i: int) -> float:
    cycle, position = divmod(i, len(OFFSETS))
    return 10 * cycle + OFFSETS[position]


def selection(root: Path) -> list[dict]:
    manifest = json.loads((root / "acceptance/video-selection-v1.json").read_bytes())
    if manifest["revision"] != REVISION or len(manifest["items"]) != 144:
        raise ValueError("unexpected revision or selection size")
    keys = set()
    for item in manifest["items"]:
        match = MP4.fullmatch(item["path"])
        if not match or match[1] != item["app"] or not 75 <= item["duration"] <= 720:
            raise ValueError("invalid selection entry")
        key = digest(manifest["seed"] + "|" + item["path"])
        if key != item["key"] or key in keys:
            raise ValueError("inconsistent or duplicate selection key")
        keys.add(key)
    return manifest["items"]


def pts_seconds(log: bytes, count: int) -> list[float]:
    """Use integer timestamps and the filter's rational time base, avoiding rounded text."""
    base = TIMEBASE.findall(log)
    pairs = [(int(i), int(p)) for i, p in PTS.findall(log)]
    if len(base) != 1 or [i for i, _ in pairs] != list(range(count)) or count == 0:
        raise ValueError("decoded frames and timestamps disagree")
    unit = Fraction(int(base[0][0]), int(base[0][1]))
    times = [float(p * unit) for _, p in pairs]
    if not all(b > a for a, b in zip(times, times[1:])):
        raise ValueError("non-monotonic PTS")
    if any(t - times[0] < threshold(i) - 0.000011 for i, t in enumerate(times)):
        raise ValueError("frame precedes sampling threshold")
    return times


def decode(root: Path, item: dict) -> dict:
    match = MP4.fullmatch(item["path"])
    if not match or match[1] != item["app"] or not re.fullmatch("[0-9a-f]{64}", item["key"]):
        raise ValueError("invalid selection entry")
    base = (root / "sources/computer-use-large").resolve(strict=True)
    path = (base / item["path"]).resolve(strict=True)
    if not path.is_relative_to(base) or not 0 < path.stat().st_size <= 512 * 1024**2:
        raise ValueError("unexpected MP4 location or size")
    folder = root / "processed/video/chunks"
    folder.mkdir(parents=True, exist_ok=True)
    key = item["key"]
    meta = folder / f"{key}.json"
    frames = folder / f"{key}.npy"
    sha = file_digest(path)
    if meta.exists() and frames.exists():
        prev = json.loads(meta.read_bytes())
        if (prev["source_sha256"] == sha and prev["offsets"] == list(OFFSETS)
                and prev["frames_sha256"] == file_digest(frames)):
            return prev
    probe = subprocess.run(
        ["ffprobe", "-v", "error", *INPUT_FLAGS, "-i", str(path), "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,duration,nb_frames", "-of", "json"],
        capture_output=True, timeout=25,
    )
    if probe.returncode:
        raise ValueError("video metadata unavailable")
    stream, = json.loads(probe.stdout)["streams"]
    if stream["codec_name"] != "h264" or not 10 <= int(stream["nb_frames"]) <= 100_000:
        raise ValueError("unexpected video codec or frame count")
    duration = float(stream["duration"])
    if not math.isfinite(duration) or abs(duration - item["duration"]) > 1.1:
        raise ValueError("unverified duration")
    w, h = stream["width"], stream["height"]
    if w * h > 4096 * 2160:
        raise ValueError("oversized video")
    left, top, ww, hh = box_for(w, h)
    # 13 thresholds in each 10-second cycle, expressed on source time, never frame index.
    trigger = ("st(0,mod(selected_n,13));gte(t-start_t+0.00001,10*floor(selected_n/13)+"
               "if(eq(ld(0),0),0,if(eq(ld(0),1),0.1,if(eq(ld(0),2),0.25,"
               "if(eq(ld(0),3),0.5,ld(0)-3)))))")
    # Convert to RGB before padding so odd letterbox offsets are not chroma-rounded.
    vf = (f"select='{trigger}',scale={ww}:{hh}:flags=area,format=rgb24,"
          f"pad={WIDTH}:{HEIGHT}:{left}:{top},showinfo=checksum=0")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-nostats", "-xerror", "-v", "info", "-filter_threads", "1",
         "-filter_complex_threads", "1", "-copyts", "-noautorotate", *INPUT_FLAGS, "-i", str(path),
         "-an", "-sn", "-dn", "-map", "0:v:0", "-vf", vf, "-frames:v", str(MAX_FRAMES),
         "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-threads", "1",
         "-f", "rawvideo", "pipe:1"],
        capture_output=True, timeout=180,
    )
    if result.returncode:
        raise ValueError("video decoding failed")
    data = np.frombuffer(result.stdout, dtype=np.uint8).reshape((-1, *SHAPE))
    times = pts_seconds(result.stderr, len(data))
    if len(data) >= MAX_FRAMES or abs(times[-1] - times[0] - duration) > 1.2:
        raise ValueError("truncated or overlong video")
    np.save(frames, data, allow_pickle=False)
    info = {
        "video": digest(match[2]), "app": item["app"], "key": key,
        "pts_s": times, "duration": duration, "offsets": OFFSETS, "source_sha256": sha,
        "frames_sha256": file_digest(frames), "box": [left, top, ww, hh],
        "width": w, "height": h, "source_frames": int(stream["nb_frames"]),
    }
    write_json(meta, info)
    return info


def run(root: Path, jobs: int) -> None:
    items = selection(root)
    counts = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = {pool.submit(decode, root, item): item["key"] for item in items}
        for n, task in enumerate(concurrent.futures.as_completed(tasks), 1):
            try:
                counts += len(task.result()["pts_s"])
            except Exception as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                failed.append({"key": tasks[task], "reason": reason[:80]})
                print(f"rejected source {n} ({type(exc).__name__})", flush=True)
            if n % 8 == 0 or n <= jobs:
                print(f"decoded {n-len(failed)} of {n} attempted, {counts} frames", flush=True)
    write_json(root / "data-reports/video-decode.json", {
        "selected": len(items), "sampled_frames": counts, "failures": failed,
    })
    if failed:
        raise RuntimeError("one or more videos failed verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    run(args.root, args.jobs)
