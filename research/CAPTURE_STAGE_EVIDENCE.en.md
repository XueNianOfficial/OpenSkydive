# snap04 · Reconstructing the wait, capture and pixel verdict

[简体中文](CAPTURE_STAGE_EVIDENCE.md) · English · [Results](CAPTURE_STAGES.en.md) · [Frozen protocol](CAPTURE_STAGES_PROTOCOL.en.md) · [Segments](capture/snap04.jsonl.gz) · [Statistics](capture/snap04.json)

## Start with one window

Open `events["b1-A-3"][0]` in the statistics. This is the first window of the first moving segment in launch 1, arm A. Find the record with that `run` in the segment archive. `windows[0]` gives `begin`, `ack`, `until` and the reference `state`. Within a segment, all raw timestamps use a common origin and milliseconds with up to 6 decimal places. Multiply by 1,000,000 in decimal arithmetic to get integer nanoseconds before subtracting. Each segment has a new origin. Window indices start at 0. Frame `seq` in `captures` and `spans` starts at 1. Both window and frame numbers in the viewer start at 1.

1. `begin` marks the request for a change. `ack` is when the host sees the page return from decoding. For the first 7 windows `until` is the start of the next change; for the last one it is the end of the hold. Actual exposure is `until − ack`. Browser sampling and physical refresh times are unknown.
2. `first_seq` is the first capture with `ack ≤ start < until`. `first_status` distinguishes no start (`no_start`) and a return at or beyond the boundary (`end ≥ until`, `late`) before classifying pixels as `unknown`, `current` or `opposite`. `wait` is the time from `ack` to the first candidate's `start`. It stays null when there is no candidate.
3. `matched` lists all frames in order that have `ack ≤ start ≤ end < until` and the reference pixel state. `first_match` and `second_match` give `end − ack` for the first two such frames, with nulls for missing endpoints. The second may have the same RGB digest as the first. A crossing capture with `start < ack < end` is recorded separately and excluded from `matched` even if its pixels already reflect the change.
4. Each endpoint has a strict `< 30,000,000 ns` deadline. Displayed milliseconds may round to 30.000. Missing endpoints stay in the window denominator and drop out of conditional percentiles. `matching_under_30` counts all timely **frames**; a window can contribute several.

From the repository root, the Python standard library is enough to recover the matching sequence for this window using the public pixel classifications. Here the subtraction is exact in decimal milliseconds before conversion to nanoseconds.

```python
import gzip, json
from decimal import Decimal
from pathlib import Path

root = Path("research/capture")
run = "b1-A-3"
with gzip.open(root / "snap04.jsonl.gz") as stream:
    meta = json.loads(next(stream))
    row = next(
        r
        for r in (json.loads(line, parse_float=Decimal) for line in stream)
        if r["run"] == run
    )
w = row["windows"][0]
pixels = meta["pixels"][str(row["seed"])]
hits = [
    (f["seq"], int((f["end"] - w["ack"]) * 1_000_000))
    for f in row["captures"]
    if w["ack"] <= f["start"] <= f["end"] < w["until"]
    and pixels[f["rgb"]]["state"] == w["state"]
]
event = json.loads((root / "snap04.json").read_bytes())["events"][run][0]
assert [seq for seq, _ in hits] == event["matched"]
assert [t for _, t in hits[:2]] == [
    event[k] for k in ("first_match", "second_match") if event[k] is not None
]
print(hits)
```

The example returns `[(14, 24442700)]`. At `ack` (215.4058 ms), frame 13 was in flight. Its pixels show the new position but its start was too early. Frame 14 started 9.7252 ms after `ack` and took 14.7175 ms to acquire, for a total of 24.4427 ms. Remaining CDP time for the previous frame was 7.7055 ms. CDP for this frame took 11.1534 ms. There was no second match in the 40.3164 ms exposure.

## Account for time

There is one serial request at a time. `captures[seq−1]` gives the endpoints and RGB digest. In instrumented segments look up the same index in `spans`. Subtract the neighboring boundaries below. For each frame the 8 terms must sum to `end − start`. The clock origin and precision come from [Journal](../openskydive/paired/record.py). Nanoseconds are the accounting unit; hardware accuracy is unspecified.

|Field|Interval|What it covers|
|---|---|---|
|`entry`|`start → send`|Call the acquirer and check the request bound|
|`cdp`|`send → received`|Host round trip for `Page.captureScreenshot`, including browser work, transport and resuming the caller|
|`queue`|`received → worker`|Submit to the worker and wait for execution to begin|
|`base64`|`worker → unpacked`|Unpack Base64 and create the byte view|
|`jpeg_decode`|`unpacked → decoded`|Decode JPEG to BGR|
|`rgb`|`decoded → converted`|Convert BGR to RGB|
|`resume`|`converted → resumed`|Return from the worker to the event loop|
|`finish`|`resumed → end`|Save timing references, return RGB and finish the frame|

`after_cdp` covers the final 6 stages. `gap` runs from the previous return to this start. `period` runs between starts. Both are absent on the first frame of each segment. Sum per frame before taking percentiles. Warmup and stock captures have no internal clocks. Static comparisons pair positions 2–12 within each launch and subtract stock from instrumented. Moving-segment timing includes every complete capture through drain. Scoring applies window boundaries separately.

The [post hoc breakdown](../openskydive/capture_study/snap_paths.py) under `diagnostics.events` runs from `ack` to the return of the first candidate, first match and second match separately. `remaining_ns` counts only the overlap of each earlier stage with `[ack, start)`, including the tail of a crossing frame and complete intervening frames. `gap_ns` records the rest of the wait. `capture_ns` contains the selected frame's own 8 stages. The three parts sum exactly to `return_ns`. `cdp_ns` includes CDP time during both the wait and the selected frame. `ack_in` uses half-open intervals and can refer to a frame starting exactly at `ack`; a crossing frame must start earlier. The breakdown preserves the clocks and cannot directly predict latency after an intervention.

## Pixels and pairs

Take a 56×56 RGB crop at each of the layout's A and B centers. `pixels[seed][rgb].site_l1_sums[site][state]` sums the absolute residual against the corresponding template at that site. State 0 uses the original order, state 1 the swapped order. Each site must have a sum ≤8×9408, with the other state's sum higher by at least 10×9408. Insufficient evidence remains unknown. `channels[seed][rgb][site][state]` gives separate integer sums for R, G and B. Each plane has denominator 3136, and all 6 planes must pass the same mean thresholds. The 3 planes must also sum to the pooled residual. Templates come from the original layout at `tick=1`. Only offline scoring reads the reference state.

Each arm has 32 windows paired by layout, nominal duration and window index. For `paired["L-A"]` the left arm is A and the right arm L; differences are L minus A. Other labels follow the same convention. Each contrast retains the full denominator and also reports the subset with absolute exposure difference ≤1,500,000 ns. The contingency cells are both timely, left only, right only and neither. The median paired difference uses only windows with the relevant match on both sides, including matches that arrived after the 30 ms deadline. Windows share a small number of browser processes, layouts and clocks. There is no independent-sample inference.

## Verification scope

The segment archive contains UTF-8 JSON lines. Metadata comes first, followed by the 40 segments in [schedule](../openskydive/capture_study/probe.py) order. In the first line, `supervision.screens` records relative nanoseconds and utilization, free-memory and temperature violation flags for each pre-reservation screen. `cold` uses a separate telemetry origin with relative nanoseconds and only the utilization and free-memory flags through admission. An interrupted series is reported separately and cannot grant admission. Board totals do not identify the source of load.

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.snap_archive
python -X utf8 -B -m openskydive.capture_study.snap_archive --git
python -X utf8 -B -m openskydive.capture_study.snap_contrast
python -X utf8 -B -m pytest -q tests/test_capture_snap_archive.py
```

The default check covers public file digests, frozen configuration, original segment records, projections, clocks, both pixel rules, groups and pairs. `--git` also requires full history. Public residuals reproduce classifications but cannot independently establish image contents, GPU readings or process exit. On the original host, `snap_archive --local --git` additionally checks private receipts, load, PNGs and re-decoded JPEGs. There, `python -X utf8 -B -m openskydive.capture_study.snap_replay` checks the separate replay directory and ZIP read-only. None of these commands starts a new collection.

## Inspect a missed window

Extract the local ZIP and open `index.html` offline, keeping `images/` beside it. Expand the summary at the top to compare all windows and the groups by nominal exposure.

- **First capture**: choose a window where an arm's first candidate missed or the first match failed the deadline. The four arms switch to the same layout, duration and window index. Each shows its first candidate, leaving a blank if absent. Inspect the in-flight frame, first candidate, first match and second match in order. The frame selector still includes every screenshot in the segment.
- **Play in sync**: the clock is relative to `ack`. Playback shows the latest image returned by that time and stops at each arm's exposure boundary. The orange box marks the target and the blue box the other site. Both come from offline scoring. Inspecting a crossing frame or late return is retrospective. Visibility still follows the original clocks.
- **Raw records**: the stage table on the right follows the selected frame. The second timeline on the left always runs from acknowledgment to the first candidate's return. Hatching marks the wait and the dashed line marks window end. The full duration stays visible even for late returns. Expand the details below to check timestamps, residuals at both sites, digests and JPEG length. Static segments have no change events. There are no actions to dispatch or model outputs in this replay.
