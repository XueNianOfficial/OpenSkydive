# snap04 · Serial capture timing and screening before a reservation

[简体中文](CAPTURE_STAGES_PROTOCOL.md) · English · [Original plan](CAPTURE_PROBE_PLAN.en.md) · [Common switch](CAPTURE_PROBE_RETRY.en.md) · [Previous failure](CAPTURE_TIMEOUT.en.md) · [Live page results](READER_PAGE.en.md) · [Screen audit](../openskydive/capture_study/screen.py)

In `rpage01–24`, the median paired difference for the initial forward was −4.9366 ms, while the wait for an eligible capture changed by +4.0564 ms. This study measures serial acquisition separately to determine the contributions of CDP, thread handoff and image processing. **Development probe on our own network-blocked headless Edge page only.** No models, input actions, native client or desktop capture. All layouts have been used. The first three launches `snap01–03` remain unscored and their files unchanged.

## Reservation and launch

First, screen whole-board load in read-only mode. Write and flush each sample with relative monotonic seconds, utilization, free memory and temperature. Request a slot only after ≥120 s of utilization ≤15%, free memory ≥24576 MiB and temperature <80°C. A gap >2 s within a streak invalidates that streak and the sample ending the gap. Restart with the next sample. Each screen has its own 1800 s limit. Never concatenate screens or grant eligibility on a late sample. The previous two attempts are below (2026-12-26 UTC; ranges start at 1 and include both ends):

|Start|Samples|Usable|Longest range|Span (s)|Result|
|---|---:|---:|---:|---:|---|
|15:40:26|3519|1297|2123–2202|40.4842275|Failed|
|16:17:02|3517|3263|514–728|109.5853164|Failed|

After coordination, recheck load in the reservation. Defer on a conflict, an expired slot or a failed check. Only the frozen revision that passed preflight may launch once, inside an independent anonymous Windows Job, with exclusive creation of `artifacts/paired/snap04/`. Passive screening and formal admission are independent. The offline process hides CUDA and uses 1 thread each for Torch/OMP/MKL. Edge may use the graphics device.

From the start of in-process telemetry allow 180 s for ≥30 s of utilization ≤15% and free memory ≥20480 MiB; a gap >3 s resets the streak. Resident checks require sample age ≤3 s, free memory ≥12288 MiB and temperature <85°C. The active phase is limited to 55 s and each timed segment to 256 frames. The outer watchdog limits our own process tree before the slot expires. Stop on any error, retain partial files and close the ID. Whole-board readings cannot identify the source of load.

## Measurement and scoring retained

- Keep `snap03` timing, stimulus, capture and scoring. In `ALVBBVLA` order launch each browser with `--enable-automation`. A is the within-study control, L adds `--disable-frame-rate-limit`, V adds `--disable-gpu-vsync`, and B adds both. Keep only the specified flags and version; check requested and observed flags. Their presence does not establish internal browser behavior.
- 40 segments and 128 windows. On layout 7658 warm up the stock interface for at least 4 frames, take at least 12 static captures with each interface and compare frames 2–12 only. Reverse interface order in the second half. In each browser then measure layouts 7650 and 7654 at 40 and 75 ms respectively in the first half, swapping durations in the second. After the first frame change the background, alternate icons 8 times and wait 50 ms at the end. Include all dynamic frames through drain.
- 960×576 at scale 1, serial JPEG 92 with `optimizeForSpeed=True`. Keep original `Frame.start/end` and time entry, CDP, worker queue, Base64, JPEG, RGB, event loop resumption and finish. Check integer nanosecond sums per frame and report P50/P95 for stages, start spacing, actual exposure and initial wait. CDP includes transport and browser costs; physical refresh is unmeasured.
- Require `ack ≤ start ≤ end < until`. Count first and second matching captures strictly under 30 ms from `ack`. Separately classify the first candidate as current, opposite, unknown, late or missing a start. Each of two 56×56×3 sites must have pooled mean absolute error ≤8 and a margin ≥10. Also report results requiring all six planes separately. Record crossing frames separately. Match layout, nominal duration and window index. Retain full denominators, report the subset within 1.5 ms of actual exposure and compute timing differences only on mutual hits.
- Original PNGs, timed JPEGs, full telemetry and logs stay local. Independently decode and verify the images. Publish relative clocks, digests, pixel errors and scoring. Only two browser launches per arm. A matching screenshot establishes image availability alone. No changes to defaults or dispatch authority; model comparisons require a separately frozen experiment.
