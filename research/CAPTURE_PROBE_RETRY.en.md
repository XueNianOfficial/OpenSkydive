# snap01 entry failure and a separate snap02 plan

[简体中文](CAPTURE_PROBE_RETRY.md) · English · [Initial plan](CAPTURE_PROBE_PLAN.en.md) · [Failure receipt](capture/snap01.failure.json) · [Historical sources](CAPTURE_HISTORY.en.md)

## snap01 remains unscored

The only launch of `071db26561c4864b85662c0e0fb3f0b0c9decd97` ran from 14:27:03 to 14:29:34 UTC on 2026-12-26 and exited 1. Cold admission at sample 719 followed 149 samples spanning 30.0518094 seconds with at most 14% utilization and at least 27485 MiB free. After the first headless Edge launch, the browser CDP check returned:

```text
CDPSession.send: Protocol error (Browser.getBrowserCommandLine): Command line not returned because --enable-automation not set.
```

Playwright 1.66.1 did not set that option in this configuration. The test page had yet to be created: zero intervals, screenshots or windows. `artifacts/paired/snap01/` contains only three JSON files: configuration, admission and telemetry. The traceback, outer receipt and preflight log stay local. An earlier browser-free check rejected an empty CUDA mask lost in implicit Windows inheritance. Passing an explicit environment block fixed that check, which did not test CDP permissions. These are separate failures. Keep the original directory; never relaunch the ID or pool it with scored results.

## snap02 · Changes before collection

Add `--enable-automation` to all four arms and inspect the same owned headless Edge instance. Require a single headless option and common flag. Retain their confirmations, the two experimental switches and browser version. Reject missing requested switches, ambiguous values and duplicates. Never save the full command line. A controls for the common flag within this experiment. Its separate effect is unknown and historical defaults are not interchangeable with A. L, V and B then add `--disable-frame-rate-limit`, `--disable-gpu-vsync` and both respectively. A listed switch cannot establish how the browser paints.

Keep all other [initial constraints](CAPTURE_PROBE_PLAN.en.md): `ALVBBVLA`, 40 intervals, 128 windows, warmup and static controls at 7658, swaps at 7650/7654, 40/75 ms, serial requests, original timestamps, both pixel criteria, second opportunity, pairs and exposure sensitivity. Two launches per arm make this exploratory. Both matches measure screenshot availability only, with no model outputs or actions. `Latest`, `BrowserLatest`, `stimulate`, instrumentation and scoring retain their `071db26` bytes.

Use an exclusively created `artifacts/paired/snap02/` directory, private anonymous Windows Job and offline CPU environment. Still require ≤15% utilization and ≥20480 MiB free for 30 continuous seconds within 180 seconds. Resident samples must be at most 3 seconds old, with ≥12288 MiB free and temperature <85°C. Limit active work to 55 seconds and each instrumented interval to 256 frames. Stop and retain evidence on any error. No new desktop, model or input permissions. Launch once in a coordinated, conflict-free reservation.
