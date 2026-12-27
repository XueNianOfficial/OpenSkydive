# snap01 · Timing the owned headless page

[简体中文](CAPTURE_PROBE_PLAN.md) · English · [Historical sources](CAPTURE_HISTORY.en.md) · [Instrumentation](../openskydive/capture_study/instrument.py) · [Collector](../openskydive/capture_study/probe.py) · [Scoring](../openskydive/capture_study/breakdown.py)

**Development probe without models or inputs.** Locate the cost of sequential screenshots and decide whether launch switches merit a later model comparison. Real browser measurements stay separate from historical model results. Starting at `2409cd8`, keep `Latest`, `BrowserLatest`, Relay HTML, layouts, resolution 960×576, scale 1, network blocking and the page stimulus unchanged. Use only script-owned headless Edge instances with no external pages or native desktop.

## Comparisons

Each letter launches a new browser in order **ALVBBVLA**. A uses Playwright defaults, L adds `--disable-frame-rate-limit`, V adds `--disable-gpu-vsync`, and B adds both. Check headless mode and the two switches without retaining the browser command line. Report requested and observed switches. Even identical listings cannot establish internal compositor behavior. Each launch includes:

1. At least four warmup frames through the stock interface on layout 7658. Then collect at least 12 static frames per interface, stock before instrumented in the first four launches and reversed in the last four. Summarize frames 2–12 of each static control and preserve every frame.
2. Instrumented capture of layouts 7650 and 7654. Nominal durations are 40 and 75 ms in the first four launches, then 75 and 40 ms. Await the first frame and use the original `stimulate` with worker-thread waits. Change a background region, then alternate two icons eight times. Wait another 50 ms at the end. Each arm has 32 windows, 128 total.
3. Include all completed frames in moving runs in acquisition statistics, including a final in-flight return. `Frame.start` precedes acquisition and `Frame.end` marks immutable RGB readiness. In between, record CDP invocation, CDP return, worker start, Base64 unpacked, JPEG decoded, RGB converted and event loop resumed. The CDP interval includes browser work, round trip and transport. Physical refresh time is unknown. Allow one outstanding screenshot request.

Count the first and second matching captures using `ack ≤ start ≤ end < until` and the [original two-site pixel test](../openskydive/transient/pixels.py); repeat with six separate planes. Deadlines are strictly under 30 ms from `ack`. Report a late, unknown, stale or missing first return even when a later frame qualifies. A second match is another available screenshot; there is no model proposal. Report actual exposure, start wait, stage P50/P95, spacing of capture starts, paired differences and the subset with exposure differences ≤1.5 ms. Layout, duration and order are partly confounded. This is exploratory and cannot change defaults.

## Limits and evidence

Mask CUDA, use one Torch/OMP/MKL thread and run offline. Edge may use graphics hardware. After coordination, require ≤15% utilization and ≥20480 MiB free for 30 continuous seconds with a 180 s admission limit from telemetry startup. Each resident check requires a sample ≤3 s old, ≥12288 MiB free and temperature <85°C. Limit active work to 55 s and each instrumented interval to 256 frames. Stop on any error, retaining partial evidence. Create `snap01` exclusively once.

Record originals under `artifacts/paired/snap01/`. After each interval, deduplicate RGB PNGs and instrumented JPEG payloads by SHA-256 and verify with the unmodified decoder. Preserve all 40 intervals and individual frames. A private Windows Job bounds only this process tree before the slot ends. This development probe cannot establish model identity or action performance. Any model follow-up requires its own frozen plan, independent supervision, sources, first errors, costs and outcomes.
