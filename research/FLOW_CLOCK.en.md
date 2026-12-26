# Flow · Which clock tracks elapsed time when samples are skipped or queued?

[简体中文](./FLOW_CLOCK.md) · [One thread](./flow/one/video.json.gz) · [Four threads](./flow/four/video.json.gz) · [Diagnostic](../openskydive/flow/clock.py) · [Tests](../tests/test_flow_clock.py)

**Video timestamps (PTS) best preserved sampling intervals in both isolated Edge recordings.** Absolute interval error was 0.117 ms at P95 in each. In the single-thread run PTS matched the paint clock on all 64 dwell decisions when both started at the first observation. Measured from the actual window change, just 23/64 proposals hit the first eligible sample and finished before the next change. Accurate timestamps cannot recover time before the first observation or eliminate inference delays.

## Adjacent sample intervals

Only the video arm is used. Each recording includes 8 layouts with 24 changes each, excluding warm-up and drain. Frame IDs link consecutive encoded observations to the page's independent `performance.now()` paint log. PTS is `VideoFrame.timestamp` divided by 1,000. The host receives pixels at `in` and the Reader finishes at `end`. Fixed-rate clocks advance once per encoded observation. Only differences matter, so clock origins may differ. The initial run used one thread. Its archive predates the threads field and reports null in the diagnostic.

| Clock | One thread interval P50 / P95 | Four threads interval P50 / P95 | One thread absolute error P50 / P95 | Four threads absolute error P50 / P95 |
|---|---:|---:|---:|---:|
| Paint log | 30.300 / 36.300 | 12.100 / 18.200 | — | — |
| PTS | 30.277 / 36.344 | 12.111 / 18.226 | 0.045 / 0.117 | 0.043 / 0.117 |
| in | 30.178 / 35.947 | 12.016 / 18.355 | 0.347 / 1.567 | 0.367 / 3.047 |
| end | 28.952 / 32.242 | 11.100 / 16.084 | 2.393 / 8.433 | 1.768 / 8.003 |
| Fixed 30 Hz | 33.333 / 33.333 | 33.333 / 33.333 | 3.033 / 9.133 | 21.233 / 27.333 |
| Fixed 60 Hz | 16.667 / 16.667 | 16.667 / 16.667 | 13.633 / 19.633 | 4.567 / 10.667 |

All times are in ms. At least one paint was skipped in 628/631 intervals with one thread and 1,250/1,566 with four threads. PTS absolute error at P95 in those intervals was 0.117 and 0.118 ms. When queue delay `start − in` changed by at least 5 ms, there were 53 and 126 pairs respectively. P95 errors for PTS / in / end were 0.093 / 3.049 / 17.132 and 0.126 / 4.370 / 12.600 ms. The subsets overlap. Skips may occur during capture, transport or replacement of pending observations.

## Continuous visibility for 100 ms

Only the Reader's predicted foreground and a timestamp enter the decision. A change in predicted foreground resets the timer. Each run of matching predictions produces at most one proposal at the first sample reaching 100 ms. Only offline scoring uses the actual onset, true target and frame ID. No mouse or keyboard events are sent.

- **Same sample** compares first firings against a paint clock starting with the same observed predictions.
- **First eligible** requires the correct foreground at the first encoded sample painted at least 100 ms after the actual window change. All 64 actionable and 128 wait-only events per arm count, including any unobserved events or missed opportunities.
- **Timely** requires a first proposal from a qualifying sample with the right target. Reader completion plus the estimated clock error must precede the next change. A later sample can still be timely. Early proposals use paint time. False alarms count only wait-only events.

| Threads and clock | Same sample /64 | First eligible /64 | First and timely /64 | Timely /64 | Early /64 | Miss /64 | False alarms /128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · PTS | 64 | 36 | 23 | 23 | 0 | 0 | 0 |
| 1 · in | 64 | 36 | 23 | 23 | 0 | 0 | 0 |
| 1 · end | 62 | 34 | 21 | 21 | 0 | 0 | 0 |
| 1 · 30 Hz | 2 | 30 | 30 | 30 | 34 | 0 | 0 |
| 1 · 60 Hz | 0 | 0 | 0 | 0 | 0 | 64 | 0 |
| 4 · PTS | 64 | 52 | 52 | 64 | 0 | 0 | 0 |
| 4 · in | 58 | 50 | 50 | 64 | 0 | 0 | 0 |
| 4 · end | 44 | 41 | 41 | 57 | 7 | 0 | 0 |
| 4 · 30 Hz | 0 | 0 | 0 | 0 | 64 | 0 | 105 |
| 4 · 60 Hz | 1 | 1 | 1 | 3 | 61 | 0 | 48 |

With PTS, elapsed time from the actual 100 ms threshold to Reader completion was 66.786 / 83.104 ms P50 / P95 with one thread and 29.132 / 46.858 ms with four. The single-thread run had 37 clearly late results and 4 within the calibration uncertainty band. All four-thread PTS results were timely. This replay measures inference completion only. It cannot establish physical display times, recover brief changes between samples or measure motor latency. Separate recordings cannot isolate the causal effect of thread count.

Run `python -m openskydive.flow.clock` from the source root. Two positional archive paths may also be supplied. No GPU, model weights or browser are needed.
