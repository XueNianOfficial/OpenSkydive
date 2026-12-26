# Flow · How quickly can the Reader see a window change?

[简体中文](FLOW.md) · [Video timestamps and missed observations](FLOW_CLOCK.en.md) · [Learning when to act](FLOW_TIME.en.md) · [Benchmark](../openskydive/flow/benchmark.py) · [Scoring](../openskydive/flow/metrics.py)

[Event gating](FLOW_ACTIVATION.en.md) · [Pointer feedback](FLOW_SERVO.en.md) · [Retries](FLOW_REACQUIRE.en.md) · [Cancellation](FLOW_CANCEL.en.md) · [In-flight actions](FLOW_PREDISPATCH.en.md)

**Four CPU threads brought 162 of 192 video changes inside 30 ms.** Skipping identical frames helped on static screens, but moving a small square eliminated that benefit. On fresh layouts with the same motion, a contrast threshold brought all 192 changes inside 30 ms in one completed run. The threshold can suppress real changes such as a caret or a dim status light. Test those cases before using it for control.

[OpenAI’s Skydive introduction](https://openai.com/index/meet-skydive/) motivates the broader project. This independent experiment measures one component, from a scripted canvas draw to the frozen Relay Reader identifying the current app. It excludes language, planning, input delivery and action verification.

## Results

The [task resumption study](FLOW_RESUME.en.md) tests a stack of suspended slow states, including occlusion and a misclassified interrupt.

In a [matched training comparison](FLOW_MULTIRATE_CONTROL.md) the event-driven model passed 64/64 episodes at 128 frames for each of three seeds with one revision. All three seeds scored 0/64 on resuming the original target in a new suite with a second revision. The number and order of instructions need independent evaluation.

Two independent follow-ups use synthetic observations. The [interruption study](FLOW_MULTIRATE.md) compares per-frame, periodic and event-triggered memory updates with four commands per episode. In the [interval-clock study](FLOW_GAP_CLOCK.md), asking for additional observations from the first sighting improved whole-episode success from 283 to 441 of 512. When only half the additional requests could be delivered, conservative tracking fell to 210. The two experiments have yet to run together in a closed loop.

Each row counts all **changes** in its arm. Hits finished while the stimulus was current. The 30 ms column counts hits that also met the tighter deadline. Misses split into unseen, wrong-only and late, in that order. The latency columns give raw milliseconds to the first correct result, including late results and excluding changes with no correct result. Reads and gate skips count **frames** over the full run including warm-up and drain.

| Run | Arm | Hits / changes | Within 30 ms | Misses U/W/L | p50/p95 ms | Reads | Skips |
|---|---|---:|---:|---:|---:|---:|---:|
| [one](flow/one/summary.json) | `pull` | 129/192 | 1 (0.5%) | 0/0/63 | 64.8/82.0 | 828 | 0 |
| [one](flow/one/summary.json) | `cast` | 128/192 | 0 (0.0%) | 0/0/64 | 63.5/77.6 | 815 | 0 |
| [one](flow/one/summary.json) | `canvas` | 142/192 | 0 (0.0%) | 0/0/50 | 50.4/64.1 | 784 | 0 |
| [one](flow/one/summary.json) | `video` | 143/192 | 0 (0.0%) | 0/0/49 | 50.1/63.2 | 782 | 0 |
| [four](flow/four/summary.json) | `pull` | 182/192 | 50 (26.0%) | 1/0/9 | 32.9/48.8 | 1152 | 0 |
| [four](flow/four/summary.json) | `cast` | 181/192 | 14 (7.3%) | 0/0/11 | 35.9/47.9 | 1960 | 0 |
| [four](flow/four/summary.json) | `canvas` | 192/192 | 165 (85.9%) | 0/0/0 | 23.3/33.2 | 1965 | 0 |
| [four](flow/four/summary.json) | `video` | 192/192 | 162 (84.4%) | 0/0/0 | 24.6/37.0 | 1930 | 0 |
| [static](flow/static/summary.json) | `video` | 190/192 | 141 (73.4%) | 0/0/2 | 25.5/39.1 | 1853 | 0 |
| [static](flow/static/summary.json) | `video_static` | 192/192 | 190 (99.0%) | 0/0/0 | 16.4/24.3 | 304 | 2998 |
| [motion](flow/motion/summary.json) | `video` | 142/144 | 90 (62.5%) | 0/0/2 | 27.1/39.7 | 1283 | 0 |
| [motion](flow/motion/summary.json) | `video_static` | 142/144 | 77 (53.5%) | 0/0/2 | 29.3/42.9 | 1256 | 0 |
| [motion](flow/motion/summary.json) | `video_area` | 144/144 | 68 (47.2%) | 0/0/0 | 29.7/44.7 | 1224 | 8 |
| [contrast](flow/contrast/summary.json) | `video` | 189/192 | 133 (69.3%) | 0/0/3 | 26.0/38.4 | 1793 | 0 |
| [contrast](flow/contrast/summary.json) | `video_contrast` | 192/192 | 192 (100.0%) | 0/0/0 | 16.3/22.1 | 304 | 3152 |

Compare arms **within a run**. The four-thread video baseline varied from 62.5% to 84.4% within 30 ms. Each layout contributes 24 related changes, and separate runs can experience different scheduling delays. The first contrast run logged `TypeError: Failed to fetch` on seed 28503 in `video_contrast`. We discarded the entire run, retained its [raw trace](flow/rejected/video.json.gz) and repeated both arms on all eight seeds. The table describes the successful repeat. A perfect deadline count there gives no guarantee of transport reliability.

## What the benchmark measures

- Headless Edge draws a 960 × 576 virtual desktop. A 350 ms warm-up precedes eight randomized holds each of 40, 80 and 160 ms, followed by a 160 ms drain. Adjacent apps differ. Each arm replays the same script with a counterbalanced run order. Seeds start at 27501, or 28501 for contrast. Motion uses six layouts and all six arm orders. Other runs use eight layouts.
- `pull` and `cast` use browser screenshots and CDP screencasting. `canvas` reads the drawing surface directly. `video` passes requested frames through a canvas capture stream and a track processor. Both canvas paths send 480 × 288 pixels over loopback and drop arrivals while a post is busy. The Reader keeps one pending frame, replacing it on newer input. These paths require access to the test page.
- A frame ID strip links results to their source draws and filters invalid or repeated IDs. It is removed before gating and inference. A correct result requires the top score among 12 apps to match **that draw's event**. Returning to the same app later cannot rescue an earlier miss.
- The clock starts at the page's first draw timestamp, before physical display presentation. It stops at Reader completion. We calibrate page and host clocks using the minimum of 12 round trips before and after each trial. Scoring adds half the sum of the slower endpoint RTT and absolute offset drift, plus 0.2 ms. Adjusted delay must be strictly below the measured interval to the next change and at most 30 ms for the tighter metric. This margin estimates clock uncertainty.
- The motion and contrast runs add a moving 12 × 12 square. Gates compare against the last accepted frame for up to 100 ms. `video_static` requires pixel equality to skip. `video_area` skips if fewer than 128 pixels change. `video_contrast` counts only pixels with a maximum channel difference above 32. Gate skips reduce Reader work while capture and transport continue. The benchmark rewards recognition of large app changes and never requires detecting the square.

## Reproduce

From the repository root, rebuild scores from any accepted archive with NumPy and the project source. Replace `four` with `one`, `static`, `motion` or `contrast` to inspect another run. Each linked summary also breaks out hold times, per-seed counts and capture, queue and read timings.

```sh
python -m openskydive.flow.metrics research/flow/four/video.json.gz
```

Live collection requires the project dependencies, Playwright, Microsoft Edge and a local Relay Reader checkpoint at `artifacts/relay/observer.pt` or a path supplied with `--reader`. The recorded runs used Edge 159.0.4402.78 and PyTorch 2.12.1+cu132 on CPU. Thread counts refer to PyTorch intra-op parallelism. The original single-thread archive predates the explicit threads field. The archives record the checkpoint SHA-256.

```sh
python -m openskydive.flow.benchmark --threads 1 --output artifacts/flow/one
python -m openskydive.flow.benchmark --threads 4 --output artifacts/flow/four
python -m openskydive.flow.benchmark --threads 4 --pair-static --output artifacts/flow/static
python -m openskydive.flow.benchmark --threads 4 --motion --count 6 --output artifacts/flow/motion
python -m openskydive.flow.benchmark --threads 4 --contrast --output artifacts/flow/contrast
```

Use the [clock analysis](FLOW_CLOCK.en.md) for the effect of observation gaps on dwell deadlines. The [timing policy study](FLOW_TIME.en.md) tests a separate synthetic decision task. Neither study establishes an end-to-end desktop action latency.
