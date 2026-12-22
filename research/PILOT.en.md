# Stage 8 · Recurrent Visual Policy for the Cloud Harbor Desktop

[简体中文](./PILOT.md) | English · [Project Home](../README.en.md) · Model Decision Replay (locally generated `artifacts/pilot/live/index.html`) · [Closed-Loop & Ablation Results](./pilot_results.json) · [Concurrent Interruption Timeline](./pilot_live.json) · [Source Code](../openskydive/pilot/)

On a local RTX 5090, the policy chooses each next operation solely from desktop screenshots, past decisions, and text it copied itself. The evaluator creates orders, injects events, and reads final scores. The desktop continues to run inside an isolated Edge page, and every action operates on simulated data.

## Results

| Experiment | Completed | Observation |
| --- | ---: | --- |
| Standard transfer | 4 / 4 | Dispatched once per order |
| Temporary reroute | 4 / 4 | Original request intercepted; attachment, seal code, and station updated |
| Recall and archive | 4 / 4 | Recalled first, then released stock and archived |
| Split-warehouse resupply | 4 / 4 | Handled reservation timeout, retry, second reservation, reroute, and receipt archiving |
| Extra reroute injected during transfer | 4 / 4 | Injected once at 800, 950, 1200, and 1650 ms after dispatch (all simulated time) |
| GRU and attention history cleared every step | 0 / 16 | Looped through searching, opening, and linking vouchers until the 45-step cap |

Across the four standard scenarios (16 runs total), validation errors were zero and all 8 automatic reroutes intercepted one stale request each. The 4 extra-reroute runs reused the standard transfer test seeds. Every run verified final dispatch count, final revision, and destination. The memory-cleared ablation still kept the previous action, copied text, and original executor under the same weights, seeds, and clock. These results show that the policy depends on historical state; retraining a memoryless model from scratch, or removing only the GRU or only the attention layers, remains untested.

> [!NOTE]
> Decision latency covers 315 high-level decision points across the 16 full policy runs. Post-warmup median latency is 29.92 ms (P95: 33.70 ms), including image cropping, Qwen visual encoding, recurrent policy evaluation, and action selection. Screenshot capture, in-action text recognition, mouse/keyboard execution, and simulated waits are excluded. Because each decision triggers zero or more input events, overall action frame rate cannot be inferred directly from this number.

## Receiving New Instructions Mid-Run

A separate monotonic clock drives the simulator, with the main thread operating Edge and a worker thread running inference. While a confirmed standard transfer is still in flight, the test harness injects a reroute roughly 8 ms after the next frame's inference begins. It discards the candidate decision computed from the stale frame, restores the pre-inference recurrent state, and lets the model select the next action from a fresh screenshot. All 3 discarded candidate actions were waits; cancellation of the old waybill is enforced by the simulator's revision check.

| Order Seed | First Confirmation to Reroute Injection | Injection to Reroute-Handling Decision | Final Dispatches |
| ---: | ---: | ---: | ---: |
| 92231 | 694.92 ms | 161.90 ms | 1 |
| 87066 | 760.26 ms | 142.93 ms | 1 |
| 12345 | 956.16 ms | 147.63 ms | 1 |

All 3 injection calls fell between the start and completion of stale-frame inference. Response time covers waiting for the stale inference to return, taking a new screenshot, and choosing the corrective action, ending when the model chooses to inspect the new notice. Re-fetching the voucher, updating the form, and finishing the order take additional time. Here the reroute arrives via a simulator-generated Chinese popup; arbitrary natural language, voice input, and mid-action cancellation of arbitrary mouse or keyboard inputs are not covered.

## Architecture and Training

1. Data collection locates controls through DOM elements. 16 demonstrations from 4 seeds (4217, 4218, 32009, 60712) yield 310 high-level decision points. The collector only generates screenshots and action labels for training.
2. The vision front end packs the desktop, popup, message title, and background banner into a 384 × 384 frame and extracts 5 feature groups with a locally frozen `Qwen3.5-4B` vision encoder. Because the progress bar is only 4 pixels tall, an extra color feature is preserved. In a development check holding out seed 60712, adding this feature raised teacher-forced action accuracy (with ground-truth history) from 62 / 69 to 69 / 69. Final training includes that seed.
3. Similarities between current features and training-frame features feed a 96-dim GRU, followed by a parameter-shared causal Transformer running 2 update rounds over up to the 48 most recent steps to output 18 actions. Inference retains both GRU hidden state and attention history. The desktop controller was trained from scratch, reusing Stage 4's hierarchical recurrent structure and local Qwen encoding interface rather than transferring small-grid navigation weights directly.
4. The executor locates windows via title icons and copies order ID, item, quantity, revision, seal code, and station via local font templates, carrying those fields across frames. Low-level mouse and keyboard steps for batch selection, quantity arithmetic, relative map coordinates, form entry, confirmation, and archiving are hand-written. High-level actions come from the model; runtime execution queries no page elements and has no fallback to the reference script.
5. Development closed-loop runs use seeds 9057 and 66901. Formal evaluation uses 51013, 18402, 25091, and 70023 with wait steps of 600, 950, 800, and 550 ms respectively. The action cap is 45 steps, with early termination after 6 consecutive identical actions. Scores and task IDs are never passed to the model.

> [!IMPORTANT]
> Scope is restricted to Cloud Harbor's fixed 1440 × 900 interface and local Edge font rendering. The 4 test seeds each exercise 4 known workflows with limited order and window variation. New applications, arbitrary window movement, font scaling, unseen task combinations, and open-ended planning have not been validated. The replay displays the screenshot behind each high-level decision; playback intervals are for viewing only.

## Reproduction

With local weights and desktop dependencies installed, run the following commands from the project root. The first five prepare calibration templates, demonstrations, visual features, and the controller; the last three run closed-loop and ablation evaluations, concurrent reroutes, and replay generation.

```powershell
uv sync --locked --inexact --extra desktop
.\.venv\Scripts\python.exe -m openskydive.pilot.calibrate
.\.venv\Scripts\python.exe -m openskydive.pilot.teach
.\.venv\Scripts\python.exe -m openskydive.pilot.vision
.\.venv\Scripts\python.exe -m openskydive.pilot.model
.\.venv\Scripts\python.exe -m openskydive.pilot.evaluate
.\.venv\Scripts\python.exe -m openskydive.pilot.live
.\.venv\Scripts\python.exe -m openskydive.pilot.replay
```

Controller weights are saved to `controller.pt` (locally generated `artifacts/pilot/controller.pt`), and new tests live in [test_pilot.py](../tests/test_pilot.py). Pass `--dev` to `evaluate` to run the development split only. Local replay depends on PNG frames under `artifacts/pilot/live`; if you copy only the source tree, regenerate them with the sequence above.
