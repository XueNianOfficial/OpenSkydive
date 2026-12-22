# Stage 12: Asynchronous Desktop Capture, Object Discovery, and Persistent Memory

[简体中文](./STUDIO.md) | English · [Project Home](../README.en.md) · Board Replay (generated locally at `artifacts/studio/live/index.html`) · [Full Model Code](../openskydive/studio/) · [Input & Discovery Audit](./studio_audit.json) · [Closed-Loop Events & Timing](./studio_results.json) · [Delayed Recall](./studio_memory.json) · [Long-Horizon Task](./studio_long.json)

## Summary

For short tasks, prefer the GRU plus object index; keep the recurrent Transformer and hybrid model for long-range association experiments. All three policies completed 48/48 across 6 basic operation types over 8 layouts. The plain GRU had the lowest median decision latency, but delayed recall degraded sharply once external memory was disabled. The recurrent Transformer retained unmodified associations, yet tended to retrieve stale versions after a same-name target changed color. The hybrid model showed no success-rate advantage on this basic task suite.

> [!IMPORTANT]
> The board takes input from an isolated Microsoft Edge page using real browser mouse and keyboard events. Read-only capture on the local Windows primary display was tested separately. No clicks or keystrokes were injected into the host desktop, and no personal desktop screenshots were written to replays. These results hold only on the controlled board and do not establish general control over arbitrary Windows applications.

## 1. Screen Capture and Action Loop

Both capture paths run inside dedicated producer threads that keep only the latest completed frame along with its sequence number, capture start timestamp, and capture end timestamp. When a fresh frame is required after an action, frames whose capture started before the previous action completed are discarded. Vision and policy inference execute on a separate thread so capture can continue concurrently; replay files are written after each trial finishes.

The [desktop capture benchmark](./studio_capture.json) recorded 40 frames per method at 2560 × 1440. Pillow `ImageGrab` measured a capture P50 of 38.05 ms and P95 of 43.29 ms (~25.6 fps). Switching to a pinned MSS worker thread with BGRA→RGB conversion lowered P50 to 23.74 ms and P95 to 34.78 ms (~38.2 fps). Concurrent system load and frame-rate caps differed between the two runs, and frame rates count capture calls rather than unique frames, so duplicate frames may be included.

The 960 × 600 local board captures screenshots over CDP and verifies real events alongside final board state. Each model runs independently on the same set of seeds without sharing predictions. The 6 test categories cover hover movement, clicking, `Shift` + click, press-drag-release, `Ctrl+A` followed by per-character keydown/keyup and Enter, and holding the mouse button to draw a polyline across 3 anchors. The evaluator checks landing coordinates, paths, action ordering, keydown/keyup pairing, and unreleased inputs; models receive only RGB frames, instructions, and their own history. Action sequences are trained on synthetic demonstrations. At runtime, the policy selects step by step from 14 actions, while the executor maps move targets to instruction arguments in order and interpolates drags between consecutive moves into 3 browser events.

| Temporal Core | Core Params | Success | Decision P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | ≥ 30 ms | Full Cycle P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 64,785 | 48/48 | 4.58 | 16.34 | 20.93 | 67.82 | 1/302 | 36.13 |
| Recurrent Transformer | 83,697 | 48/48 | 5.70 | 17.99 | 23.19 | 32.79 | 2/302 | 36.99 |
| Hybrid | 139,569 | 48/48 | 5.73 | 17.72 | 25.07 | 27.72 | 0/302 | 38.93 |

> [!NOTE]
> All timings are in milliseconds; quantile arrays in the JSON logs follow the order P50, P95, P99, and max. Policy parameter counts include the address projection but exclude shared vision and language modules. All three policies share the same width while differing in parameter count. Models, tasks, frame dimensions, and timing boundaries differ from Stage 11 and should not be compared directly across stages.

Timing definitions: decision time spans policy entry through command output, including text understanding when a new instruction arrives plus per-step object discovery, binding, temporal core execution, decoding, and output logging. Full `cycle` time starts when the prior action returns or a new scene becomes ready and includes frame waiting, thread scheduling, and execution. `wait` already includes the time spent acquiring the current frame and is not added on top of `capture`; `total` starts only from the capture start time of the selected frame. Across all 906 steps, 3 decisions reached or exceeded 30 ms, and median full-cycle latency exceeded 30 ms for all three architectures.

## 2. Open-Set Candidate Discovery and Instruction Parsing

The new board pipeline drops Stage 11's 16 localization markers, fixed panel crops, inventory-row templates, and three task-specific reading heads. Instead, chromatic connected components propose candidates dynamically while retaining unlabeled objects. Characters are segmented from object contours and text projections, and every label shares one convolutional classifier. Coordinates are re-detected on every frame; cached results are reused only when region pixels or glyphs match identically. This path coexists with the original Yungang workflow environment, whose dedicated reading heads have not been migrated.

- Two unseen geometric shapes—octagons and sawtooth contours—were evaluated. All 375 objects across 48 scenes were localized within 6 pixels of center, including 48 unlabeled objects. Of 327 labeled objects, 324 had exact full-string matches. Localization and text reading are scored separately.
- A bidirectional Chinese GRU predicts 8 intent classes and filters out negated targets. Intent and argument order were correct on 48/48 preset compositional prompts, though tests share training vocabulary and syntactic patterns and do not generalize to arbitrary Chinese phrasing. Labels and typed text are restricted to uppercase letters and digits up to 8 characters; character recognition still depends on contrast, letter spacing, near-monospace fonts, and largely unoccluded foregrounds.
- In the [pilot audit](./studio_pilot.json), target `XYMQ` caused 3 drag failures across architectures. Estimating character counts from the primary text-line height fixed all 5 original seeds (regression cases) plus 3 new seeds. Because all three models share the same perception module, this fix cannot be credited to the temporal cores.
- Two interruption scenarios were tested: when a revised instruction arrives while the mouse button is held down, the executor sends `Escape` to cancel the unfinished stroke before releasing the left button; when `Shift` is held, it releases the modifier first. Across all three architectures, 6/6 trials clicked the new target with no stuck keys. Injection timing, cancellation, and key release are handled by the runtime, while the model re-parses the next instruction.

## 3. Long-Horizon Memory and Ablations

The policies reuse Stage 11's weight-shared recurrent attention block and incremental KV cache. Unified inputs combine intent, previous action, pointer and typing progress, object-name vectors, and observed hue. Training uses 80-step episodes for 650 epochs per model. The external index stores colors in dynamic slots with deterministic name encodings and retrieves them via a learnable projection, age bias, and fusion gate; same-name overwrite in the index is programmatic. Ablations without the index read temporal-core predictions from the same policy without training separate weights.

The synthetic delayed-recall benchmark runs 128 trials per condition, selecting from 8 hues. After 4 writes, irrelevant action features fill gaps of at least 32, 128, 512, and 1,024 steps. Under the recolored condition, the updated color for an existing name is opposite the original hue. The table below reports only the longest gap (1,024 steps). Inputs are fed directly as features without browser rendering or OCR.

| Core | Original Hue, Core Only | Original Hue, With Index | Recolored, Core Only | Recolored, With Index |
|---|---:|---:|---:|---:|
| GRU | 18 | 128 | 29 | 128 |
| Recurrent Transformer | 128 | 128 | 69 | 127 |
| Hybrid | 127 | 128 | 71 | 128 |

In the board long-horizon task, 4 memory writes occur within a single live state, including updating `KL` from 45° to 225°. After the update command finishes, 1 more memory write and 42 unrelated operation tasks execute (268 steps total) before the model must click a new object matching `KL`'s updated color. All three architectures completed 47/47 subtasks over 277-step trajectories and clicked `EA3` at the end. When choosing on the final frame using temporal-core hue alone, GRU selected `QZ5`, the recurrent Transformer selected `ECW`, and the hybrid model selected `EA3`; this comparison inspects outputs from the same final frame and is not three separate closed-loop runs. The replay preserves the 4 writes and the final read while explicitly marking the 266 omitted intermediate steps; full event traces are in the [long-horizon JSON](./studio_long.json).

KV history and external records currently grow only within a single session and do not support unbounded horizons or persistence across process restarts. Multiple simultaneously identical object names, cross-application memory, heavy occlusion, and freeform drawing of arbitrary shapes remain untested. These policies handle controlled interaction and delayed retrieval, which does not establish general continual reasoning.

## 4. Usage and Reproduction

Run from the repository root. The default command launches the isolated board and writes frames and action logs to `artifacts/studio/runs`. Passing `--show --interactive` opens the window and accepts Chinese instructions line by line in the terminal (press Enter on a blank line to exit). Prompts compatible with the default layout include:

- `"请在画板上画线连接US、F7、UA3"` ("Draw a line on the board connecting US, F7, and UA3")
- `"在UA3键入K3后回车"` ("Type K3 into UA3 and press Enter")
- `"现在记住US的颜色"` ("Remember the color of US now")
- `"请点击和US原来同色的对象"` ("Click the object with the same original color as US")

```powershell
.\.venv\Scripts\python.exe -m openskydive.studio --show --interactive
.\.venv\Scripts\python.exe -m openskydive.studio --model hybrid --prompt "请在画板上画线连接US、F7、UA3"
```

Local Windows dependencies are locked under `uv`'s `desktop` optional group. If checkpoints already exist, start from `evaluate`; retraining overwrites this stage's checkpoints. The standalone `capture` command only reads the primary monitor and prints timings, and is not required for board experiments.

```powershell
uv sync --extra desktop
.\.venv\Scripts\python.exe -m openskydive.studio.glyphs
.\.venv\Scripts\python.exe -m openskydive.studio.calibrate
.\.venv\Scripts\python.exe -m openskydive.studio.language
.\.venv\Scripts\python.exe -m openskydive.studio.train
.\.venv\Scripts\python.exe -m openskydive.studio.evaluate
.\.venv\Scripts\python.exe -m openskydive.studio.evaluate long
.\.venv\Scripts\python.exe -m openskydive.studio.audit
.\.venv\Scripts\python.exe -m openskydive.studio.probe
.\.venv\Scripts\python.exe -m openskydive.studio.replay
.\.venv\Scripts\python.exe -m openskydive.studio.capture
```
