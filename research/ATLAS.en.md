# Stage 13: Language-Conditioned Visual Grounding and Learnable Memory Updates

[简体中文](./ATLAS.md) | English · [Project Home](../README.en.md) · [Replay & Attention Heatmaps](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [Code](../openskydive/atlas/) · [Fresh Prompts](./atlas_fresh.json) · [Closed-Loop Regression](./atlas_results.json) · [Grounding & Memory Ablations](./atlas_audit.json) · [Failure Recovery](./atlas_recovery.json)

## Current implementation and paired evaluation

The [live run](./atlas_fresh.json) completed 12/12 prompts with a planning median of 664 ms. The [three-layout regression](./atlas_results.json) completed 90/90 tasks with pre-generated plans, including nine expected stops. Across 265 clicks, median visual policy time was 1.27 ms and median cycle time was 42.01 ms. The [gate](./atlas_audit.json) classified all ten prompts correctly. Retrieval succeeded on 1,439 of 1,440 combinations. These are repeatable regression cases used in development.

The original comparison trained different teachers. A shared seed alone was insufficient because one arm trained the gate first and consumed random numbers. The corrected [paired run](./atlas_distill_ablation.json) shares a teacher, student initialization, BatchNorm buffers and CPU/GPU sampling states. The control made 7 cell errors out of 520 on 40 development frames. With a distillation coefficient of 0.3, the student made 11. Both completed [90/90 browser tasks and 6/6 targeted tests](./atlas_distill_tasks.json). This single seed shows no task-level gain. The earlier 21% improvement claim is withdrawn.

Run the following after the normal training and holdout steps. Paired weights use separate filenames and leave the interactive model and replays intact.

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas.train --ablate-distill
.\.venv\Scripts\python.exe -m openskydive.atlas.evaluate --ablate-distill
```

Interactive input can interrupt planning. A cancellation check runs after each token. Preemption time measures invalidation and cleanup. It excludes input delivery and any remaining inference. A dispatched click cannot be recalled. Optional `--verify` checks for visual change and asks for a newer frame before pausing without repeating the click. The executor also exposes drag, hover and text entry. The policy still predicts clicks and navigation.

## Original stage-13 release

The following sections document the original offline replay and historical measurements.

## 1. Summary and Scope

Stage 13 introduces a standalone text-free icon workbench. `Qwen3.5-4B` serves as both the Chinese planner and the visual teacher, while a lightweight student model re-localizes targets before every action. Given a prompt such as `"先去主页，再打开常用项"` ("Go to Home first, then open the favorite item"), the planner outputs an ordered target sequence and the visual policy decides whether to click or turn the page based on the current frame. On fresh prompts, 12/12 tool sequences were planned correctly and the lightweight path completed 11/12 on its own; visual recovery resolved the remaining failure in a separate regression run.

> [!IMPORTANT]
> The system runs on an isolated 640 × 384 Microsoft Edge test page. Clicks simulate opening tools inside the local panel and never touch personal email, photos, or the OS recycle bin. All 12 icon types appear during training while layouts, combinations, positions, and themes vary at test time; unknown functions trigger a stop output. This stage validates compositional execution on unseen layouts and does not yet establish open-world planning across arbitrary desktop applications.

## 2. Online Pipeline

1. **Language planning and plan versioning**: Local Qwen converts natural-language Chinese instructions into at most 8 tool names, handling repetition, mid-utterance revisions, negation, stop requests, and references to the favorite slot. The parser accepts only predefined tool names and cannot execute model-generated code. Each plan carries a version number checked before action submission so stale actions are dropped.
2. **Semantic queries and visual distillation**: During training, Chinese text representations are extracted from Qwen at hidden-state indices 12, 22, and 31 (`hidden_states[12, 22, 31]`; see [`semantic.py`](../openskydive/atlas/semantic.py) and [Internals](../docs/INTERNALS.en.md)) to map tool names into 96-dimensional queries. The frozen visual encoder extracts full-screen 12 × 20 image features. A visual projection is trained on 600 grid screens, then distilled together with spatial supervision into a convolutional student network, with 40 additional screens reserved for development validation. Raw RGB frames are never cropped to fixed screen regions and do not rely on OCR, color segmentation, or DOM coordinates.
3. **Real-time grounding and redraw**: Reusing asynchronous capture, a CUDA Graph encodes 4 shifted sampling grids in a single pass. Each query takes a dot product across all spatial cells; the top scores from the 4 views are averaged and compared against competing targets at the same location. When evidence is insufficient, the policy searches for the page-turn arrow instead. Page turns, clicks, and termination still include runtime rules. After every successful click, the interface redraws and shuffles the layout, and the evaluator scores actual landing coordinates against the target sequence. The runtime advances the plan after submitting an event and has not yet learned to recognize action receipts from general applications.
4. **Visual memory updates**: Memory operations are prefixed with `@` by the caller. The model predicts a write gate from the Chinese context and interpolates between the stored visual vector and the image feature from the last clicked location, rather than writing canonical tool names directly into associative memory. On recall, the stored visual vector matches against language vectors to form a fresh grounding query. The structure can address multiple aliases independently; the interactive demo exposes one default `"常用"` ("favorite") alias. Repeated small-weight writes can still accumulate drift.
5. **Failure recovery boundary**: When the lightweight student refuses to localize, the interactive entry point invokes Qwen visual recovery, permitting at most one extra return to a previous page before aborting if still uncertain. Recovery cannot undo an erroneous click that has already been sent. Per-key typing and board control from Stage 12 remain in their original module; Stage 13 focuses on clicking and paging.

## 3. Results

### Fresh Prompts

The [12 standalone fresh prompts](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_fresh.json) ran after the final prompt revision with no plan caching. Each trial used a fresh layout seed and invoked Qwen live while the browser captured frames continuously. Ten prompts required actions and two required stopping without acting. On the first pass, 9/10 action tasks and 2/2 stop tasks succeeded; `"打开搜索，再打开播放，然后回到搜索"` ("Open Search, then open Play, then go back to Search") stopped at the second target on the Shortcut Bar (`bar`) layout. Language generation P50 was 1,331 ms, and end-to-end P50 from receiving the prompt to task completion was 1,434 ms. This suite ran once under background system load.

### Closed-Loop Regression with Pre-Generated Plans

The [30 Chinese plans](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_holdout.json) were used during prompt and system tuning and currently pass 30/30, with a single-plan generation P50 of 807 ms. Each plan was replayed across 3 distinct UI layouts using live captured frames for every action, without rewriting generated plans with ground truth. Scenarios referencing the favorite item first initialized memory through an actual click. Of the 90 runs, 9 expected a stop; stop trials with unchanged screens and no clicks are logged only in JSON.

| Layout | Tasks Passed | Actual Clicks | Visual Decision P50 (ms) | Visual Decision P95 (ms) | Full Cycle P50 (ms) |
|---|---:|---:|---:|---:|---:|
| App List (`rail`) | 30/30 | 85 | 1.17 | 1.80 | 36.12 |
| Shortcut Bar (`bar`) | 29/30 | 91 | 1.22 | 2.74 | 40.65 |
| Orbit Menu (`orbit`) | 30/30 | 86 | 1.18 | 3.12 | 38.54 |
| Total | 89/90 | 262 | 1.20 | 2.86 | 37.84 |

> [!NOTE]
> All timings are in milliseconds. Visual decision latency spans grounding-policy entry through producing a submittable click candidate, including host/device transfers, memory lookup, full-screen encoding, and attention logging, with a maximum of 10.80 ms. This distribution counts only submitted clicks; failed attempts that did not localize a target are excluded. Full cycle time additionally includes frame waiting, thread scheduling, event dispatch, and redraw, while excluding pre-generated language planning. The visual fast path meets the 30 ms target; neither full cycle latency nor language generation does.

Three additional mid-execution revision trials and three memory-update trials all passed. Revisions were injected after a candidate had been computed but before the click was dispatched, verifying stale-action rejection. Interactive CLI input is read turn by turn.

The [initial run](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_results_initial.json) scored 54/60. Changing planning rules to prioritize the latest confirmed intent and preserve explicit repetitions, then adding shifted grids, same-location class competition, and cross-view averaging, brought performance to the current level. Both the [shifted-grid trial](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_shifted.json) and the [development log](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_results_dev.json) are preserved; sample counts vary across rounds.

### Ablations

All 12 tools were queried across 144 separately generated screens (1,728 queries total). Selecting the page-turn arrow when the target was absent from the current page counted as correct. These runs used raw rendered RGB without browser compression.

| Variant | Correct Queries | Accuracy |
|---|---:|---:|
| Qwen visual teacher + projection | 1,721 | 99.59% |
| Distilled student (single grid) | 1,709 | 98.90% |
| Distilled student (4 shifted grids) | 1,726 | 99.88% |
| Shuffled language-to-visual query mapping | 402 | 23.26% |

The [update-gate ablation](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_audit.json) tested 10 novel memory prompts against 144 visual-vector pairs (1,440 combinations). Both always-overwrite and never-update baselines scored 720/1,440, while the learned update gate scored 1,152/1,440. The underlying language test set contains only 10 prompts, of which the model handled 8 correctly. Both errors involved replacing an existing setting—for instance, `"不要保留之前的了，换成刚点开的"` ("Don't keep the previous one; switch to the one I just opened") was misclassified as do-not-write. This remains a high-priority follow-up issue.

### Cost of Failure Recovery

The [recovery rerun](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_recovery.json) re-executed only the 2 missed Shortcut Bar (`bar`) cases. Holding the original language plan fixed, falling back to native Qwen visual features after student refusal resolved both cases. The first recovery took ~2,081 ms, and the two subsequent recoveries took ~80 ms and ~90 ms, including the failed student attempt and thread scheduling. Recovery results are not backfilled into the pass rates above, and full-suite latency with recovery enabled has not yet been measured.

## 4. Running and Reproduction

Running Atlas requires a local `Qwen3.5-4B` checkpoint, CUDA, Microsoft Edge, and the project's `desktop` optional dependencies. Launching the interactive CLI generates plans live and does not load pre-generated test plans.

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas --show --interactive
```

Example prompts to enter sequentially (press Enter on a blank line to exit):

- `"打开相机"` ("Open Camera")
- `"@把刚才的工具设为常用"` ("@Set the tool just used as favorite")
- `"先回到主页，再打开常用工具"` ("Go back to Home first, then open the favorite tool")

Run logs are written to `artifacts/atlas/runs`. The commands below rebuild features, weights, ablations, and replays in dependency order; if checkpoints already exist, start from `holdout`.

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas.prepare
.\.venv\Scripts\python.exe -m openskydive.atlas.features
.\.venv\Scripts\python.exe -m openskydive.atlas.train
.\.venv\Scripts\python.exe -m openskydive.atlas.holdout
.\.venv\Scripts\python.exe -m openskydive.atlas.evaluate
.\.venv\Scripts\python.exe -m openskydive.atlas.audit
.\.venv\Scripts\python.exe -m openskydive.atlas.verify
.\.venv\Scripts\python.exe -m openskydive.atlas.recovery
.\.venv\Scripts\python.exe -m openskydive.atlas.replay
```
