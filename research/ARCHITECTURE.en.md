# Can We Train a Desktop Model That Continuously Observes, Takes Corrections, Reasons, and Acts?

[简体中文](./ARCHITECTURE.md) | English · 2026-12-21 · [Project Home](../README.en.md) · [Feasibility Report](../FEASIBILITY.en.md) · [CPU Probe](./stream_probe.py) · [Raw Measurements](./results.json)

This architecture is worth testing experimentally. The goal is for a single set of trainable parameters to maintain continuous task state, incorporate the latest observations and user input at every update, and emit the next short action. The primary research question is whether, at matched compute, this architecture executes fewer stale actions than an interruptible, replayable serial model without degrading multi-step reasoning quality.

## 1. Defining "Simultaneous"

Consider dragging a chart legend. The user says `"移到右边"` ("Move it to the right"), the mouse button is already pressed, the panel suddenly narrows, and the user immediately says `"等一下，改到下面"` ("Wait, move it below instead"). While dragging, the system must keep ingesting frames and speech, pause rightward motion, check whether dropping is still safe, and replan for the new target—while retaining unrelated progress such as the selected legend, color, and prior edits.

| Capability | Technical Assessment | Falsification Test |
|---|---|---|
| Capture and infer while executing a prior action | High; achievable with short actions and pipelining | Check whether execution and inference timestamps overlap, ruling out frame buffering alone |
| Mid-course correction alters action before long reasoning finishes | Medium-high; achievable via small incremental updates | Deliberately stretch planning time, inject corrections at random midpoints, and measure when the first corrected step occurs |
| New evidence continuously rewrites internal state while keeping unrelated progress | Medium; core research question | Prompt the model to finish the remaining parts of the original task and test whether prior constraints survived |
| General desktop accuracy, long-horizon reasoning, and low tail latency on a single GPU | Unverified | Compare on identical hardware, screens, and compute budgets, reporting P95 latency and success rate per task family |

Inference cannot use future information. A matrix operation already in flight does not absorb later inputs automatically, and a real click already dispatched cannot be undone. Practical "simultaneity" means bounding inference checkpoint intervals, capping how long new information waits, and re-validating before action commit; merely queueing new inputs during a single long decode is not enough.

## 2. Closest Public Prior Work

| Prior Work | Useful Evidence | Unresolved Gaps |
|---|---|---|
| [Think-as-You-See](https://arxiv.org/abs/2603.02872) | Decoupled video/reasoning caches, time-constrained attention, and parallel reasoning | Video understanding alone does not prove reliable GUI control |
| [ThinkStream](https://arxiv.org/abs/2603.12938) | Incremental frame updates and compression of old visual history | Prone to losing small desktop text that governs actions; needs local high-resolution lookback |
| [FLAIR](https://arxiv.org/abs/2603.17837) | Recurrent latent-vector updates while listening to speech | Speech benchmarks do not establish screen grounding accuracy |
| [X-Live](https://arxiv.org/abs/2612.14829) | Parallel dialogue and tool-control branches within a shared model | Beyond tool calls, desktop control must track mouse state and changing interfaces |
| [RTC](https://arxiv.org/abs/2506.07339) and [PACT-VLA](https://arxiv.org/abs/2610.28019) | Generates the next chunk while executing the current one, conditioning on newer observations before commit | Continuous motion can be corrected smoothly, whereas discrete events (send, click, mouse release) need separate handling |
| [Lumine 2](https://huggingface.co/LumineResearch/Lumine2) | Reports 5 Hz observation, 30 Hz keyboard sub-actions, 136 ms mean step latency, and 14.1 GB peak VRAM on an RTX 5090 D v2 | Steps may still generate reasoning before outputting actions; 30 Hz is not 30 independent model decisions per second |
| [OpenSkydive-9B pre-v0.2](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | Useful action-model baseline; the three-way architecture on its model card includes an external planner and ASR | Public results do not show a single 9B model learning all concurrent capabilities end to end |
| [Never Stop Thinking](https://arxiv.org/abs/2609.17416) | Interrupt-and-resume scheduling may also work, emphasizing verifiable outcomes | Must be compared directly against this lower-cost approach before justifying a new trained architecture |

Taken together, these papers support individual components but do not establish the full combination or claim research novelty.

## 3. Recommended Architecture

Use a single jointly trained model with a fast state, a slow state, and an action output. The fast and slow branches share input encoding and task representations and exchange information through explicit state reads and writes. Version 1 may freeze existing vision encoders and language backbones, focusing new work on temporal modeling, correction propagation, state updates, and action selection rather than passing messages between two independent chat models.

```mermaid
flowchart LR
    F["Changed Desktop Frames (Full Overview + Local Text)"] --> B["Timestamped Event Buffer"]
    U["User Increments (Text Edits / Speech Features)"] --> B
    R["Execution Receipts (Actual Point, Focus, Result)"] --> B
    B --> Fast["Fast State"]
    B --> Slow["Slow Reasoning State (Plan & Validity Conditions)"]
    Fast <--> Slow
    Fast --> Act["Short Actions & Wait"]
    Act --> Check["Local Commit Check"]
    Check --> Env["Actual Environment Feedback"]
    Env --> Slow
```

1. **Inputs**: Each event carries capture timestamp, arrival timestamp, source, window, and version. Recent frames may overwrite older ones, whereas corrections, key releases, and execution receipts must stay ordered; ASR revisions replace uncommitted drafts. Training masks follow actual arrival timestamps so the model cannot peek at complete utterances or future frames.
2. **Fast state**: Consumes the latest local visual features, incremental instructions, confirmed execution outcomes, and the latest valid plan. Outputs coordinate distributions, action types, wait/cancel signals, and plan staleness. Allowed to pause or adjust trajectory while slow reasoning is still running; never treats a predicted action as an already completed fact.
3. **Slow state**: Splits long reasoning into resumable small steps, cross-attending to newly arrived events at each step while tracking goals, constraints, completed progress, and pending conditions. Start by testing recurrent latent vectors paired with supervised subgoal outputs against explicit short text reasoning; recompute locally when new evidence conflicts, falling back to full invalidation.
4. **Consistency**: Slow-branch outputs carry an intent version and dependent UI elements. Publication checks both version and dependencies so late results cannot overwrite a newer goal, while irrelevant cursor blinking should not invalidate an entire reasoning pass. The model learns to flag when a plan needs updating, while final authorization remains with the executor.
5. **Execution and stop control**: Continuous pointer motion may be precomputed in chunks, while discrete commits release only the currently verified step. Waiting is permitted when no valid plan exists, focus is lost, or the UI shifts. Human stop and permission revocation stay independent of the model and GPU. All experiments remain inside simulated environments.

**Single-GPU scheduling target**: Start with 5 Hz visual updates (200 ms per cycle), handling text corrections, stops, and input receipts as event-triggered interrupts. Target a 50 ms interval for the slow branch to read new events by slicing reasoning into micro-batches that finish within that budget; 50 ms is an unverified target. If a new screen change barely misses a 5 Hz sample, waiting for the next tick alone approaches 200 ms, so faster response requires local change-triggered capture. Even with two CUDA streams, profile timelines for long-kernel blocking, memory-bandwidth contention, and queue buildup.

## 4. What Was Actually Run

A 13,736-parameter shared network ran locally on CPU using PyTorch 2.12.1. At each step, the model takes the previous state, a position table for 4 symbols, the current transition table, and a correction flag, jointly predicting the target position and next state under separate supervision. Each sequence requests a switch to the paired symbol at one random step, after which every subsequent step must follow the new path. Training unrolled 6 steps and evaluation unrolled 24 steps across 3 random seeds sharing the same 2,048 test sequences; the table reports seed means.

| Input Handling for the Same Model | Correction-Step Accuracy | Final-State Accuracy | Mean Wrong Actions / Sequence |
|---|---:|---:|---:|
| Update action and state at correction step | 99.90% | 100% | 0.001 |
| Correct current action only | 99.90% | 0% | 11.462 |
| Delayed 3 steps, applied at arrival time | 0% | 32.42% | 9.401 |
| Delayed 3 steps, replayed from original timestamp | 0% | 100% | 3.000 |

Run `python research/stream_probe.py` to regenerate [results.json](./results.json). During training, a switch occurs with 25% probability per step; during testing, each sequence switches exactly once. All conditions share the same weights and test sequences; the replay condition restores past state for free without charging recomputation time.

> [!IMPORTANT]
> **Limited evidential strength.** This is a 4-symbol permutation task with structured inputs and a known initial state. Because permutations never reconverge after taking a wrong branch, 0% final-state accuracy for "correct current action only" is a property of the task. Actions also do not alter the next frame. This probe checks causal state updates and input-handling policies in a shared network; it does not implement a full fast/slow model, real pixels, or speech input, nor does it establish physical parallelism, general reasoning, hardware latency, or superiority over a serial baseline. A handwritten state machine solves the same problem.

## 5. Training and Resource Estimates

**Local hardware snapshot**: `nvidia-smi` detected an RTX 5090 with 32,607 MiB VRAM (13,486 MiB free and 89% GPU utilization at the time of inspection—a point-in-time snapshot; the CPU probe above did not use the GPU). The public [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) model is a first-round vision-language backbone candidate, subject to measured throughput.

- At 2 bytes per parameter, raw BF16 weights take ~4 GB for a 2B model and ~18 GB for a 9B model before runtime overhead, visual features, caches, and activations. At 16 bytes per trainable parameter for mixed-precision Adam, full 9B training state is ~144 GB (varying by implementation). On a single GPU, freeze the backbone, cache features, and train 10M–100M added parameters first before deciding on low-rank fine-tuning.
- The [Lumine 2 training notes](https://huggingface.co/LumineResearch/Lumine2) report continued training from an existing 9B model across two stages of 250 + 21 hours on 256 H100 GPUs (~69,376 H100 GPU-hours). That reflects the scale of broad-coverage training rather than a starting budget for this project.
- Start by generating 10,000 simulated trajectories of ~20 seconds each (~1,000,000 frames at 5 Hz). Caching 64 BF16 feature vectors of width 1,024 per frame requires ~131 GB for features alone. Cache 1% first to benchmark throughput, accuracy, and disk usage before scaling up. At a measured training throughput of `R` frames/s, 3 epochs take roughly `3,000,000 ÷ R` seconds, excluding pre-encoding and online interaction.
- Datasets should cover paired before/after correction branches, background changes requiring no response, delayed receipts, negation, disappearing targets, early stops, and long idle stretches. Split train and test sets by task template, application, and layout to prevent adjacent-frame leakage.
- Stage training in three phases: Phase 1 supervises action type, coordinates, plan state, stop, and staleness; Phase 2 injects random inference latency, model-induced mistakes, and recovery trajectories; Phase 3 considers closed-loop optimization over terminal state, erroneous commits, and latency, avoiding rewards that favor excessive action frequency or haste alone.

### First-Round Backbone Selection (2026-12-21)

Selected the official post-trained Safetensors release of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Exact revision details live in [backbone.json](./backbone.json), where `prototype` marks the project's experimental configuration; the 2B model above remains available as a lighter baseline.

- The official model card reports 60.3 on ScreenSpot Pro and 35.6 on OSWorld-Verified, compared with 65.2 and 41.8 for the 9B variant. Neither benchmark measures mid-inference correction latency. Selecting 4B preserves single-GPU headroom for added branches and training activations.
- The [weight index](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/model.safetensors.index.json) totals 9,319,737,856 bytes (~8.68 GiB) excluding caches and activations. The pinned revision is downloaded to `models/Qwen3.5-4B`, with all 14 repository files verified and all 738 tensor names matching the shard index (see [Development Environment](../DEVELOPMENT.en.md)).
- The [pinned config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json) has both visual output and text hidden dimensions equal to 2,560. Preserve image grid positions, freeze the backbone, cache visual features, and project them to 512 dimensions via a new head; train state updates alongside point, wait, and cancel outputs on incremental Chinese text, using the full model as a frame-by-frame baseline (see the [Transformers integration docs](https://huggingface.co/docs/transformers/model_doc/qwen3_5)).
- At the same parameter scale, [GUI-Owl-1.5-4B-Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-4B-Instruct) is a strong desktop baseline, self-reporting 48.2 on OSWorld-Verified (evaluation setups may differ). Round 1 prioritizes validating state rewriting on a general backbone; if errors stem primarily from target grounding, re-evaluate the specialized model on the same Chinese interfaces.

## 6. Decisive Questions for the Next Round

The research prototype is estimated at ~4–6 weeks for 2 engineers, assuming existing encoders, procedurally generated synthetic GUIs, and incremental text input; native speech co-training and real-desktop generalization are budgeted separately.

1. **Week 1**: Build a simulated window with execution feedback covering drag revisions, menu reordering, form corrections, popup interruptions, and coreference continuation. Randomly assign two opposite follow-up instructions to identical histories to verify that behavioral divergence is caused by the new input.
2. **Weeks 2–3**: Compare three variants—(A) an interruptible, resumable serial model; (B) a shared backbone with dual action and state outputs; and (C) variant B plus a concurrently updatable slow state. Run ablations masking corrections and removing state version checks while matching model size, GPU time, visual input, and external stop logic.
3. **Weeks 4–6**: Move from structured observations to rendered pixels, then connect streaming speech transcription. On unseen layouts, measure long-task retention, correction response P50/P95, stale actions per correction, false-stop rate, throughput, VRAM, and inference timelines. Time speech corrections from the end of the disambiguating word while reporting ASR latency separately.
4. **Sample size and go/no-go gates**: Use at least 500 paired branches and compute confidence intervals paired by task template. Provisional proceed gates: relative to the strongest baseline, variant C must cut post-correction stale actions by at least 30%, drop standard task success rate by no more than 2 percentage points, and emit zero actions from either old or new plans after a forced stop takes effect. If the baseline already reaches zero errors, compare latency or cost instead; expand sample size when intervals remain inconclusive.
5. **Pruning criteria**: If B matches C, keep B. If serial interrupt-and-resume matches both, there is no evidence for a more complex parallel architecture. If small-text legibility or OS input latency dominates the bottleneck, fix those stages first.

A worthwhile research contribution enables new instructions to simultaneously revise an in-flight action and unfinished multi-step reasoning while preserving task progress at matched compute. The most informative outcome will be mapping the exact latency and task-complexity regime in which this mechanism wins.
