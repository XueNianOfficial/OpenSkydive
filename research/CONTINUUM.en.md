# Stage 11 · Full-Screen Visual Attention, Dynamic Object Memory, and Preemptible Execution

[简体中文](./CONTINUUM.md) | English · [Project Home](../README.en.md) · Decision Replay (locally generated `artifacts/continuum/live/index.html`) · [Three-Architecture Benchmark](./continuum_results.json) · [Concurrent Timeline](./continuum_concurrent.json) · [Retention Capacity Ablation](./continuum_retention.json) · [Source Code](../openskydive/continuum/)

On the Cloud Harbor virtual desktop, all three temporal models completed 20 / 20 tasks, and all 2,352 post-warmup decisions finished under 30 ms. Pure GRU was the fastest, and this task suite showed no success-rate advantage from the hybrid model. We recommend using pure GRU as the current low-latency baseline while keeping the hybrid architecture to test longer interruptions and longer history dependencies.

## Latency Boundaries

Evaluated on an RTX 5090 with PyTorch 2.12.1 on 1440 × 900 RGB8 frames. Each model runs independent visual computation and maintains independent task state. Single-step timing starts upon receiving the RGB array and covers host-to-GPU copy, full-screen localization, output readback, temporal inference, object retrieval and writing, pointer or character decoding, and output logging, stopping only after GPU results are read back on CPU and an executable command is ready. Selecting `wait` and `stop` is included; user wait duration is excluded. Warmup, screenshot capture, executor overhead, scheduler queueing, and replay file writing are reported separately or excluded from decision latency.

| Temporal Module | Policy Params | Tasks | Decision P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | ≥ 30 ms | Capture + Decision + Exec P50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure GRU | 98,369 | 20 / 20 | 1.55 | 2.92 | 3.34 | 3.78 | 0 / 784 | 44.31 |
| Pure Recurrent Transformer | 117,281 | 20 / 20 | 1.87 | 3.33 | 3.79 | 4.44 | 0 / 784 | 44.43 |
| GRU + Recurrent Transformer | 173,153 | 20 / 20 | 1.90 | 3.34 | 3.86 | 25.45 | 0 / 784 | 44.45 |

Policy parameter counts include shared input, attention, and output layers, excluding the frozen localizer and character readers. All three models share hidden width 96 without matched parameter counts. End-to-end cycle latency sums the per-stage timings of a single candidate model, excluding other models on the same frame and image writes. Because browser screenshot capture alone has a P50 of 38.88 ms, total cycle latency stays above 30 ms. The simulator advances in virtual time and cannot be used to infer real-world completion times.

A local spot-check on one Stage 10 reroute trajectory (dropping the first two steps) measured a single-step median of roughly 67.1 ms, including roughly 37.5 ms for Qwen visual encoding. Stage 11 switches to a dedicated visual front end and removes `Qwen3.5-4B` from the online path; both samples and models differ between the two measurements. Image input and five localization crop sizes are each warmed up and captured into CUDA Graphs, while the compact temporal core and readers run on single-threaded CPU, decoding fields on demand rather than computing every object at every step.

> [!IMPORTANT]
> On the same formal tasks, the [pre-optimization log](./continuum_before_results.json) recorded 7 steps at or above 30 ms. Because browser and host load also varied between runs, not all of the speedup can be attributed to CUDA Graphs. The slowest hybrid-model step spent 24.34 ms in temporal inference. Zero observed overruns do not constitute a hard real-time guarantee.

## Experimental Design and Remaining Constraints

- Trained on Stage 10's 24 demonstrations (936 steps) and validated on 8 demonstrations (312 steps). All three architectures trained for 450 epochs under fixed seed 311. Inputs are current-frame features, the previous action, and each model's recurrent state. Write and retrieval targets come from demonstrations during training; at inference, the policy reads no task names, workflow scripts, DOM elements, scores, or target coordinates.
- The shared visual front end fits 16 local visual queries on training frames, computes full-screen correlations, retains 8 row-wise peak candidates, and performs pixel-level verification and spatial weighting on the original image. The previous action drives learnable visual attention. The GRU updates its hidden state every step; the recurrent Transformer applies the same block twice per step, maintaining separate KV histories for the two rounds with a temporal-distance bias; the hybrid model chains both in series.
- Every task begins with an empty record table. The policy predicts whether to write and which panel view to read, appending a new entry containing timestamp, center coordinates, learned key, and visual value without overwriting earlier revisions. Retrieval ranks entries by query-key dot product and temporal distance, retaining up to 24 records and evicting the oldest when full. Station heatmaps attach to retrieved records and are fused in panel-relative coordinates within the same task to handle color changes on selected stations, assuming stable relative station positions inside the panel.
- Fixed screen origins and pre-allocated memory slots for order, inventory, and voucher have been removed. Remaining assumptions include 16 visual marker classes, three reader heads, panel dimensions, relative field positions, background-color alignment, and restricted action and character sets. Visual markers come from local demonstration crops. Unseen applications, display scaling, arbitrary occlusion, free-form Chinese instructions, and multi-hour memory growth have not been validated. The episode budget is 72 steps.
- Pilot runs revealed station mis-selections and step-ordering confusion on longer tasks, leading to heatmap fusion and temporal-distance bias. The [pilot log](./continuum_pilot.json) is archived separately; on the four failing scenarios, [regression retesting](./continuum_regression.json) succeeded 12 / 12 times across all three architectures. Formal evaluation uses four new order seeds (82731, 63192, 51873, 12842), each running transfer, temporary reroute, recall, split-warehouse archive, and external reroute. For the latter two groups, frames are shifted 12 pixels right and 10 pixels up, with the executor inverting click coordinates; every architecture passed 10 / 10 shifted runs. External reroutes are injected by the evaluator. Models share screenshots and execution outcomes while their actions match, branching from the shared history upon divergence. The 60 runs correspond to 20 paired scenarios and cannot be counted as 60 independent orders.
- The retention ablation fixes RGB frames from the first group's five successful trajectories and varies only the hybrid model's record capacity. At capacity 24, 39 / 39 memory-dependent outputs matched closed-loop reference commands; at capacity 1, 33 / 39 matched, with 6 errors (5 voucher IDs and 1 receipt ID). This metric compares commands on fixed frames and does not represent closed-loop success rate at capacity 1.

## Concurrency and Preemption

Three independent browser sessions each own a worker thread, previous action, object table, and temporal state. The scheduler selects ready higher-priority tasks first and round-robins equal-priority tasks by least-recent execution. Inference shares one set of weights and runs serially. Timed waits execute in the background so other sessions can proceed. Pauses take effect at action boundaries without retracting already-dispatched actions; signals arriving during a wait are queued, delivered once that action completes, and followed by a fresh screenshot on resume. This verifies in-process recovery only; durable recovery across process crashes is not implemented.

In the three-task concurrent run, the hybrid model completed 3 / 3 tasks in 131 steps, with 42 steps overlapping other tasks' waits and 4 priority preemptions. Decision P95 was 9.24 ms with a max of 24.08 ms. Task A read its voucher, was preempted by Task C, and resumed afterward. An external reroute arrived during the wait at step 23, invalidating the pending request once and updating the voucher from `YG-9276-R3` to `YG-9276-R4` and the seal code from `7270` to `8610`; the order was ultimately submitted once. Scheduling order and overlap counts depend on host speed.

## Replay and Reproduction

The replay includes all three models across the first group's five scenarios plus the merged-timeline three-task run. You can switch models, step with arrow keys, click a record ID to jump to its write frame, and expand “模型原始输出与细步耗时” (Raw Model Outputs & Sub-Step Timings) to inspect 29 action scores, write scores, candidate addresses and retrieval scores, visual attention, field or character logits, and click peaks and coordinates. Click peaks and regions are saved; full dense heatmaps are not. JSON step indices are 0-based while the UI is 1-based. Older replays omit these fields, and old pages link to the updated viewer.

The local environment already contains the virtual desktop, Edge, CUDA, training demonstrations, icons, Stage 9 pointer weights, and Stage 10 joint weights. To run a custom task (writing replays separately to `artifacts/continuum/runs`):

```powershell
.\.venv\Scripts\python.exe -m openskydive.continuum --task reroute --seed 86740 --layout 23844
```

Run the full reproduction pipeline in the order below. `features` and `train` update this stage's weights; start from `evaluate` if you only want to re-evaluate existing checkpoints.

```powershell
.\.venv\Scripts\python.exe -m openskydive.continuum.features
.\.venv\Scripts\python.exe -m openskydive.continuum.train
.\.venv\Scripts\python.exe -m openskydive.continuum.evaluate
.\.venv\Scripts\python.exe -m openskydive.continuum.concurrent
.\.venv\Scripts\python.exe -m openskydive.continuum.audit
.\.venv\Scripts\python.exe -m openskydive.continuum.replay
$env:OPENSKYDIVE_CUDA_TEST='1'
.\.venv\Scripts\python.exe -m pytest -q
```
