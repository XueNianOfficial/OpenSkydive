# Stage 4 · Screen Memory and Recurrent Planning

[简体中文](./RECURRENT.md) | English · [Project Home](../README.en.md) · 2026-12-21 · [Verified Data, Weight Summary & Sample Trace](./recurrent_results.json) · [Implementation](../openskydive/recurrent/) · [Tests](../tests/test_recurrent.py) · [Stage 3](./PIXELS.en.md)

In the partially observable delivery simulation, after removing hand-maintained coordinates, tile dictionaries, and target IDs, the model completes 128/128 episodes, matching Stage 3. The clearest gains come from keeping spatial state across frames and reusing planning results across actions. Both live benchmark runs show that latency after a mid-run switch is dominated by Chinese instruction encoding.

## Inputs and Architecture

[The executor](../openskydive/recurrent/agent.py) takes only 240×240 RGB frames and `Qwen3.5-4B` vectors for Chinese instructions, and outputs simulated clicks. The environment sends no coordinates, routes, progress flags, click acknowledgments, or closure alerts.

| Module | Implementation and Retained Priors |
|---|---|
| Perception | Freezes the Stage 3 CNN, slices along the known 5×5 grid, and reads locations, exits, and carrying state from class probabilities. Keeps RGB overlap registration supporting only static frames or single-step adjacent moves. |
| Spatial memory | Centered on the current viewport origin, 21×21 slots each run a shared 48-dimensional GRU. Every valid observation aligns and updates the full hidden state with zero input outside the viewport; identical frames are deduplicated while waiting on actions. No global coordinate accumulator or historical map dictionary. |
| Task memory | Freezes the existing Chinese classification head and feeds probabilities for both targets into a 16-dimensional event GRU. The task head combines instruction hidden state with center-tile probabilities to pick a target, interact, or stop, replacing standalone target IDs and item registers. |
| Recurrent Transformer | 16-dimensional, 2-head local attention with residual feed-forward layers and one scalar recurrent state per cell per branch, sharing weights across rounds. Propagates scores in parallel for primary station, backup station, drop-off point, and exploration frontier; shifts and reuses scores when the map readout is unchanged, and reseeds when it changes. |
| Concurrency control | Version numbers and locks protect pending clicks and background outputs. New messages cancel old actions before encoding; stale language outputs, frames, or planning results cannot commit. |

> [!NOTE]
> Structural priors remain: after reading locations and exits from the GRU, code still builds local connectivity masks, the four target branches, exploration frontiers, and stopping conditions. Persistent state consists of neural hidden states, the previous frame, and the current planning cache. The model has not learned general visual localization, arbitrary UI parsing, or open-domain task decomposition; moving past the memory boundary or failing frame registration aborts decision-making.

[Training](../openskydive/recurrent/train.py) is a lightweight prototype adding 14,190 trainable parameters. The spatial GRU trains on 24-step random sparse write/overwrite sequences, and the instruction GRU trains on 6-step command sequences. The local Transformer trains on 2,048 5×5 graphs with offline shortest-distance supervision, alternating single-step teacher forcing and 8-round backpropagation. All modules are supervised separately and optimized jointly for 1,500 steps; the backbone is frozen and inference never calls shortest-path algorithms. Parameter counts and recurrence caps were sized for this simulated task.

## Ablation Experiments

[The main evaluation](../openskydive/recurrent/evaluate.py) reuses Stage 3's 64 8×8 maps (seeds `3000–3063`). Each map heads to the primary station first, then either confirms or switches to the backup station before pickup, with identical click traces up to the intervention. The first click is dropped, the return path is blocked after pickup, and episodes cap at 160 rounds. Chinese inputs use cached vectors of held-out utterances. Every condition uses the same weights with inference-time interventions, except the weak-memory baseline which is retrained separately.

| Condition | Success / 128 | Switch Success / 64 |
|---|---:|---:|
| Full model | 128 | 64 |
| Clear plan every action, keep spatial GRU | 128 | 64 |
| Clear spatial history and cross-frame plan | 13 | 4 |
| Cap planning at 1 round | 0 | 0 |
| Clear spatial history and cap at 1 round | 0 | 0 |
| Cap planning at 4 rounds | 57 | 22 |
| Cap planning at 8 rounds | 120 | 59 |
| Cap planning at 16 rounds | 128 | 64 |
| Replace attention with uniform average over valid neighbors | 128 | 64 |
| Feed only the latest command to instruction GRU | 128 | 64 |
| Replace new instruction with initial instruction | 64 | 0 |

- Clearing spatial history produces 115 timeouts. With spatial history kept, reusing planning across actions lowers average planning rounds from 54.47 to 33.06 (down 39.3%). Round counts measure planner invocations and do not convert directly into wall-clock time.
- Each round propagates information across at most one edge. The 1-round group cannot reach the frontier on the first exploration step and stalls in place, reflecting both the local receptive field and the rule rejecting unsupported actions. Depth caps bound cumulative planning depth; when a path is unavailable, the agent can still attempt exploration.
- Keeping only the latest command still succeeds because current commands do not reference earlier turns. Uniform attention also finishes every task. In a standalone component test on 32 new 10×10 graphs unrolled for 32 rounds across 3,168 non-target cells, learned attention selects a shortest-path next step 3,168 times versus 3,153 for uniform attention. This test feeds graphs directly and evaluates only the planner.
- On the same map set, switching targets three times in a row (primary → backup → primary → backup) completes 64/64 episodes across 192 mid-run instructions with 0 stale actions committed; each switch occurs right before pickup.

## Memory Retention

[The paired visual retention test](../openskydive/recurrent/retention.py) swaps two locations left and right. A script moves the camera past both ends, then shuttles along a third corridor for 0, 32, 128, 256, and 512 frames. Query frames in each pair are pixel-identical while the correct actions are opposite. Eight seeds vary textures and shuttle order on the same corridor layout, measuring both the first action and internal readouts of the two stations.

| After 512 Frames | First Step Correct | Both Sides Correct Pairs | Both Locations Read Correctly |
|---|---:|---:|---:|
| Full GRU | 16/16 | 8/8 | 16/16 |
| Weak-retention initialization | 16/16 | 8/8 | 0/16 |
| Spatial history cleared | 8/16 | 0/8 | 0/16 |

The weak-retention variant still picks the right first step, showing that checking actions alone overstates memory integrity. The initial variant set the update-gate bias to 5; the improved variant raises it to 10 and adds a negative bias to the observation-presence flag, keeping all parameters trainable. [Standalone slot probing](../openskydive/recurrent/check.py) enumerates 64 location-and-exit combinations: after 512 steps, the initial version reads 15 location classes and 8 exit patterns correctly, whereas the improved version reads 64/64 on both. This does not imply 512-frame retention under arbitrary complex visuals.

## Continuous Reasoning and Live Chinese Target Switching

[The concurrency benchmark](../openskydive/recurrent/live.py) uses 12 new 10×10 maps (seeds `9600–9611`) with three switches per map. While waiting on simulated clicks, the camera thread supplies copies of the current screen and the planning thread can keep running. When a new instruction arrives, local `Qwen3.5-4B` encodes it live before a replacement click is proposed and submitted; road closures deliver real visual changes. All groups finish 12/12 episodes with 0 stale commits across 36 interventions.

| Same-Batch Pairing | No Replan Needed After Switch | Stop Confirmed Median | First New Click Median | New Click P95 |
|---|---:|---:|---:|---:|
| Batch 1, paused | 16/36 | 2.52 ms | 100.60 ms | 131.53 ms |
| Batch 1, budget up to 8 rounds | 33/36 | 2.12 ms | 103.59 ms | 130.94 ms |
| Batch 2, paused | 16/36 | 2.57 ms | 170.68 ms | 189.09 ms |
| Batch 2, stop on demand | 33/36 | 2.33 ms | 169.39 ms | 187.96 ms |

New-click latency runs from input arrival to the simulator commit interface. Median language encoding (including instruction binding) is 103.38 ms in the fixed-budget background run and 169.02 ms in the stop-on-demand run. Noticeable variance appears across batches, and PyTorch runs the reference implementation; comparing only against each batch's paused baseline does not establish an end-to-end speedup. Timing excludes OS and real desktop overhead.

[Deterministic replay](../openskydive/recurrent/schedule.py) removes thread scheduling and language encoding to isolate reasoning reuse. Precomputing 8 rounds each time and discarding the result requires 98 extra rounds across 36 switches; keeping those 288 precomputed rounds drops extra work to 8 rounds. Stopping as soon as both targets have a next move cuts precomputation to 90 rounds while holding extra rounds at 8. All three modes produce identical action traces across all 12 maps. Relative to pausing, stop-on-demand mainly shifts planning ahead of the user's switch.

## Local Reproduction

Run from the repository root. Requires Stage 2 language features and planner plus Stage 3 pixel weights; the last two live runs also require local `Qwen3.5-4B` and CUDA. Trained weights are already present in the workspace, so training can be skipped. Raw traces and grouped results are saved under `artifacts/recurrent/`.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m openskydive.recurrent.train --short
& $py -m openskydive.recurrent.train
& $py -m openskydive.recurrent.check
& $py -m openskydive.recurrent.evaluate
& $py -m openskydive.recurrent.retention
& $py -m openskydive.recurrent.schedule
& $py -m openskydive.recurrent.live
& $py -m openskydive.recurrent.live --adaptive
& $py -m openskydive.recurrent.report
& $py -m pytest -q
```
