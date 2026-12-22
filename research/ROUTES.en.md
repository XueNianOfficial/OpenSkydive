# Continuous Cross-Step Reasoning and Mid-Execution Plan Revision

[简体中文](./ROUTES.md) | English · [Project Home](../README.en.md) · 2026-12-21 · [Summary & First Trace](./route_results.json) · [Implementation](../openskydive/routes/) · [Automated Tests](../tests/test_routes.py) · [Development Environment](../DEVELOPMENT.en.md)

In a simulated task with a structured map, the system can switch targets before an action is committed, reuse the backup route accumulated earlier, return to the initially selected drop-off point after pickup, and replan when the return route hits a blocked edge.

> [!NOTE]
> This experiment verifies online reasoning and execution coordination in a bounded task. It does not test real desktops, natural speech, or open-ended tasks, nor does it show that general neural reasoning outperforms traditional graph search.

## A Real Execution Trace

The user first registers `35` as the primary station, `27` as the drop-off point, and `41` as the backup station. Starting from `9`, the system moves through `46` and `12` to reach `28`. While the next simulated keypress is still in flight, it receives `"还是去备用站吧"` ("Let's go to the backup station instead") and cancels the pending action. At that point, the model has already run 17 update rounds; reading out the backup-station branch, it continues through `12`, `44`, and `43` to reach `41`. Pickup confirmation switches the target back to `27`, but the original return exit immediately closes and the pending move is rejected. Recomputing on the updated graph, the model reaches `27` via `29`, `44`, `24`, `28`, `39`, `37`, and `4`, committing 15 steps in total.

## Reasoning Mechanism and Boundaries

1. [Chinese events and visual inputs](../openskydive/routes/features.py): Local `Qwen3.5-4B` stays frozen while a 5-class head is trained to separate three location registrations and two departure commands. Location IDs come from the node selected by the user in the simulator; the model reads only the current selection. All 30 training phrases and 10 held-out phrases are classified correctly in this run, though the vocabulary and intent scope are narrow.
2. [Cross-step state](../openskydive/routes/model.py): Explicit memory stores the three locations, current target, and pickup state. The neural planner maintains a `nodes × 16` hidden state field per target. Each round propagates neighbor information through a shared two-layer MLP, aggregates with max pooling, and anchors the destination using a target vector. Information travels at most one edge per round, so already-reached nodes do not have to be recomputed from scratch. Action scores come from a learned readout over neighbor hidden states.
3. [Training](../openskydive/routes/train.py): Adds 169,893 trainable parameters, optimized for 240 steps on CPU over 2,048 random 4×4 road networks unrolled for 8 rounds each. For shortest distance `d`, the supervision target is `0.88^d` once reached by propagation and `0` beforehand. Shortest-path algorithms are used only for training supervision, problem selection, road-closure simulation, and scoring; the inference network receives no distances, reference paths, or future instructions.
4. [Execution](../openskydive/routes/session.py): Each node's exits carry random color encodings, and the simulator provides a structured adjacency list. The Stage 1 vision head locates the matching color from a four-button screenshot. When a new instruction arrives, commits are frozen before Qwen text encoding runs. Version and frame checks block stale actions and slow-branch writebacks, while a fresh input token prevents older text encodings from overwriting newer instructions. State is reused whenever the destination remains among known candidates; topology changes invalidate route state while preserving earlier location bindings.
5. Boundary of responsibilities: The simulator maps pickup acknowledgment to the return phase, and controller code manages the three memory slots, waiting, and versioning. The model learns event classification and graph message passing, whereas phase transitions and commit checks are defined in code. Updating three branches in parallel costs more per round than tracking only the current target. Here, "continuous" refers to reusing and updating intermediate state across actions, not arbitrary-length context or true multi-stream GPU concurrency.

## Paired Experiments

Evaluation uses 512 newly generated 7×7 road networks with randomly renumbered nodes and varied edges and button layouts. Each map shares the same prefix for 2–5 steps before branching into either continuing to the primary station or switching to the backup station. Maps are chosen so the two optimal paths have mutually exclusive next moves, the unique shortest return exit can be closed, and a detour exists. In total, 1,024 episodes are run with a 25-step limit.

Large-batch replay uses precomputed frozen Qwen features and a lookup table of vision-head predictions, while the environment independently resolves each actual landing node. Optimal length is computed piecewise across the prefix, switch-to-pickup segment, and post-closure return.

| Control | Complete & Shortest Episodes | Mean Extra Rounds After Switch | Notes |
|---|---:|---:|---|
| Continuous update (all 3 targets) | 1,024/1,024 | 0.014 | Reused directly in 506/512 switches |
| Track current target only | 1,024/1,024 | 3.693 | Must re-propagate after switch; lower per-round cost |
| Replan before every action, keep bindings | 1,024/1,024 | 3.693 | 77.95 mean total rounds vs. 28.13 for continuous |
| Commit old action before handling input | 512/1,024 | N/A | All eventually arrive; switched group averages 17.625 steps vs. 15.625 with timely revision |
| Ignore road closure | 0/1,024 | 0.014 | Fails when simulator rejects closed exit |
| Keep last instruction only | 0/1,024 | N/A | Loses location-to-node bindings and stops by design |
| Single reasoning round only | 0/1,024 | N/A | Start-to-target distance exceeds 1-hop horizon |
| Random message network, trained text head | 0/1,024 | N/A | Same random seed; fails to finish departure prefix |

The continuous group reduces reasoning rounds by roughly 64% compared with replanning from scratch. That demonstrates fewer repeated planning steps, not an automatic reduction in end-to-end wall-clock time or GPU usage. The strongest replanning baseline matches the continuous group in final success rate; the single-round, memoryless, and ignore-closure controls deliberately remove required signals to isolate each mechanism.

## Concurrency and Timing Verification

- [Controlled interleaving](../openskydive/routes/evaluate.py): Uses the first 64 maps. Threads place a simulated action in the key-down state while an older planning pass has finished computing but not yet written back, then inject new input. All 64 episodes finish on shortest paths, discarding 64 stale states and 128 stale actions (half caused by return-trip closures). This tests an intentionally constructed race condition.
- [Live demo](../openskydive/routes/live.py): Uses the first 10 maps. Qwen encodes 183 rendered frames and Chinese instructions live, and the vision head recomputes positions. CPU planning and simulated execution run on separate threads; simulated keypresses last ~100 ms, with input injected at ~20–60 ms and no barrier delaying release for correction. All 10 runs execute 6–19 planning rounds while the action is in flight, commit 0 stale actions, and follow shortest paths. Both the 10-map and 64-map sets are subsets of the 512 test maps above.
- Measured latency: From the Chinese string entering the controller to old-action thread exit takes a median of 2.41 ms (range 0.85–5.48 ms); text encoding and event handling finish at a median of 153.03 ms; and the first action on the revised route commits at a median of 197.89 ms (range 186.92–216.22 ms). Only interrupted actions use simulated key-hold duration, while new actions commit immediately in the simulator. Timing excludes speech recognition, real OS latency, and cold model loading, and runs with PyTorch fallback kernels.

## Reproduction

Run from the repository root while keeping Stage 1's `artifacts/features.safetensors`, `artifacts/policy.safetensors`, and the local Qwen directory. If precomputed features and weights are already present, running `evaluate` and `live` is sufficient. `features` and `live` use the GPU; all other stages run on CPU. Generated paired maps are cached locally after the first run, and a full rerun updates this stage's outputs without overwriting Stage 1 weights.

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed' }
foreach ($stage in 'features','train','evaluate','live','report') {
    .\.venv\Scripts\python.exe -m "openskydive.routes.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
.\.venv\Scripts\python.exe -m pytest -q
```

Model weights, paired results, controlled-thread traces, and live logs are written to `artifacts/routes/planner.safetensors`, `results.json`, `trace.json`, and `live.json`. Small-sample latency varies with system load.
