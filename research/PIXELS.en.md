# Stage 3 · Exploring and Revising Plans from Continuous Frames Alone

[简体中文](./PIXELS.md) | English · [Project Home](../README.en.md) · 2026-12-21 · [32-Frame Interactive Replay](./pixel_replay.html) · [Measured Results & Sample Trace](./pixel_results.json) · [Code](../openskydive/pixels/) · [Tests](../tests/test_pixels.py)

This stage evaluates closed-loop navigation under partial observability. Everything passed directly to the decision interface in Stage 2—the full map, start node ID, target locations, exit table, pickup receipts, and road-closure alerts—is removed. Each step, the agent receives only an RGB frame array and text instruction embeddings, and outputs screen click coordinates. Training uses simulator labels, while the evaluator can read hidden state to inject faults, measure localization error, and verify deliveries.

## From Frames to Actions

| Module | Input and Role |
|---|---|
| [Simulated app](../openskydive/pixels/panel.py) | Renders a local egocentric viewport each step; the primary station, backup station, and drop-off point are all hidden on frame 0. Clicking an adjacent tile scrolls the view, while clicking the current tile picks up or delivers. |
| [Vision and task heads](../openskydive/pixels/net.py) | Adds 206,243 parameters. A lightweight CNN predicts location types, exits, and carrying state; a subgoal head combines the instruction, current location type, and carrying state to pick primary station, backup station, return, interact, or stop. |
| [Localization, mapping, and planning](../openskydive/pixels/agent.py) | Estimates relative displacement by matching overlapping RGB content between consecutive frames, masking out the center marker and allowing zero shift. Stores only observed cells and exits, treating exits leaving the viewport as exploration frontiers, and updates revisited areas. |
| [Multi-step reasoning](../openskydive/routes/model.py) | Reuses the Stage 2 graph neural network to propagate scores in parallel for the three target locations and the exploration frontier. Explores while a target is unknown, then steers toward it once seen or remembered. Map updates clear stale path estimates; position and carrying state must be confirmed from new frames, as clicking alone does not advance the phase. |
| [Live correction](../openskydive/pixels/live.py) | Freezes the pending action upon new input before local `Qwen3.5-4B` encodes the Chinese text. Visual changes invalidate uncommitted actions, whereas duplicate frames do not interrupt execution. Stale inputs, outdated map plans, and duplicate commits are rejected. |

## How to Read the Replay

The replay is taken from seed `3000-B` and verified entry by entry against the saved evaluation trace. The agent knows only 15 cells on the first frame and 63 by the end. The left panel displays the exact pixels fed to the model, the right panel renders its internal memory at that moment, and the pink circle marks an uncommitted action. Buttons jump directly to three key events:

1. The first click is dropped. The frame stays still, so the agent holds its position estimate and retries.
2. Upon reaching the primary station to pick up, the user switches to the backup station. The pending pickup is canceled, and the next step leaves the primary station.
3. As the return trip starts after pickup, a road disappears from view. The pending action is canceled, a new route is chosen, and delivery is confirmed from visible state.

## Results and Controls

[The paired evaluator](../openskydive/pixels/evaluate.py) runs on 64 newly generated 8×8 maps. After sharing identical history, each map branches into confirming the original plan or switching to the backup station, with a 160-round cap. Chinese inputs use cached features of Stage 2 held-out utterances, while all views are rendered live by the simulator. Success requires picking up only the requested item, delivering it at the drop-off point, and confirming completion from a new frame.

| Condition | Full Success | Both Branches Succeed | Stale Clicks Committed After Closure |
|---|---:|---:|---:|
| Accumulated visual map | 128/128 | 64/64 | 0/128 |
| Current-frame local map only | 14/128 | 2/64 | 0/31 |
| Skip closure frame check before click | 128/128 | 64/64 | 128/128 |

The current-frame-only control retains relative displacement estimation and instructions, removing only historical cells and paths; 114 episodes timed out, and only 31 reached the road closure. Skipping the closure recheck still reaches 128/128 because the simulator rejects invalid clicks and lets the agent recover, showing why final success rate alone cannot verify safety. Across 3,260 observations in the full run, 0 localization errors occurred; checking 7,470 terminal cell records against the simulator found 0 type or exit errors, though this does not imply all unexplored cells were recovered.

### Live Mid-Execution Correction

Twelve additional 10×10 maps test concurrent switching. Pickup at the primary station simulates a ~120 ms hold, with a new Chinese instruction injected at 25–65 ms. Simulated keypresses, repeated frame inputs, background reasoning, and user inputs run on separate execution paths; every new text is encoded live, and frames go straight through the new vision network. During each switch, the camera thread repeatedly feeds the static view, and a changed frame is injected on the return trip.

| Measured from Input Arrival at Controller | Median | Min–Max |
|---|---:|---:|
| Old action thread confirms stop | 1.96 ms | 0.48–4.06 ms |
| New text parsed | 65.31 ms | 62.51–70.60 ms |
| First action on revised plan commits | 74.31 ms | 66.49–81.80 ms |

All 12/12 deliveries finish within at most 48 steps, with 0 stale clicks committed and 10–26 extra planning propagation rounds completed during the simulated hold prior to each switch.

> [!NOTE]
> Timing excludes text entry, speech recognition, cold model startup, and real OS latency, and only the interrupted click simulates a hold duration. Because Stage 2 used a different vision path and scenario, latency numbers across the two stages cannot be compared as a direct speedup ratio.

## Remaining Priors

- Training covers 12,288 labeled tiles, and joint prediction of location, carrying state, and exits is exact on all 2,048 held-out random tiles. The task head fits 32 preset state combinations covering pickup and return across two destinations. Qwen encodes text only; no general desktop vision model is trained.
- The interface layout is known: 240×240 frames, a 5×5 viewport, 48-pixel tiles, fixed centering, and 4-way adjacent movement. Icons and color palettes are perturbed within the same UI family. Cross-frame registration, frontier exploration, coordinate conversion, and cancellation checks are implemented in code; if tracking breaks, the agent stops rather than relocalizing from an arbitrary state.
- The environment is an in-memory simulated panel that neither captures nor controls a real desktop. These results show that cross-frame memory is necessary for this task, not that the approach generalizes to arbitrary software, icon systems, free-form text, or camera motion. The highest-value next control is dropping fixed grid dimensions and centering in favor of variable scaling, scrolling, occlusion, and irregular widget layouts.

## Local Reproduction

Run from the repository root. Requires the Stage 1 local model plus Stage 2's `artifacts/routes/planner.safetensors` and `inputs.safetensors`. New weights are stored separately; rerunning overwrites Stage 3 outputs, and `train` can be skipped when weights already exist. The read-only replay opens directly as an HTML file without Python.

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed' }
foreach ($stage in 'train','evaluate','live','report') {
    .\.venv\Scripts\python.exe -m "openskydive.pixels.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
.\.venv\Scripts\python.exe -m pytest -q
```

Weights are saved at `artifacts/pixels/pixel.safetensors`, alongside `training.json`, `results.json`, `online.json`, `frame_only.json`, `blind_commit.json`, and `live.json` containing training logs and raw evaluation records.
