# Stage 6 · Action Prediction and Frame-Based Error Recovery

[简体中文](./PREDICTIVE.md) | English · [Project Home](../README.en.md) · 2026-12-22 · [36-Transition Interactive Replay](./predictive_replay.html) · [Experiment Results](./predictive_results.json) · [Code](../openskydive/predictive/) · [Regression Tests](../tests/test_predictive.py)

The model now checks click outcomes against the next frame. Across 64 new maps where a dropped first move, a deflected move to another junction, a failed pickup, and a temporary road closure all occur within the same episode, the new version finishes 64/64 tasks with 192 mid-run switches (three per episode) and 0 stale clicks committed. Reusing visual outputs only for pixel-identical tiles produces 64 click traces identical to full-frame encoding on every step.

## From Prediction to Action

[The transition network](../openskydive/predictive/model.py) adds 33,151 trainable parameters. Given current visual features and five candidate actions, it predicts the next frame's locations, exits, zero-mean grayscale thumbnails, carrying state, and regions lacking usable previous-frame coverage. In-place interaction and staying stationary share the geometric branch; the model does not synthesize pixels for unseen regions.

1. Before acting, compute five candidate transitions: up, right, down, left, and in-place. Upon submitting a click, combine the chosen prediction with the current instruction GRU to anticipate the next subgoal.
2. When the next frame arrives, [the executor](../openskydive/predictive/agent.py) scores each candidate against observed semantics and texture while excluding the two tiles most affected by the player marker. If error is too high or candidates are too close, it stops emitting actions. Only confirmed displacement aligns the spatial GRU; user switches, route changes, or location/carrying mismatches all invalidate the stale subgoal.
3. Once a transition is confirmed, source tiles look up the previous CNN output. Only byte-identical tiles are reused while changed tiles are re-encoded, so a wrong prediction cannot let modified tiles bypass visual inspection.
4. Stage 5's streaming Chinese controller continues to handle input interruption, command confirmation, and late-result rejection. The predictive branch does not call handcrafted RGB registration, though fixed 5×5 viewports, five displacement classes, manual error thresholds, relative memory shifting, and local graph-planning rules remain.

## Single-Step Prediction

[Training](../openskydive/predictive/train.py) uses 3,024 successful actions from 112 7×7 maps, optimized for 600 steps against next-frame visual readouts with viewport overlap masks. Early models tended to track the player marker, which was addressed by reweighting texture loss and adding carried-item movement samples. The table below evaluates 648 transitions on 24 held-out maps using the frozen vision encoder from training.

| Metric | Repeat Previous Frame | Action Prediction |
|---|---:|---:|
| Overlapping location & 4-way exits all exact | 6,104/13,320 | 13,320/13,320 |
| Carrying state correct | 576/648 | 648/648 |
| Normalized texture MAE | 0.154 | 0.064 |

Semantic accuracy measures agreement with the next frame's CNN readout and cannot rule out cases where the CNN misclassifies both frames consistently. Standalone motion detection identifies all 389 valid single-step displacements across 128 10×10 maps and rejects 128/128 long-range jumps; arbitrary continuous viewpoint changes were not tested.

## Perturbation Ablations

[Closed-loop evaluation](../openskydive/predictive/evaluate.py) uses held-out Chinese vectors. Each episode switches primary → backup → primary → backup and delivers after a return-trip road closure. The first map set uses seeds `9810–9873`. Enhanced perturbations add one deflected move and one failed pickup on top of standard faults; the alternating-brightness condition additionally adds 16 (clamped) to all RGB channels on every other step.

| Condition | Full Task Success |
|---|---:|
| Original registration, enhanced perturbations | 64/64 |
| Infer motion from click direction without visual check | 55/64 |
| Prediction checked against observation, enhanced perturbations | 64/64 |
| Original registration, alternating brightness | 0/64 |
| Handcrafted registration + tile zero-mean, alternating brightness | 57/64 |
| Prediction checked against observation, alternating brightness | 57/64 |
| Adapted CNN + zero-mean handcrafted registration, alternating brightness | 64/64 |
| Adapted CNN + visual prediction & tile reuse, alternating brightness | 64/64 |

> [!NOTE]
> Resolving the final 7 brightness failures comes primarily from visual adaptation. Adding +16 brightness to 4,096 independent tiles caused 145 location errors in the old CNN; after [exposure-adaptation fine-tuning](../openskydive/predictive/adapt.py) for 550 steps on separate weights, all 4,096 tiles classify accurately at 0, +16, −16, and +24 offsets. The zero-mean handcrafted baseline also completes 64/64, so there is currently no evidence that learned displacement is more accurate than that simpler baseline.

A second map batch (seeds `16000–16063`) verifies full encoding against tile reuse after adaptation. Both groups finish 64/64, confirming 2,597 click outcomes, detecting 128 no-ops, 64 unexpected moves, and 64 blockages per group, and recording 2,405 verified subgoal readouts each. The interactive replay comes from seed `16000` and matches the saved trace: frames come from the simulator, the middle panel draws predicted classes, and blockage events show the expected stationary view.

## Live Latency

[The live benchmark](../openskydive/predictive/live.py) interleaves three configurations on the same 12 10×10 maps calling local `Qwen3.5-4B`. All three complete 12/12 tasks and 36/36 switches with step-for-step identical click traces. This benchmark runs under standard perturbations, separate from the enhanced-perturbation evaluation.

| Configuration | Frame Processing Median | Frame P95 | Final Text to New Action Median | New Action P95 |
|---|---:|---:|---:|---:|
| Stage 5 | 2.16 ms | 2.58 ms | 5.20 ms | 14.90 ms |
| Predictive, full vision | 2.40 ms | 2.89 ms | 5.29 ms | 15.24 ms |
| Predictive, change-based reuse | 2.09 ms | 2.53 ms | 4.99 ms | 14.83 ms |

Change-based reuse is the new executor's default setting. Across 586 valid observations it reuses 10,320/14,650 tiles, cutting median frame-processing time by 12.9% versus predictive full vision. Differences in final-text-to-action latency are small and do not establish a consistent speedup over Stage 5. Median latency from the first text chunk to a new click is 27.36 ms; timing ends at the simulator commit interface and excludes real desktop latency and speech recognition.

## Reproduction

Run from the repository root with weights from Stages 1–5 and the local Python environment. Stage 6 weights reside in `artifacts/predictive/`; rerunning training updates only this directory while leaving Stage 1–5 weights untouched.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m openskydive.predictive.train
& $py -m openskydive.predictive.adapt
& $py -m openskydive.predictive.evaluate
& $py -m openskydive.predictive.evaluate --adapted
& $py -m openskydive.predictive.live
& $py -m openskydive.predictive.report
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q
```

In Python, import `Agent` and `load_models` from `openskydive.predictive.agent` and `load_transition` from `openskydive.predictive.model`, construct the executor via `Agent(*load_models(), transition=load_transition())`, and pass it to Stage 5's `Controller`.
