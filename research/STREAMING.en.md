# Stage 5 · Streaming Chinese Instructions and Mid-Execution Switching

[简体中文](./STREAMING.md) | English · [Project Home](../README.en.md) · 2026-12-22 · [Measured Data](./streaming_results.json) · [Code](../openskydive/streaming/) · [Regression Tests](../tests/test_streaming.py) · [Stage 4](./RECURRENT.en.md)

On an RTX 5090, after the final text chunk arrives under the full streaming setup, median intent-classification latency is 7.89 ms for short utterances, 8.07 ms for medium utterances, and 8.66 ms for long utterances.

> [!IMPORTANT]
> These measurements come from a warmed-up, single-request delivery simulation that separates only primary station, backup station, and pause. They do not generalize to open-domain language understanding, speech transcription, or real desktop operation latency.

## Implementation

- [Runtime](../openskydive/streaming/runtime.py): Keeps the frozen `Qwen3.5-4B` BF16 backbone and captures layers 1–8, 9–16, and 17–32 as separate CUDA Graphs. Execution returns early once confidence reaches 0.98 at layer 8 or 0.95 at layer 16; otherwise it continues. Complete inputs are bucketed to 64, 128, 192, or 256 tokens; right padding only fixes tensor shape, while readouts use real input positions. Initial capture and warmup across all six shapes take ~3.47 s total, excluding weight loading.
- [Cache](../openskydive/streaming/cache.py): Stores recurrent states and convolution history for the 24 linear-attention layers along with key-value caches for the 8 full-attention layers. Reuses 28 fixed prompt tokens, checkpoints full 32-layer state after every committable 48-token body block, and retains a mutable tail of up to 64 tokens; padded tails and early-exited states are never checkpointed. Text updates retokenize and roll back to the longest usable prefix with identical tokens, with incremental work happening inside model execution.
- [Classifier heads](../openskydive/streaming/heads.py): Read features from the end of the generation prompt, the end-of-user marker, and the six preceding positions. Trained on 720 synthetic samples, with 90 validation samples used to pick thresholds; on validation, standalone heads at layers 8, 16, and 32 get 81, 85, and 87 correct respectively. Confidence is a classifier score, not a calibrated probability guarantee.
- [Default controller](../openskydive/streaming/controller.py): Cancels any pending action before waiting on the GPU. Non-final drafts update language state only and cannot submit actions. Final transcripts pass confidence and stop-phrase checks before binding directly to Stage 4's instruction GRU, with late results rejected by version number. Single-shot complete inputs use bucketed early exit; only sessions that already received drafts reuse incremental checkpoints.
- Session limits: One engine serially reuses GPU buffers while each session keeps its own checkpoints. Total sequence length caps at 256 tokens including the template. Empty inputs, overlong inputs, or reserved tokens keep the controller paused. Callers must mark final transcripts.

## Five-Way Ablation

[The bucketed benchmark](../openskydive/streaming/evaluate.py) runs on the same 108 held-out instructions—36 per length bucket and 12 per intent—split into two chunks with at most 5 characters appended in the final chunk. Timing covers everything from final chunk arrival through tokenization to CPU retrieval of the decision. Modes run in shuffled order sharing the same classifier heads. Table accuracy reflects the base policy (pausing below 0.60 confidence) before adding default execution guards.

| Mode | Short (47–60 tokens) | Medium (70–91 tokens) | Long (122–165 tokens) | Correct |
|---|---:|---:|---:|---:|
| Full layers, eager execution | 175.64 ms | 188.25 ms | 200.67 ms | 105/108 |
| Full layers, CUDA Graph | 15.40 ms | 18.75 ms | 25.00 ms | 105/108 |
| Graph + early exit | 7.72 ms | 9.54 ms | 12.79 ms | 107/108 |
| Graph + incremental cache | 15.61 ms | 15.63 ms | 15.63 ms | 105/108 |
| Graph + incremental cache + early exit | 7.89 ms | 8.07 ms | 8.66 ms | 107/108 |

Raw character lengths are 3–19 (short), 41–75 (medium), and 128–191 (long). Full streaming P95 latencies are 15.63 ms, 15.92 ms, and 21.84 ms. Across the 108 tails, 42 exit at layer 8, 47 at layer 16, and 19 at layer 32; committed prefix blocks always run all 32 layers.

Incremental caching carries a trade-off: short and medium inputs reuse only the fixed prompt, whereas all 36 long inputs reuse user body tokens for an average of 102.67 reused tokens. On long inputs, combined two-chunk median latency is 46.15 ms versus 32.89 ms for early exit alone; caching primarily reduces wait time after the final chunk arrives. Sending a complete long utterance in one shot through the incremental path takes 33.92 ms, which is why the default controller routes single-shot complete inputs to bucketed early exit.

For consistency verification, every appended sample matched recomputation from an empty session under the same configuration. An additional 36 full-sentence replacements and 120 interleaved appends, truncations, and prefix rewrites across two sessions all matched independent recomputation, with a maximum probability difference of 0 in the interleaved run. This check does not require bit-identical floating-point values across different shapes or exit depths.

## Mid-Execution Target Switching

[The concurrent benchmark](../openskydive/streaming/live.py) reuses Stage 4's simulated executor, screen observation, and background planner across 12 10×10 maps per mode (seeds `9710–9721`), switching targets three times per map once pickup has started while rotating short, medium, and long instructions. A 5 ms wait separates completion of the first chunk from delivery of the final transcript, while the camera thread repeatedly captures the current frame during pending commits. Every mode completes 12/12 episodes and 36/36 switches with 0 stale clicks committed.

| Mode | Final Chunk to First New Click P50 | P95 | From First Chunk P50 |
|---|---:|---:|---:|
| Eager execution | 181.37 ms | 208.40 ms | 363.34 ms |
| CUDA Graph | 19.95 ms | 27.06 ms | 43.85 ms |
| Graph + early exit | 8.03 ms | 19.26 ms | 30.52 ms |
| Graph + incremental cache | 16.56 ms | 18.13 ms | 38.25 ms |
| Full streaming | 7.55 ms | 15.93 ms | 30.66 ms |
| Default guards enabled, separate retest | 5.21 ms | 14.97 ms | 27.38 ms |

In the separate retest with default controller guards enabled, median time from the first chunk to execution-thread stop confirmation is 2.54 ms (P95 3.50 ms). Both batches are affected by host load, so the faster retest numbers cannot be attributed to the guard logic. First new click latency is measured only up to the simulator commit interface.

## Pausing and False Execution

The base policy misclassified `"去备用站这事先停一停"` ("Hold off on going to the backup station for a moment") as going to the backup station. The default controller raises the station-admittance threshold to 0.95 (chosen on validation) and adds stop-phrase checks. The first guard version falsely blocked utterances such as `"之前的安排作废，接下来请去主站"` ("Cancel the previous plan; next, please go to the primary station"). For `"作废"` ("void/cancel") and `"等我说完"` ("wait until I finish"), the revised rule requires the predicted new destination to appear explicitly afterward, while explicit stop commands still take priority.

[The supplemental stress test](../openskydive/streaming/stress.py) reports base predictions and controller-admitted intents separately. The first two sets were used while debugging guard rules; only the final 36-item set was held out after this revision for verification.

| Dataset | Base Correct | Controller Correct | False Execution on Pause | Valid Moves Paused |
|---|---:|---:|---:|---:|
| Original 108 | 107 | 107 | 0/36 | 1/72 |
| Extra 72 | 71 | 64 | 0/24 | 8/48 |
| New holdout 36 | 36 | 34 | 0/12 | 2/24 |

Across all 72 pause utterances, 0 were falsely executed; across 144 valid moves, 11 were paused and 0 chose the wrong station. Rule-based checks can still falsely block quotes, negations, or complex rephrasings. Pausing here restricts action submission and does not replace general safety checks, and the task still depends on synthetic templates, a fixed camera, and Stage 4's spatial priors.

## Reproduction

Uses the existing project virtual environment, local `Qwen3.5-4B`, and Stage 4 weights. Saved classifier heads and raw logs live in `artifacts/streaming/`. Training reuses frozen features in that directory when available, and running evaluations overwrites same-named result files.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m openskydive.streaming.train
& $py -m openskydive.streaming.evaluate
& $py -m openskydive.streaming.live
& $py -m openskydive.streaming.live --guarded
& $py -m openskydive.streaming.stress
& $py -m openskydive.streaming.report
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q
```

To integrate, initialize one `Engine` and call `warm()`, then pair each Stage 4 `Agent` with its own `Controller(engine, agent)`. Call `submit("改去", final=False)` ("switch to") followed by `submit("改去备用站", final=True)` ("switch to the backup station"), passing the full current transcript each time. To append raw text chunks directly, use the lower-level `Session.append()`, which returns intent only and does not submit actions.
