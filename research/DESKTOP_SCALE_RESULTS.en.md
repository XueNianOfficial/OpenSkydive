# Scaling a desktop policy on two development sets

[中文](DESKTOP_SCALE_RESULTS.md) · [Protocol](../docs/desktop-scale.en.md) · [Ubuntu data](DESKTOP_CONTINUITY.en.md) · [V1 test results](DESKTOP_RESULTS.en.md)

OpenSkydive · 28 December 2026

**The larger model fell short of the preregistered threshold for changing the default.** With the same combined training data and update count, increasing trainable parameters from 24,655,647 (L) to 98,484,015 (X) raised the joint hit rate from 22.1815% to 22.6498%. The primary difference, XU−LU, was **+0.4683 percentage points** with a **95% interval of [−0.0036, +0.9392]**. Training took 1.99 times as long on average, and peak reserved GPU memory rose from 4 GiB to 9 GiB.

## Design and results

AgentNet V1 covers Windows and macOS. V2 covers Ubuntu. Their training sets contain 47,685 and 34,439 action examples respectively. We trained each configuration from scratch with two seeds, 6,000 updates per seed and 32 action examples per update. Runs with auxiliary video used another 16 frame triplets from computer-use-large per update to predict visual change. Compute and time varied across configurations.

Inputs included a 384×224 image, an adjacent previous frame when available, the task instruction and up to eight prior actions. A joint hit requires the correct action and an emitted point within Euclidean distance 0.05 of the target in normalized coordinates. V1 had 5,013 labeled points among 5,961 development rows. V2 had 5,661 among 7,381. All point-labeled rows count, including missed predictions. We averaged the two seeds within each split, then gave each split equal weight.

| Run | Action training data | Video | V1 joint % | V2 joint % | Equal weight % | Training s/seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LV | V1 | Yes | 20.4269 | 13.9021 | 17.1645 | 510.23 |
| XV | V1 | Yes | 21.2248 | 13.8491 | 17.5370 | 1095.09 |
| LU | V1 + V2 | Yes | 17.8835 | 26.4794 | 22.1815 | 527.04 |
| XU | V1 + V2 | Yes | 18.2725 | 27.0270 | 22.6498 | 1048.12 |
| X0 | V1 + V2 | No | 18.2924 | 26.8945 | 22.5935 | 704.80 |

Differences below use unrounded scores and are in percentage points. Each interval is for the equally weighted difference. We paired results by row and resampled connected groups independently within each split 10,000 times. The percentile intervals hold the two training seeds fixed and omit variation across possible training runs.

| Comparison | V1 change | V2 change | Equal-weight change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| XU−LU | +0.3890 | +0.5476 | +0.4683 | [−0.0036, +0.9392] |
| XV−LV | +0.7979 | −0.0530 | +0.3725 | [−0.1037, +0.8325] |
| XU−XV | −2.9523 | +13.1779 | +5.1128 | [+4.3199, +5.9297] |
| LU−LV | −2.5434 | +12.5773 | +5.0169 | [+4.2211, +5.8010] |
| XU−X0 | −0.0199 | +0.1325 | +0.0563 | [−0.3975, +0.4958] |

The primary difference was positive for both seeds (+0.7186 and +0.2180 points) and on both splits. It fell below the required +1 point, and the lower interval bound fell below zero. At 3,000 updates the primary difference was −0.3158 points. This was a halfway check within the same learning rate schedule. All other comparisons were secondary.

Adding Ubuntu demonstrations improved X by 13.18 points on V2 and cost 2.95 points on V1. The change in training data also changed example reuse and class weights. Auxiliary video reduced mean absolute visual-change error on nonstatic triplets from 0.12024 to 0.04555. The two seeds disagreed on the direction of the XU−X0 joint hit rate difference, so the evidence does not establish that video improves joint hits.

## Errors and input sensitivity

XU reached an action macro F1 of 23.70% on V1 and 40.86% on V2. It predicted a simple click for 2,739 of 3,584 other actions on V1 and 2,332 of 5,144 on V2. It missed 574 of 620 stops and 591 of 938 respectively. These counts include one prediction per seed on each shared development row.

We swapped nonempty instructions across groups only when their visible text differed after truncation. Among the 4,507 and 5,390 affected point-labeled rows, XU joint hits changed by +0.067 and −0.111 points. Removing action history reduced joint hits by 8.303 and 6.871 points on 4,709 and 5,210 eligible rows. Removing the prior frame and its validity and timing inputs reduced them by 2.535 and 8.186 points on 848 and 5,210 eligible rows. The small swap effects provide little evidence of instruction following.

## Inference latency and limits

We measured only V1 development examples. Each of ten final models ran 96 paired single-example trials per scenario, for 3,840 pairs. Timing began with the inputs ready on the host and ended when the host received an action and coordinates. It excluded screen capture, cache preparation, dispatch and application response. Each latency column gives the worst scenario p95 across the ten models.

| Scenario | Worst full p95, ms | Worst cached p95, ms | Models with lower cached p95 |
| --- | ---: | ---: | ---: |
| Stable instruction | 10.2559 | 9.4161 | 9 / 10 |
| Changed instruction | 9.9557 | 9.5762 | 7 / 10 |
| Missing prior frame | 10.0731 | 9.4270 | 8 / 10 |
| Reset | 10.1681 | 10.0163 | 7 / 10 |

Neither path exceeded 30 ms. The slowest individual runs were 14.5201 ms for full computation and 14.8621 ms for caching. There were no action disagreements, and the largest coordinate distance was 0.000006655. Caching lowered p95 in 31 of the 40 model and scenario combinations and raised it in 9. Internal heatmaps still differed numerically.

Training, evaluation and timing took about 2 hours 29 minutes on one RTX 5090. The project reserved the timing window exclusively. A separate resident GPU service showed zero engine usage in a sample taken after the run. Independent system load records did not cover the full timing window. These figures apply only to this measurement and carry no guarantee for another run or for V2.

The first pilot failed its process shutdown check. After an update to external supervision, the new pilot and the full study exited cleanly. An independent review found no discrepancies in 14,779 checks. The experiment measured single-step development predictions, left the test sets untouched and executed no desktop actions. End-to-end task success remains unknown.
