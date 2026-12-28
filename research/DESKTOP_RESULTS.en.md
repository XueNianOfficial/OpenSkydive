# Desktop policy V1 independent evaluation

[简体中文](DESKTOP_RESULTS.md) · English · [Reproduction](DESKTOP_REPRODUCTION.md) · [Study commands](../tools/desktop_reproduction/README.md) · [Training](DESKTOP_POLICY.md) · [Evaluation protocol](DESKTOP_EVAL.md)

**Scaling the model improved joint action and point accuracy. Extra recordings helped locate future visual changes, with no consistent gain in joint action and point accuracy.** The large mixed model got both the class and point right on 18.47% of steps with coordinates. Its two training runs recognized just 19 and 22 of 312 stop labels. These results do not support unattended control of a real desktop.

## What the evaluation measures

This offline study asks three questions. Can the policy predict an action class and a point from the screen before a human acts? Given two consecutive frames, can it locate changes in the next frame? How much do predictions change when the policy sees its own previous outputs on fixed human screen sequences? No corpus instruction was executed. The study did not measure task completion, recovery after a changed request, actual keystroke effects or acceptance of actions by an application.

We fixed three model sizes (768,063, 5,034,863 and 24,655,647 parameters) and two training conditions in advance. Both runs for each combination were evaluated after 3,000 updates, covering all 12 models. **Plain** training used 96,000 action-labeled examples per run including repeats, with change supervision available from adjacent screens. **Mixed** training added 48,000 unlabeled recording clips to the same labeled examples in the same order for each matched training run. It used more training compute. We did no checkpoint selection, tuning or retraining on the holdout.

We computed each metric separately for each training run and averaged the two results equally. Each step or clip has equal weight unless specified. Differences use unrounded values. Rate differences are in percentage points (pp). Brackets give paired 95% percentile intervals from 2,048 bootstrap draws. We resampled connected components built across both corpora within each benchmark, keeping samples within a component and the two training runs paired. These descriptive intervals have no multiple-comparison correction. They do not capture variation from new training seeds, different applications or changes in the data distribution.

### Split and audit

- The working set contained 59,607 action steps and 71,964 recording frames, totaling 131,571 frames. We checked partition isolation for original tasks, sanitized instructions, trajectories, recordings and visual matches across corpora. The 16,647 trajectories and recordings formed 14,670 components. No visible test instruction prefix occurred in training.
- The visual audit checked 1,459,896 cross-partition candidate pairs, including 1,664 pixel comparisons. It found no exact matches or near matches meeting the joint criteria. Near matches required a Hamming distance at most 3 on a 128-bit difference hash and mean and maximum absolute differences at most 0.75 and 24 on 48×28 grayscale thumbnails with intensities from 0 to 255. Semantically similar tasks and visual matches outside these thresholds may remain.
- The largest component stayed entirely in training. Its 18,684 frames included 18,678 frames from 37 recordings, or 32.87% of training recording frames, and 6 steps from two trajectories. Excluding this component from the training distribution increased the total variation distance between training and test application frequencies by recording frame from 0.04643 to 0.06920. Excluding that component lowered active localization for the training mean change map from 27.22% to 25.26%. Majority and last point held at 8.00% on Joint .05. We recomputed distributions and simple baselines only. The effect of retraining without this component remains unknown.

## Next action and point

The test set comprised 5,961 steps from 1,644 trajectories in 1,458 components. Inputs were the pre-action screen, the immediately preceding screen when available, a sanitized instruction prefix ending at a full character within 256 UTF-8 bytes, and up to 8 prior actions. Missing images and unknown actions were masked separately. Unknown elapsed time was set to zero. Current action labels, future frames, application identities and split identifiers were withheld from the policy.

Only 1,062 steps had an immediately preceding image and 4,899 lacked one. History was empty for 309 steps and included unknown classes for 22, too few for a stable comparison. The main study retained prior action records even when the corresponding screen was missing. Counting entries across history windows, 6,714 could be matched to retained images and 29,722 lacked an image. The same event can occur in multiple windows. Human action history could still aid localization when images were missing.

We took the highest-scoring of nine classes. Balanced accuracy and macro F1 weight classes with ground-truth support equally. Point and joint metrics cover only the 4,923 steps with labeled coordinates. Point MAE averages absolute errors on normalized x and y axes of the padded canvas. A hit requires normalized Euclidean distance within the stated threshold. A joint hit also requires the correct class. Drags are scored only at pickup. Proximity does not guarantee hitting a control. Typed content, key identity and drag endpoints were unscored. All entries except MAE are percentages.

| Method | Accuracy | Balanced accuracy | Macro F1 | MAE | Hit .05 | Hit .10 | Joint .05 | Joint .10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority and center | 67.89 | 11.11 | 8.99 | 0.19727 | 2.23 | 8.53 | 1.65 | 6.34 |
| Majority and training hotspot | 67.89 | 11.11 | 8.99 | 0.19948 | 2.36 | 8.67 | 1.67 | 6.32 |
| Majority and last point | 67.89 | 11.11 | 8.99 | 0.18063 | 11.64 | 24.11 | 8.00 | 18.55 |
| Repeat prior class and last point | 52.17 | 14.19 | 13.87 | 0.18063 | 11.64 | 24.11 | 6.50 | 14.10 |
| Training transition mode and last point | 67.89 | 11.11 | 8.99 | 0.18063 | 11.64 | 24.11 | 8.00 | 18.55 |
| Small plain | 68.21 | 18.08 | 19.40 | 0.17499 | 18.85 | 29.21 | 15.27 | 23.89 |
| Small mixed | 68.33 | 18.35 | 19.77 | 0.17411 | 18.53 | 28.75 | 14.91 | 23.48 |
| Medium plain | 67.92 | 18.55 | 20.12 | 0.16967 | 20.22 | 31.07 | 16.27 | 25.28 |
| Medium mixed | 68.04 | 18.28 | 19.90 | 0.16975 | 20.16 | 30.95 | 16.23 | 25.17 |
| Large plain | 67.98 | 19.36 | 21.45 | 0.16625 | 22.55 | 33.01 | 18.19 | 27.04 |
| Large mixed | 67.89 | 18.88 | 20.70 | 0.16497 | 22.85 | 33.26 | 18.47 | 27.15 |

The hotspot is the center of the busiest cell in a 48×28 grid of training points. The last point is the latest valid historical coordinate. Missing prior classes or points fall back to the training majority or hotspot, respectively. The transition baseline predicts the most frequent training class given the previous class. Large mixed exceeded the majority and last point baseline by 10.47 pp [9.36, 11.58] on Joint .05.

| Comparison | Joint .05 difference and 95% interval, pp |
|---|---:|
| Medium minus small, plain | +1.01 [+0.32, +1.70] |
| Large minus medium, plain | +1.92 [+1.31, +2.57] |
| Medium minus small, mixed | +1.32 [+0.66, +1.98] |
| Large minus medium, mixed | +2.24 [+1.61, +2.87] |
| Small, mixed minus plain | −0.36 [−0.85, +0.18] |
| Medium, mixed minus plain | −0.04 [−0.55, +0.45] |
| Large, mixed minus plain | +0.28 [−0.24, +0.83] |

The Joint .05 intervals for extra recordings span zero at every size. The large mixed model had 0.48 pp lower balanced accuracy than large plain, with a difference interval of [−1.00, −0.03].

### Failures and input dependence

The [class tables](DESKTOP_CLASSES.md) give counts, precision and recall for all nine actions by model and seed. With seeds 51271 and 51272, the large mixed models predicted stop 30 and 48 times, with 19 and 22 correct. Precision was 63.33% and 45.83%, while recall was only 6.09% and 7.05%.

Single clicks accounted for 4,047 of 5,961 steps. Across two runs on that same test set, large mixed predicted a single click 10,681 times out of 11,922 outputs. The runs identified 30 and 36 of 264 drags and 7 and 4 of 154 double clicks. Both missed every right click and pointer move, with only 89 and 7 examples respectively. Of 312 stop labels, 259 and 255 were predicted as single clicks in the respective runs. The stop label describes an action in a demonstration and cannot establish the reliability of an emergency stop system.

The following interventions kept both large mixed checkpoints fixed. The [shuffle](../tools/desktop_eval_data.py#L69-L81) cyclically reassigned distinct nonempty prefixes in a fixed order. It preserved empty-string positions and the set of nonempty prefixes, but prefix counts and word frequencies across rows could change. We use it only to diagnose dependence on instructions. Coordinate counts vary with input availability. The last two rows cover only steps with the immediately preceding screen. Differences are full input minus intervention.

| Intervention | Labeled points | Full Joint .05, % | After, % | Difference and 95% interval, pp |
|---|---:|---:|---:|---:|
| Black out both screens | 4,923 | 18.47 | 4.53 | +13.94 [+12.91, +14.98] |
| Clear action history | 4,923 | 18.47 | 10.43 | +8.04 [+7.15, +8.95] |
| Shuffle nonempty instructions | 4,923 | 18.47 | 18.31 | +0.16 [−0.07, +0.40] |
| Same shuffle, nonempty instructions only | 4,266 | 17.94 | 17.76 | +0.19 [−0.07, +0.48] |
| Remove previous screen | 874 | 20.82 | 18.54 | +2.29 [+0.57, +4.01] |
| Substitute previous screen for current | 874 | 20.82 | 10.58 | +10.24 [+7.93, +12.42] |

With both screens blacked out, classification accuracy fell to 48.58% while macro F1 rose to 23.34%. Class preferences can move the two metrics in different directions. Sanitized task instructions may describe more than the current step. The shuffle comparison cannot establish either understanding of language or complete disregard for it.

## Next-frame change

The recording test comprised 7,106 consecutive three-frame clips from 15 recordings in 14 components. The model observed only the first two frames and the actual difference in presentation timestamps between them. The third frame served solely to label change relative to the second. Mean absolute differences over RGB channels and each 16×16 pixel block, divided by 255, yielded a 14×24 change map. The active subset comprised 2,173 clips with mean whole-frame change at least 2/255.

Active localization measures whether the cell with the highest predicted change lands in the 34 cells with the greatest observed change. Ties on both sides receive fractional credit. Lower MAE is better. Active localization is a percentage.

| Method | All MAE | Active MAE | Active localization |
|---|---:|---:|---:|
| Zero change | 0.02337 | 0.07253 | 10.12 |
| Repeat previous change | 0.03146 | 0.08284 | 51.57 |
| Training mean change | 0.03945 | 0.07501 | 27.22 |
| Small plain | 0.13053 | 0.13615 | 51.31 |
| Small mixed | 0.03174 | 0.07156 | 59.13 |
| Medium plain | 0.14956 | 0.15290 | 52.04 |
| Medium mixed | 0.03148 | 0.07061 | 61.97 |
| Large plain | 0.15339 | 0.15722 | 57.11 |
| Large mixed | 0.03178 | 0.07117 | 61.48 |

Mixed training improved active localization over plain training by +7.82 [+6.09, +9.77], +9.93 [+6.63, +12.79] and +4.37 [+2.83, +6.80] pp for small, medium and large models respectively. Equal weighting by recording put medium mixed at 58.22%, below its 61.97% clip-weighted rate. Each of the three applications contributed five recordings. Their recording-weighted averages in ascending order were 50.13%, 59.85% and 64.68%. Many clips are correlated and there are only 14 independent groups. Generalization to other applications remains uncertain.

Medium mixed beat the repeat-change baseline by 10.40 pp [+7.18, +12.66] on active localization. Full input minus reversed frames, repeated current frame and a historical interval fixed at 1,000 ms yielded +15.48 [+10.32, +19.61], +9.36 [+4.00, +13.96] and −0.05 [−0.24, +0.07] pp respectively. Frame order affected localization. The comparison gives insufficient evidence that the model used actual elapsed time.

Both past and future gaps had a minimum, median and maximum of approximately 66.73, 1,000 and 1,001 ms. Future gaps were descriptive only. A check after scoring found that 68.55% of past gaps were within 2 ms of the fixed control, so the intervention changed little for most clips.

**Finding where change occurs and estimating its magnitude have different failure modes.** Across the full set of clips, predicting zero change gave the lowest mean absolute error. Even for active clips, the MAE difference for medium mixed minus zero was −0.00192 [−0.00580, +0.00127]. A change map does not encode user intent or verify that a specified action worked.

## History sensitivity appendix

Two replay arms saw identical human screens and instructions. Both reset at a break in trajectory, step or image continuity. One received preceding human actions from the same segment. The other received its own previous predicted classes and coordinates where applicable. Initial outputs had to agree. History is restricted to the current segment, and the subset of eligible steps also differs from the main study. The baselines are therefore not directly comparable.

Of 4,899 segments, 3,997 had a single frame and 902 had at least two. The longest had five frames. Depth counts preceding consecutive steps in the segment. A segment can contribute at multiple depths.

An output divergence means different classes or the same spatial class with normalized point distance greater than 0.000001. Across the 12 models, 883 to 902 segments per model first diverged at depth 1 and 0 to 18 never diverged. For class alone, 0 to 9 segments first diverged at depth 1. Among the 134 remaining eligible segments with no prior class difference at depth 2, 4 to 9 first diverged there. The point threshold detects tiny coordinate changes and cannot by itself identify a missed control.

| Depth | Current steps | With points | Components | Class agreement range |
|---|---:|---:|---:|---:|
| 1 | 902 | 739 | 657 | 99.45%–100.00% |
| 2 | 134 | 113 | 119 | 94.03%–95.15% |
| ≥3 | 26 | 22 | 21 | Coverage only |

Each depth requires at least 30 steps and 10 components, with at least 10 labeled points for joint hits. Entries give the change in Joint .05 for self-generated history minus human history, in pp.

| Method | Depth 1 and 95% interval | Depth 2 and 95% interval |
|---|---:|---:|
| Small plain | −3.65 [−5.23, −2.13] | −1.33 [−5.83, +2.70] |
| Small mixed | −1.35 [−2.69, 0.00] | −0.44 [−4.28, +3.21] |
| Medium plain | −2.30 [−3.81, −0.77] | −1.77 [−5.14, +1.72] |
| Medium mixed | −2.03 [−3.51, −0.54] | −4.42 [−8.12, −0.83] |
| Large plain | −2.23 [−3.75, −0.63] | −2.21 [−6.69, +1.72] |
| Large mixed | −2.91 [−4.32, −1.47] | −1.77 [−6.18, +2.31] |

At depth 1, class agreement for large mixed was 99.56%, yet Joint .05 dropped from 17.79% to 14.88%. Class comparisons alone miss point drift. Predictions cannot change the next replay frame, which precludes conclusions about recovery from mistakes or long-horizon autonomous behavior.

## Single-sample forward latency

We ran one isolated benchmark on one RTX 5090. Each checkpoint saw the same development inputs, with 64 warmups followed by 256 timed samples. Of the timed samples, 225 had text and 30 had an immediately preceding screen. Model order alternated in paired forward and reverse permutations of 16-sample blocks. Each cell gives **P50 range / P95 range** in milliseconds. The ranges span the minimum and maximum model quantiles within a size, covering two conditions with two runs each.

| Stage | Small | Medium | Large |
|---|---:|---:|---:|
| Two-frame vision | 5.14–5.35 / 6.72–6.92 | 8.17–8.69 / 10.08–10.46 | 8.37–8.60 / 10.22–10.54 |
| Instruction encoding | 1.10–1.13 / 1.74–2.02 | 1.15–1.25 / 1.80–1.94 | 1.17–1.23 / 1.87–1.93 |
| Memory fusion | 3.11–3.23 / 4.19–4.70 | 3.15–3.37 / 4.45–4.57 | 3.42–3.56 / 4.74–4.99 |
| Action, point and change heads | 2.34–2.38 / 3.48–3.57 | 2.39–2.57 / 3.43–3.69 | 2.45–2.58 / 3.51–3.76 |
| Staged GPU span | 12.32–12.54 / 14.65–15.16 | 15.22–16.32 / 18.19–18.99 | 16.07–16.57 / 18.79–19.25 |
| **Full forward, synchronized wall time** | **12.07–12.50 / 14.63–14.92** | **15.37–16.14 / 18.35–18.96** | **15.98–16.39 / 18.77–19.03** |

Inputs were resident on the GPU. We synchronized the GPU before and after each full forward and measured elapsed time on the host. CUDA events measured stages on a separate equivalent pass, with outputs checked against the direct pass at the last warmup. Stage quantiles cannot be added. Vision was the longest stage. The longest observed time across 3,072 measured full forward passes was 25.8008 ms. This sample cannot guarantee tail latency under other loads. Screen capture, preprocessing, host and device transfers, input execution and application feedback were excluded. A consistent end-to-end desktop latency under 30 ms still needs a separate test.

## Evidence and scope of verification

Evaluation code was frozen at `8809e21820c6f0ebb55407d979051965083d52b9`. All stages exited successfully. Rescoring saved predictions reproduced the main summary and both detail tables byte for byte. Recomputing P50 and P95 from saved timings matched all six columns. These checks verify scoring consistency. Independent retraining and validation on other hardware remain separate questions. The SHA-256 digests below identify the sealed evidence. This report includes aggregates only.

| Evidence | SHA-256 |
|---|---|
| Main protocol | `64340a6761d48ffd443ff9287855cfc05b879efd9461e2617f941bbed4f5eba2` |
| History preregistration | `863a878235ec346cfac56833b8908e097c1386f25c5074cbd5cf7d31f31cdf8a` |
| Evaluation tool lock | `7437aadc24b0aae5c9d6c650bb2698d473eb267ef3d09962d245716ebb21e28b` |
| Training report | `7826201d0cc093c6445f4dc35fc7f30741547e17eb315818a00f9d5fc075ac3b` |
| Evaluation seal | `eddd3ab96b607035bfc2d6844e4af65dc6f1ac0e3e2b578489d8722ed382a11a` |
| Split audit | `4e94e5a6abcfedb5093a64f6feca09eced2f49147498edf1498902fb2f1d27aa` |
| Main results and recount | `33219ffa9ae1c25f3703a3fc2d6b8b6c8a60f2880e8d8a3ffa1cfdf75856a98b` |
| History appendix | `183dc57f21eff5bca578a0193789619f847ee8dfd03eb64ac12dc9f3735938eb` |
| Latency summary | `29b2c8f34b90b070d3143d850ca2ac19fd1e34386d524b079f79a93d8f1737be` |
| Latency samples | `941601e30970dac3329726f0b9fe94a6576d5bbe9cbfd3f67a51defd9f916682` |
