# M4 · Which two frames help the next twenty actions?

[中文](REVISION_EVAL_M4.zh-CN.md) · [Independent registration](REVISION_EVAL_ACTION.zh-CN.md) · [Training design](REVISION_MEMORY_TRAIN_ACTION_PLAN.md)

**Downstream success supervision gained 712 trials over coverage supervision in an otherwise matched pair scorer. The frozen M2 writer remains preferable.** Downstream training reached 79.90% and coverage training reached 77.84%. The original M2 writer reached 80.65%. A simple preference for clearer frames reached 80.52%.

## One history, twenty continuations

We used fresh M2 regular streams 90000–90047 with four direction histories per scene. Clear, faded and moving-panel conditions change only past rasters. Fading scales contrast about gray 128 by 100%, 25% or 5% with probabilities 1/2, 1/4 and 1/4 independently per frame. Panel placement ignores the cues. Panels that missed the target remain in the denominator. Each condition had 192 distinct complete RGB sequences. The clock, preparation, current screen and physical continuation rules were identical.

Every writer retained two original input frames, indices and timestamps before seeing a request. All routes used M2 reader 49201 and full controller 731229. We crossed four static instructions and both directions of revision at ticks 2, 6 and 8 with exchange on and off, yielding twenty cases. Trained methods used three aligned seeds. Fixed references ran once. Pooled results weight image conditions, directions, branches and seeds equally. The 48 base scenes are the independent units. We resampled whole scenes 2,000 times using seed 29122026 and report 95% percentile intervals without multiplicity adjustments.

| Writer | Clear | Faded | Panel | Overall success | All 16 static |
|---|---:|---:|---:|---:|---:|
| Action, pair | 83.01% | 74.57% | 82.14% | 27615 / 34560 | 682 / 864 |
| Coverage, pair | 83.44% | 67.97% | 82.13% | 26903 / 34560 | 582 / 864 |
| Action, ordered | 79.10% | 72.38% | 78.42% | 26484 / 34560 | 386 / 864 |
| Coverage, ordered | 78.13% | 60.59% | 76.83% | 24832 / 34560 | 166 / 864 |
| Original M2 | 83.44% | 75.99% | 82.53% | 9291 / 11520 | 234 / 288 |
| Visible marker | 83.44% | 75.26% | 79.92% | 9163 / 11520 | 218 / 288 |
| Stretch to score | 83.44% | 64.14% | 82.53% | 8836 / 11520 | 182 / 288 |
| Stretch plus clarity | 83.44% | 75.60% | 82.53% | 9276 / 11520 | 234 / 288 |
| Stretch plus marker | 83.44% | 66.64% | 79.92% | 8832 / 11520 | 178 / 288 |
| Offline best per history | 83.44% | 77.19% | 82.99% | 9355 / 11520 | 242 / 288 |
| Offline best common indices | 83.44% | 76.30% | 82.89% | 9317 / 11520 | 242 / 288 |

All 16 static means four requests for each of four histories, grouped separately by exchange. Offline optima see every payoff and choose once per history. The common-index variant uses the same time indices across all four histories. Adaptive writers can exceed this restricted diagnostic. Stretching affects the temporary scoring view only. The reader always receives unmodified input images.

## Main comparison and counterexamples

Action pair minus coverage pair was **+2.06 percentage points [1.14, 3.02]**, with 34 wins, 4 ties and 10 losses by scene. The effects were −0.43 [−0.84, −0.10] on clear images, +6.60 [4.26, 8.96] on faded images and +0.01 [−0.84, 0.96] under panels. Individual seeds 69401, 69402 and 69403 scored 9260 vs 9016, 9261 vs 8939 and 9094 vs 8948 out of 11520 each. Changing supervision in the ordered architecture gained 4.78 points [3.68, 5.89]. These tests do not establish that a pair head is necessary.

The action pair scorer trailed M2 by 0.75 points [−1.25, −0.30] and stretch plus clarity by 0.62 [−1.15, −0.16]. The frozen M2 reader may be especially compatible with its original writer. This factor was not independently manipulated.

Under fading, the action pair scorer covered both events in 324/576 histories against 535/576 for coverage supervision. Yet it answered both directions correctly in 422 against 312. Stretching for selection alone covered 192/192 histories while the reader answered both directions correctly in only 97. Out of 45 scenes with multiple complete pairs, **40** yielded different action rewards among those pairs under fading, zero under clear images and two under panels. Even two frames from the desired events can have poor legibility. Conversely, a guessed answer can succeed without the complete event record.

## Revision timing

| Pair scorer | First to second / 10368 | Second to first / 10368 | Tick 2 / 6912 | Tick 6 / 6912 | Tick 8 / 6912 | Wrong drop | Late terminal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Action | 7207 | 7006 | 6490 | 5068 | 2655 | 3581 | 440 |
| Coverage | 6875 | 6820 | 6296 | 4884 | 2515 | 4339 | 490 |

Wrong drops and late effects cover all 34,560 trials per row and can overlap. In each arm, 4,680 trials had a terminal command already sent when the revision arrived. Of those, 2,952 had taken effect and 1,728 remained in flight. Queued commands cannot be erased. Hold and cancellation had no extra commands or releases. Even the offline per-history optimum reached only 81.21% with this fixed reader and controller, limiting the possible gains from selecting frames alone.

## Verification

Three image conditions, 192 histories and 276 pairs yielded 158,976 actual two-frame reads. We ran 15,360 physical paths covering the discrete answers, histories and timelines, then reconstructed their effects independently. The selected policies account for 218,880 logical branch scores. Reuse required identical physical settings and discrete controller inputs. All primary paths and fixed samples of every other policy ran again for 78,480 actual paths plus 57 scalar checks. Every check agreed. This totals 93,897 real neural control paths in the simulator. Reuse provides no evidence of deployment speed.

~~~text
python -m openskydive.revision_memory.report_action_value verify
~~~

[Rates](revision_evidence/m4/rates.csv) · [Scenes](revision_evidence/m4/scenes.csv) · [Contrasts](revision_evidence/m4/paired.csv) · [Evidence manifest](revision_evidence/m4/compact.json)
