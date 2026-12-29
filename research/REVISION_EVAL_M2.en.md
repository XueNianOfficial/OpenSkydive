# M2 | One sustained flash or two adjacent events?

[中文](REVISION_EVAL_M2.zh-CN.md) · [Study registration](REVISION_EVAL_MIXED.zh-CN.md) · [Recompute the evidence](REVISION_EVAL_README.en.md)

**Learning which two frames complement each other helped when the screen remained readable.** With no blank frame between events, the joint method answered all eight questions in 144/144 groups. Independent frame scoring on the same network achieved 9/144. A fixed separation rule achieved 61/144. An editor-specific mark rule also reached 144/144. A change in layout and color reduced the joint result to 31/144.

## Correct answers can mask lost evidence

One event lasts one to four frames in ordinary scenes. Its visible white mark stays fixed. A second event uses a different mark even if the same card flashes twice without a blank frame. Each base scene contains all four possible side histories. The training teacher knows this editor's signal convention. Training also uses direction labels.

On the 288 adjacent same-side histories across three seeds, independent frame scoring gave both correct answers every time. Only 146 histories actually retained both events. In the other 142 the two slots held the same event twice. The gap rule produced 71 such false positives. The joint model both covered and answered all 288 correctly.

The shared network scores frame validity and learns local appearance features. Once two image slots are full, only the retained images and the incoming image can form the next pair. For two apparently valid event frames, the selector penalizes redundant content using a learned measure of feature-map difference. The persistent state is 23,088 tensor bytes per stream. The additive comparator disables this term but keeps the reader fixed. The no_pair model has separate training without the complementarity objective and uses its own reader.

## From evidence to real simulated effects

Each domain contains 48 independent scenes. Each method sees 576 streams across three initializations. The strict reading metric requires all eight direction answers across the four histories to be correct, scored over 144 groups. Only the main method uses the actual controller in this study. Each domain contains 4,608 branches, 1,152 four-request groups and 288 sixteen-branch groups. The late domain adds 1–16 distracting frames before the first request. No language processing or mid-action revision occurs in M2.

| Main policy | Retained both | Read both | All four histories | Successful branches | All four requests | All sixteen | Wrong drops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 576 | 576 | 144 | 4608 | 1152 | 288 | 0 |
| Touching | 576 | 576 | 144 | 4608 | 1152 | 288 | 0 |
| Long | 576 | 576 | 144 | 4608 | 1152 | 288 | 0 |
| Cadence | 576 | 576 | 144 | 4608 | 1152 | 288 | 0 |
| Style | 280 | 279 | 31 | 3844 | 556 | 62 | 756 |
| Late | 576 | 576 | 144 | 4608 | 1152 | 288 | 0 |

Outside the style domain, all 576 relevant changes per distribution changed the appropriate answer and no irrelevant change did. Under the style intervention, only 198/576 relevant changes and 50/576 irrelevant changes moved the prediction. Of 280 histories retaining both events, 201 yielded both correct directions. Another 78 answered correctly without both events, all on the same side. The style-domain strict read results by initialization were 27/48, 2/48 and 2/48. The corresponding physical scores were 54/96, 4/96 and 4/96. Seed variation was large. For this particular main policy across all six distributions, no group with a completely correct read failed the strict action test, and no incorrect group passed it.

## Pair selection

Each entry gives groups with **complete event coverage / all direction answers correct**, each out of 144. A lucky same-side answer can raise the second count above the first.

| Method | Original | Touching | Long | Cadence | Style | Late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| learned | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 144 | 35 / 31 | 144 / 144 |
| additive | 15 / 15 | 9 / 9 | 0 / 2 | 9 / 10 | 9 / 5 | 5 / 5 |
| gap | 60 / 65 | 59 / 61 | 0 / 2 | 51 / 56 | 19 / 17 | 47 / 51 |
| time | 39 / 41 | 26 / 26 | 1 / 3 | 12 / 13 | 17 / 14 | 27 / 28 |
| diff | 20 / 20 | 11 / 12 | 0 / 2 | 14 / 18 | 9 / 6 | 9 / 9 |
| tag | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 144 | 35 / 31 | 144 / 144 |
| no_pair | 14 / 14 | 13 / 13 | 2 / 2 | 12 / 13 | 4 / 4 | 3 / 5 |
| change | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| pixel | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 57 | 144 / 144 |
| recent | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| full | 144 / 99 | 144 / 106 | 144 / 144 | 144 / 104 | 144 / 23 | 144 / 105 |
| privileged | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 144 | 144 / 57 | 144 / 144 |

The gap and time rules use fixed frame and millisecond intervals. A mean RGB difference or pure pixel change also failed to isolate the two events consistently. The long condition holds each flash for five to seven frames. A fixed gap can pick two images belonging to the same event.

The tag rule substitutes a dedicated color-and-marker comparison for the learned complementarity score. It still relies on learned frame validity. It ties the learned method on the displayed counts in every domain. Pure pixel rules or true cue indices retained all events but only read 57/144 style groups correctly. The learned method trailed pixel by 18.06 percentage points on style, interval −24.31 to −11.81. The full-history arm uses a specific weighted ordered-pair reader. Duplicated frames influence that weighting, so its scores cannot establish that larger memory is harmful.

## Paired advantages on the strict reading metric

Each cell is the main model minus the named comparator in percentage points, with its paired 95% percentile interval. Three initializations remain together within each scene, using 2,000 resamples of 48 scene clusters and seed 29122026.

| Distribution | Against additive | Against gap |
| --- | ---: | ---: |
| Original | 89.58 [80.56, 97.22] | 54.86 [42.36, 67.36] |
| Touching | 93.75 [85.42, 100.00] | 57.64 [43.75, 70.83] |
| Long | 98.61 [96.53, 100.00] | 98.61 [96.53, 100.00] |
| Cadence | 93.06 [84.72, 99.31] | 61.11 [48.61, 72.22] |
| Style | 18.06 [12.50, 23.61] | 9.72 [5.56, 13.89] |
| Late | 96.53 [91.67, 100.00] | 64.58 [52.78, 75.69] |

The strong timing results and weak style results motivate a controlled test of spatial shifts and color shifts on identical cached images. The motor policy should independently receive original and transformed live feedback, so a failure in reading the past can be separated from a failure to act on current pixels.

The frozen lock has SHA-256 df2de8d1f3bc0a6bd704b8e5fa51a793ef537dc23bb0d2c3bed26d7de227a812. All 41,472 historical reads and 27,648 independently executed motor branches were checked. The prespecified 864 single-stream checks found no changes in retained indices, coverage or discrete directions. Every terminal ledger was reconstructed from the issued commands. The compact files were verified independently.

[Read counts](revision_evidence/m2/summary.csv) · [Motor outcomes](revision_evidence/m2/closed.csv) · [Paired intervals](revision_evidence/m2/paired.csv) · [Scene masks](revision_evidence/m2/events.csv.gz)
