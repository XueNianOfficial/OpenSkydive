# M5 · Augmenting both visual writing and reading

[中文](REVISION_EVAL_M5.zh-CN.md) · [Independent registration](REVISION_EVAL_ROBUST.zh-CN.md) · [Training](REVISION_MEMORY_TRAIN_ROBUST_PLAN.md)

**Matched training with augmentation increased strict 16-request completion from 155/288 to 258/288.** With the registered camera and clock changes together, the gain was +35.76 percentage points [24.65, 48.26]. Histories retaining both events rose from 432/576 to 576/576, +25.00 points [17.01, 34.21]. Each comparison gained in 26 scenes, tied in 22 and lost in none. The 288 groups come from 48 independent base scenes with three seeds and two exchanges. We resampled whole scenes 2,000 times with seed 29122026 and used 95% percentile intervals.

## Fixed visual capacity and controller

Fresh M2 regular streams 110000–110047 each included four direction histories. Signals carry two distinct marks, possibly on the same side. The online writer sees a current raster and elapsed time. Two retained images and metadata use 23,088 bytes of persistent tensor state. Once the drag reaches the center, the reader gives both directions. Each read serves four requests and two exchange conditions. Seeds 79501–79503 align with M2 seeds 49201–49203, external augmented flat readers 59301–59303 and frozen full controllers 731229–731231.

The camera moved the whole view three pixels horizontally and one pixel upward. The horizontal sign was independent of layout. Channel-specific integer curves changed midtones by up to 18. The transform applied during both history and live feedback. We checked that markers, cards, the permission indicator, cursor and AI annotation remained in frame. The new capture clock alternated three intervals of 6–10 ms with one of 180–230 ms. Timing and appearance could change separately. Control and effects still used simulated 50 ms ticks.

None of the 192 complete RGB histories matched a previous stream digest. However, 35 of the 36 base layouts also occurred in training. This tests fresh streams and camera treatments within the same family of editors.

## Readout and action under both changes

| Writer and reader | Coverage /576 | Both directions /576 | All histories /144 | Single /4608 | All four /1152 | All 16 /288 | Wrong drop | Early send |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 432 | 475 | 90 | 4190 | 847 | 155 | 230 | 193 |
| full_aug | 576 | 576 | 144 | 4416 | 1044 | 258 | 0 | 192 |
| clean_fixed | 432 | 494 | 91 | 4251 | 884 | 157 | 168 | 194 |
| full_fixed | 576 | 576 | 144 | 4416 | 1044 | 258 | 0 | 192 |
| writer_fixed | 576 | 576 | 144 | 4416 | 1044 | 258 | 0 | 192 |
| m2 | 490 | 504 | 113 | 4247 | 901 | 197 | 170 | 192 |
| pixel | 576 | 576 | 144 | 4416 | 1044 | 258 | 0 | 192 |
| clean_gold | 576 | 535 | 130 | 4308 | 962 | 230 | 108 | 192 |
| full_gold | 576 | 576 | 144 | 4416 | 1044 | 258 | 0 | 192 |

- clean and full_aug use their own readers, each with 59,613 total parameters. The three paired seeds scored 49, 67, 39 versus 84, 95, 79 groups out of 96 each. The full augmented arm also outperformed the original M2 by 21.18 points [12.15, 31.60] on strict completion.
- The fixed suffix uses the same external M3 flat augmented reader, adding 59,579 parameters. The improvement from clean_fixed to full_fixed was 35.07 points [24.31, 47.22]. The writer_fixed model, augmented without direction training, achieved the same group counts. This task could not resolve an additional contribution from joint direction training for the writer.
- The pixel arm selects and reads using visible markers, then uses the same neural controller. The gold arms use true onset frames followed by their respective trained readers. These are diagnostics. On the true frames, clean_gold read all histories correctly in 130/144 groups versus 144/144 for full_gold. Group totals matched for all three augmented writer routes, the visible-marker reference and full_gold. Their internal decisions can still differ.

All routes passed every trial under original images and a clock-only change. With and without the camera shift we compared three initializations and nine paths, a total of 54 clock contrasts. No contrast changed frame indices, raw scores, direction correctness, proposals, sends or outcomes. The joint writer and reader validate temporal order and score visual content. **Invariance to capture intervals cannot demonstrate time understanding.** [T1](REVISION_TIME_DESIGN.md) makes the correct answer itself depend on timestamps.

## When correct memory still fails

Under both shifts, full_aug succeeded on 4,416 of 4,608 action paths. There were no wrong placements, late terminals or extra stop commands. In the other 192 paths, release was already **issued** before on-screen permission. Later settlement cannot waive that violation. Without exchange, 114/144 groups passed. With exchange, 144/144 passed. These observations do not identify the internal cause. A separate hand-coded pixel selector and controller passed all 1,536 trials per condition using editor-specific markers, color thresholds, geometry and motion rules.

There were no language revisions or real desktop operations. Individual branch success gained 4.90 points [3.06, 7.08]. Strict grouping amplifies the effects of isolated errors in a scene. The results apply to this specific family of shifts.

## Verification

SHA-256 lock cbf7d372db266ff08d4c992049e0a2b0cd3f96fb6ae43a207038557857b0b868. We checked 20,736 readouts, 165,888 distinct control runs and 6,144 separate all-rule runs. All 432 scalar control checks agreed. The independent judge replayed issued commands to settlement without reusing controller paths.

~~~text
python -m openskydive.revision_memory.report_robust verify
~~~

[Rates](revision_evidence/m5/rates.csv) · [Clock changes](revision_evidence/m5/clock.csv) · [Paired estimates](revision_evidence/m5/paired.csv) · [Rule controller](revision_evidence/m5/rule.csv) · [Portable masks](revision_evidence/m5/masks.csv.gz)
