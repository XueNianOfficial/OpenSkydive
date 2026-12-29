# Flow · Paired illumination correction for moving targets

[中文](FLOW_BAND_GRID.md) · [Protocol](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8096761916) · [Previous locator](FLOW_PROBE_MOTION.en.md) · [Sampling grid](../openskydive/flow/band_grid.py) · [Replay](../openskydive/flow/band_replay.py) · [Per-item records](flow/band_replay.json.gz)

**All three seeds passed the visual criteria when both frames used the same surviving sample sites.** Each seed evaluated the same 16,384 cases across eight new translations. Paired correction reduced the respective error counts from 260, 208 and 644 to 0, 16 and 0. Moving only the current sampling grid increased misses for all three seeds.

## How the comparison works

The reader starts with an observed all-enabled frame and a predicted target location. Image correlation estimates the current displacement. Every arm shares that estimate, a 96×96 patch and the previous cross-fitted classifier. A vertical band samples every eighth pixel on both axes, pooling color channels. The contrast span is the 95th minus the 5th percentile. The reference span divided by the current span gives the gain, clipped to 0.5–2. A zero span defaults to unit gain.

- screen uses the existing grid. The band moves with the estimated position. Rows start at the top edge and columns at the clipped left endpoint.
- rows moves the row grid by the estimated vertical displacement. phase shifts both axes. These first three arms include replicated border pixels.
- trim, trim_y, trim_x and overlap construct their grids before dropping sites that map outside the original image. They follow neither axis, rows only, columns only and both axes respectively. All seven arms so far use the full reference span.
- paired uses exactly the same current samples as overlap. It subtracts the estimated displacement from the surviving points and recomputes the reference span at those sites in the observed pre-roll frame. All arms abstain on failed localization. True translations enter only rendering and scoring.

## New translations

The original 32 layouts, 16 switch combinations and four targets receive eight additional integer shifts. These are (−41,−24), (29,17), (−13,−14), (37,27), (−35,−20), (11,13), (−19,−10) and (43,23), covering every vertical residue modulo eight. Each column counts joint hits. They require at most four pixels of displacement error on each axis, a hit on the correct launcher and a correct availability bit. Abstentions remain in the denominator.

| Grid | 5191 | 5192 | 5193 |
|---|---:|---:|---:|
| screen | 16,124 | 16,176 | 15,740 |
| rows | 16,016 | 16,096 | 15,444 |
| phase | 16,016 | 16,096 | 15,444 |
| trim | 16,042 | 16,118 | 15,548 |
| trim_y | 16,052 | 16,112 | 15,576 |
| trim_x | 16,052 | 16,124 | 15,580 |
| overlap | 16,062 | 16,126 | 15,594 |
| **paired** | **16,384** | **16,368** | **16,384** |

All new items localized correctly. No arm reported false enables. Each seed had to reach 99% joint accuracy pooled over the new shifts, improve strictly over screen, avoid additional false enables and preserve stationary accuracy. The two negative controls had to yield zero enables. Paired achieved 100%, 99.90% and 100%. On the previous diagonal (21,−17), all three seeds recovered all 2,048 items. All out-of-range and blank cases still led to abstention.

**All 16 remaining errors were new missed enables.** Seed 5192 recovered the 208 screen misses but lost eight previously correct decisions on each of (−13,−14) and (−19,−10), all on layout index 10, target D. The reference span changed from 235 to 218 while the current span was 185. Comparing overlap with paired isolates the benefit of correcting the reference span on this sample. Phase alignment alone was insufficient.

The [sparse reference study](FLOW_SPARSE_ANCHOR.en.md) checks all historical predictions and evaluates new layouts and stale memory.

## Verification and limits

```sh
python -m openskydive.flow.band_replay --verify research/flow/band_replay.json.gz
python -m pytest -q tests/test_flow_band_grid.py tests/test_flow_band_support.py tests/test_flow_band_replay.py
```

The replay checks the parent archive and rendering inputs, refits the heads and regenerates images. All six prior conditions must match the previous offsets and image decisions individually. Records contain layout index, switch combination, target index, estimated offset, predictions by arm and seed, and spans for the two reference choices and all current grids. Failed localization leaves the last three fields null.

The translations are new, while the synthetic layouts are reused. Paired correction needs retained historical samples. Memory and access costs remain unmeasured. The study does not cover new layouts, independently moving windows, scaling, identity changes after occlusion or real input. The code stays on the research branch with no default changes.
