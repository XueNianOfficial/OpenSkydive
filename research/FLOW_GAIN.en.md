# Flow · Why the other half of the screen changes a prediction

[中文](FLOW_GAIN.md) · [Protocol](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8097242674) · [Reference memory](FLOW_SPARSE_ANCHOR.en.md) · [Estimator](../openskydive/flow/pair_gain.py) · [Replay](../openskydive/flow/gain_replay.py)

Holding the target patch constant while changing the lighting on the opposite half of the screen can flip the baseline prediction. The baseline estimates contrast from a band that extends beyond the 96×96 target. This offline experiment estimates gain from differences between neighboring sites instead. It changes no runtime defaults.

## Design

Use the same 42,504-byte reference, locator and six frozen heads. The size excludes weights, current pixels and working memory. Only paired RGB samples, their coordinates and the predicted center enter the estimator. Labels, motion truth and the lighting formula are confined to rendering or scoring.

- Unit skips correction. Paired takes the ratio of p95−p5 spans over the aligned common grid. Outside omits the target patch. Narrow keeps only 64 columns on each side of the center.
- Edges uses horizontal and vertical neighbors eight pixels apart within one 64×64 block. Both endpoints must be outside the patch. Require an absolute reference difference of at least 32 per channel and current endpoint values from 1 to 254. Take the median current/reference difference ratio over valid channels, then the median g across edges. Apply 1/g to current contrast with the original clipping. Fall back to paired for fewer than 24 edges, g outside [0.5,2] or median absolute deviation above 0.1g.
- Shuffled circularly shifts the current RGB triplets by half the flattened length rounded down plus one before using the same estimator and fallback.

Replay the original 20,480 predictions and the archived wrong-side reference control at zero displacement. For correct-side references each head scored 20,480/20,480 with edges, including six fallbacks. Starting at seed 120000000, take the first 16 new layouts with A–D on the first page. Cycle windows A–D. Each side and lighting condition has 2,048 trials across 16 layouts, 16 masks, four targets and shifts (21,−17) and (−41,−24). Leave colors unchanged or apply round(0.71×RGB+41) to just the launcher half or the entire frame.

## Joint successes per head out of 12,288

| Seed / fold | unit | paired | outside | narrow | edges | shuffled |
|---|---:|---:|---:|---:|---:|---:|
| 5191 / 0 | 8192 | 12096 | 12176 | 12288 | 12288 | 12096 |
| 5191 / 1 | 8192 | 12096 | 12208 | 12264 | 12288 | 12096 |
| 5192 / 0 | 8192 | 12096 | 12176 | 12288 | 12288 | 12096 |
| 5192 / 1 | 8192 | 12096 | 12196 | 12240 | 12288 | 12096 |
| 5193 / 0 | 8192 | 12096 | 12176 | 12288 | 12288 | 12096 |
| 5193 / 1 | 8192 | 12144 | 12160 | 12240 | 12288 | 12144 |

Require displacement within four pixels per axis, a point on screen within 36 pixels per axis of the true center, and the correct availability bit. Abstentions stay in the denominator. Each head must reach 99% per side and condition without new unsafe enables and outperform paired overall. Compare against outside and shuffled separately. All six heads passed, with exact localization and no fallback or unsafe enable for edges.

All 144–192 paired misses per head occurred in the right half-lit group at x=592 in five layouts. Extending the same light to the opposite half fixed them. Omitting the target introduced left-side misses. Narrow tied edges for three heads. Shuffled always fell back to paired, so it cannot independently establish the value of correspondence. Both shifts gave identical decisions. Heads and shifts share inputs and are dependent. These synthetic results cover recognition only. No interactive completion, real input or latency was measured.

## Verification

```sh
python -m openskydive.flow.gain_replay --verify research/flow/gain_replay.json.gz
python -m openskydive.flow.gain_replay --verify research/flow/gain_replay.json.gz --reader artifacts/relay/observer.pt
python -m pytest -q tests/test_flow_pair_gain.py tests/test_flow_gain_replay.py tests/test_flow_sparse_anchor.py tests/test_flow_sparse_replay.py
```

The first command reuses recorded pre-roll predictions. The second recomputes the 32 new pre-roll predictions with the matching local Reader. Both use the pinned parent archive for old pre-roll locations. No weights or raw images are included.
