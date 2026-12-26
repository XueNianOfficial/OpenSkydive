# Flow · Four visual references in 42,504 bytes

[中文](FLOW_SPARSE_ANCHOR.md) · [Protocol](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8097015579) · [Paired correction](FLOW_BAND_GRID.en.md) · [Encoding](../openskydive/flow/sparse_anchor.py) · [Held-out layouts](../openskydive/flow/sparse_replay.py) · [Records](flow/sparse_replay.json.gz)

**The packed history reproduced the previous results. New layouts failed the full gate.** Of 26,752 prior observations, 24,576 matched exactly on displacement, both contrast spans and three predicted bits. The remaining 2,176 matched on abstention. On new right-side layouts, fold 0 fell below 99% joint accuracy for every seed. Defaults remain unchanged.

## What fits in the record

The original reference band starts on a multiple of eight and samples at eight-pixel intervals. Save every eighth row and column of the reference RGB. After localization, subtract estimated motion from surviving sample coordinates, check bounds and divisibility by eight, then index the sparse grid. Dividing current coordinates directly would select the wrong historical pixels. Each target also retains a grayscale template and local contrast features.

| Content | Bytes |
|---|---:|
| Shared 72×120×3 RGB grid | 25,920 |
| Four uint16 cell indices | 8 |
| Four 64×64 grayscale templates | 16,384 |
| Twelve float32 features per target | 192 |
| **Total** | **42,504** |

A 960×576 RGB frame holds 1,658,880 raw bytes. The immutable record uses about 2.56% of that amount. This counts retained reference data only. Python objects, model parameters, the current frame, rendering, intermediate tensors and working memory are excluded. We did not measure peak memory, inference time or end-to-end latency.

## Transfer to other layouts

Starting at seed 110000000, choose the first 32 scenes containing A–D on page zero. Cycle the open window through A–D. For each layout put the launcher on the left and then the right, applying the illumination change to the corresponding half. Run the original CPU Reader separately on each all-enabled reference. Subsequently the predictor receives only the packed record, target index, current RGB and frozen heads. Ground truth is confined to rendering and scoring. These seeds are new. The glyphs, renderer and window styles come from Relay.

Each side has 32 layouts × 16 availability masks × four targets × five translations, or 10,240 cases. Shifts are (0,0), (21,−17), (−13,−14), (43,23) and (−41,−24). The two heads train on the last and first 16 old layouts respectively and each sees all new cases. All six evaluations share the same images. Joint hits require at most four pixels of displacement error per axis, the intended launcher hit and a correct availability bit. Abstentions remain in the denominator.

| Seed / fold | Left correct | Right correct | Left misses | Right misses |
|---|---:|---:|---:|---:|
| 5191 / 0 | 10,232 | 10,128 | 8 | 112 |
| 5191 / 1 | 10,240 | 10,240 | 0 | 0 |
| 5192 / 0 | 10,224 | 10,112 | 16 | 128 |
| 5192 / 1 | 10,236 | 10,236 | 4 | 4 |
| 5193 / 0 | 10,232 | 10,128 | 8 | 112 |
| 5193 / 1 | 10,226 | 10,208 | 14 | 32 |

All location estimates exactly recovered the translation and hit the intended target. Every error was a missed enable. Each seed and fold had to reach 99% on each side, with no false or stale enables. Nine of the twelve combinations passed. The 112, 128 and 112 right-side fold 0 misses all occurred at (21,−17) and (−41,−24), across seven layouts. The cropped reference span was 218 in all these failures. Both folds remain in the comparison.

A separate zero-displacement control used stale memory from the opposite side. The criterion required zero enables. All 2,048 checks per direction abstained. This test did not trigger automatic reinitialization and cannot demonstrate recovery after a layout switch.

[Next experiment on opposite-side lighting and local differences](FLOW_GAIN.en.md)

## Verification

```sh
python -m openskydive.flow.sparse_replay --verify research/flow/sparse_replay.json.gz
python -m openskydive.flow.sparse_replay --verify research/flow/sparse_replay.json.gz --reader artifacts/relay/observer.pt
python -m pytest -q tests/test_flow_sparse_anchor.py tests/test_flow_sparse_replay.py
```

The first command reuses 64 archived initial location sets, regenerates images, refits the old heads and replays the observations. The second also rechecks those locations using a matching local Reader checkpoint. The original checkpoint generated the archive. No images or weights are published. The records include synthetic scene indices, predicted cells, availability combinations, displacements, spans, outputs and counts.
