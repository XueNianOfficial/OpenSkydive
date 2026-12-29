# T2 · Save the first observation time when replacing an image

[中文](REVISION_EVAL_T2.zh-CN.md) · [Registration](REVISION_EVAL_ONSET.zh-CN.md) · [Writer](REVISION_ONSET_REGISTER.zh-CN.md) · [Counts](revision_evidence/clock_onset/rates.csv) · [Timing errors](revision_evidence/clock_onset/diagnostics.csv) · [Paired results](revision_evidence/clock_onset/paired.json)

**With the same two images and 23,088 persistent tensor bytes per stream, retaining the first observation time solved all six queries in 96 of 96 primary histories. Constant calibration solved 73.** The difference was +23.96 percentage points with a paired 95% interval of +13.54 to +34.38. The new method won 16 scenes, tied 32 and lost none. The query age and arrival were already parsed. There was no new training, language call or action.

## Mechanism

M5 selects two images by frame quality and pair complementarity. An event can stay visible for several frames. When a later image survives, its timestamp can be late for a question about when the event began.

The new writer uses the 16 bytes previously occupied by two frame indices to store two estimated onsets. It keeps both original image timestamps. The first two frames initially carry their own times. Starting on frame three, the writer reuses the existing M5 score computation. If both quality probabilities exceed 0.5 and complementarity is below 0.5, the later candidate can inherit an earlier candidate's time. It takes the earliest directly matched prior time, with no within-step chaining through another match. Image selection, ordering and visual reading stay with frozen full_aug 79501. At query time choose the nearer estimated onset, breaking ties in favor of the first slot.

The first numbered primary history is scene 220000, left then right, under the camera transform. Left first appears on frame 9 at −1414 ms. The retained image is frame 10 at −1371 ms. Right first appears on frame 17 at −1254 ms. The final images are still 10 and 17, with estimated onset times from 9 and 17. A 1500 ms lookback at arrivals 100 and 200 ms refers to −1400 and −1300 ms, so the correct event switches from left to right. Frame indices are zero-based and are kept by the auditor alone for the new writer.

## Results

Each scene has left–right, right–left, left–left and right–right histories. Each is written once in the original view and once with a 3-pixel horizontal shift, 1-pixel upward shift and a nonlinear color transform. Every cache answers queries at ages 500, 1000 and 1500 ms and arrivals 100 and 200 ms. Exactly one age requires a switch per scene, balanced at 16 scenes per age. The target is defined by the first visible frame. The selected image has to belong to the correct event, even when both events indicate the same side.

| Method | Camera opposite single /576 | Camera opposite six /96 | Both opposite histories /48 | Camera same six /96 | Original opposite six /96 | Original same six /96 |
|---|---:|---:|---:|---:|---:|---:|
| Nearest estimated onset | 576 | 96 | 48 | 96 | 96 | 96 |
| Saved time, reference +32 ms | 553 | 73 | 32 | 76 | 79 | 79 |
| Saved time, frozen T1 gate | 552 | 72 | 32 | 75 | 73 | 78 |
| Nearest saved image time | 548 | 68 | 27 | 67 | 69 | 65 |
| Uniform clock from old M5 indices with T1 gate | 369 | 6 | 2 | 5 | 8 | 7 |
| True onsets supplied | 576 | 96 | 48 | 96 | 96 | 96 |

On the primary camera opposite-direction histories, the six-query gain over direct nearest was +29.17 points, 95% interval +18.75 to +39.58. It gained +25.00 points over the frozen T1 gate, interval +14.58 to +36.46. The T1 gate had been trained only on one-second queries. All percentile intervals use 10,000 resamples of 48 whole scenes with seed 29122026, keeping both opposite-direction histories together. Other conditions are diagnostic.

- The primary group retained 192 images. Their image timestamps were exact on 102, with mean absolute error 34.30 ms and maximum error 196 ms. All 192 estimated onset timestamps were exact.
- All 384 streams retained both events and decoded both directions correctly. All 695 transfers to earlier times came from the same event. There were no transfers involving background or different events, and no tied or reversed final timestamps. In same-direction camera histories the calibrated control solved all 96 by direction but only 76 by event identity.
- The two writers agreed on retained images, image timestamps, stream clocks and intermediate network outputs through 9,216 steps. Each writer scored 22 of 24 arrivals, skipping the first two. Batch size 16 gave 528 paired score calls. Each stream stored 23,040 bytes of images and 48 bytes of times or indices. Shared weights, a batch-wide counter, temporary tensors and audit logs are excluded. The added comparisons and minima have no latency measurement here.

## Limits and verification

Only two events occur in this editor. A small visible marker at a different position distinguishes the two highlights, including same-side repeats. The earliest observed frame can be later than the true physical onset between camera samples. This study does not establish recovery after dropped, occluded or previously discarded first frames, or when successive events are visually identical. Three supplied query ages and two arrivals leave arbitrary language-based temporal reasoning untested.

Run `python -m openskydive.revision_memory.clock_audit_onset verify`. The standard-library verifier recovers provenance, direct matches, target labels, aggregate counts and paired numerators from the [step records](revision_evidence/clock_onset/streams.jsonl.gz) and checks [hashes](revision_evidence/clock_onset/verified.json). Each step array contains a match mask, retained frame numbers and onset source indices. The first step has one entry per field after the mask and later steps have two. Bits from low to high represent pairs 0–1, 0–2 and 1–2. Rerunning network predictions and bootstrap intervals requires the CPU model environment.
