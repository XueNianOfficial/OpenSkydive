# Flow · Recovering location and availability after motion

[中文](FLOW_PROBE_MOTION.md) · [Protocol](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8096553346) · [Previous reader](FLOW_PROBE_TIMING.en.md) · [Locator](../openskydive/flow/probe_locator.py) · [Paired study](../openskydive/flow/probe_motion.py) · [Per-item records](flow/probe_motion.json.gz)

**The locator recovered every tested in-range displacement. Availability errors remained.** Only one of three training seeds reached 99% joint accuracy on 8,192 synthetic samples. All failures were missed enables after diagonal translation. The experimental path stays off by default.

## Inputs and controls

Each of 32 layouts has 16 visibility combinations and four targets. An all-enabled reference supplies a frozen Reader prediction and a 64×64 grayscale patch per target. Each local-lighting RGB frame undergoes an integer translation with edge replication and no wrapping. Each trial starts from the same observed reference. No previous test case enters its history.

- fixed reads at the original location. image searches ±48 pixels on both axes using zero-mean normalized cross-correlation on fully supported patches. It abstains if the peak is below 0.70 or leads the best other peak outside a Chebyshev radius of eight pixels by less than 0.05. Missing, flat or incomplete reference patches also lead to abstention.
- The paired head reads a 96×96 patch and a full-height sparse band at the estimated pixel position. Training uses the opposite half of the layouts. The locator gets no transforms, renderer hit maps, labels or current Reader coordinates.
- Only after both predictions does oracle apply the true displacement to the original predicted center. This isolates errors that persist with known motion.

## Results

Each condition contains 2,048 items. The four displacements in pixels are (0,0), (−32,0), (32,0) and (21,−17). Joint correctness requires a displacement error of at most four pixels per axis, a point within 36 pixels per axis of the true launcher center and the correct bit. Abstentions remain in the denominator. False enables include a reported enable at a missed launcher or on a disabled target. Seeds share scenes.

| Seed | Fixed bit correct | Fixed false enables | Image joint correct | Joint accuracy | Image missed enables | Image false enables |
|---|---:|---:|---:|---:|---:|---:|
| 5191 | 7,712 | 240 | 8,104 | 98.93% | 88 | 0 |
| 5192 | 7,708 | 260 | 8,120 | 99.12% | 72 | 0 |
| 5193 | 7,576 | 276 | 7,952 | 97.07% | 240 | 0 |

The original point still hit the intended launcher on 7,664 samples. Only the 2,048 stationary samples satisfied the displacement requirement for fixed. The image arm matched oracle item by item. Stationary and both horizontal conditions were perfect. For a 96-pixel shift to the right, image abstained on all 2,048 items. Fixed still returned 192, 192 and 240 enables. For blank frames, tested once per reference target, image abstained all 128 times while fixed always reported disabled. These outcomes have different meanings.

The [paired illumination study](FLOW_BAND_GRID.en.md) separates sampling phase, replicated edges and reference coverage.

## Verification and limits

```sh
python -m openskydive.flow.probe_motion --verify research/flow/probe_motion.json.gz
python -m openskydive.flow.probe_rgb --verify research/flow/probe_rgb.json.gz
python -m pytest -q tests/test_flow_probe_locator.py tests/test_flow_probe_motion.py tests/test_flow_probe_rgb.py
```

The [post hoc check](../tests/test_flow_probe_motion.py) reconstructs every diagonal image and samples it using the recorded displacement estimate. Pooled local pixels match the unshifted patches exactly, while the band contrast span changes on every missed enable. The band samples every eighth row starting at the top of the screen. Translation changes which content is sampled. A follow-up can compare sample grids tied to the screen or to estimated motion.

This covers an observed all-enabled reference and rigid translations of synthetic screens with recognizable texture. Independent window motion, scaling, sustained tracking, live input and completion latency remain untested.
