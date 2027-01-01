# Can visual memory recover a reference after the pixels change?

[中文](REFER_TRANSFER.zh-CN.md) · [Preregistration](REFER_TRANSFER_PROTOCOL.zh-CN.md) · [Training](REFER_VISION.en.md) · [Aggregate counts](refer_evidence/transfer/formal01.json) · [Code and checkpoint hashes](refer_evidence/transfer/lock01.json)

2027-01-01. We kept seed 40211 and the original calibrated thresholds fixed. **The learned ranker localized 38/712 and 38/584 displaced patches on redrawn screens. Normalized cross-correlation (NCC) on the same candidates localized 268/712 and 306/584.** The learned method reduced false selections on absent or ambiguous targets while rejecting most visible targets. No exact matches moved in the unedited next-frame check.

## Coverage

We used the local training manifests, resized frames, padding and connected groups from [V1](DESKTOP_REPRODUCTION.md). Sources are [OpenCUA · AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) (MIT) and [Markov AI · computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Our adaptations cropped and recomposed screen regions and drew new circle and square overlays. Only aggregates and synthetic tests are published. Instructions and actions played no part in target selection.

| Source | All groups | Consecutive frames | After cross-source exclusion | Presampled | Low texture | Included |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentNet | 11,652 | 4,857 | 4,856 | 96 | 7 | 89 (92.71%) |
| computer-use-large | 78 | 78 | 77 | 77 | 4 | 73 (94.81%) |

One pair per group, no replacement of excluded groups. We selected two globally unique 32×32 target crops and five distractors using only the first frame. The policy received the two historical boxes and the correct shape query. This leaves language, open-ended discovery and physical input untested. Each group had six edits, two assignments of marks and two queries, yielding 24 correlated observations per controlled condition.

## Controlled interventions

The primary comparison edits the original 384×224 screen, lightly cropping, scaling and changing brightness and color before controlled movement, removal, replacement or duplication. Tiles use the same old and redrawn crops in a synthetic strip. Exact keeps the original screen and makes the same edits without redrawing. All three use artificial subsequent frames.

Each difference is learned minus NCC, averaged across source groups. Intervals are percentile 95% intervals from 10,000 paired group resamples with seed 31012027. Units are percentage points. Higher localization and lower false selection are favorable. Wins, ties and losses compare localization after displacement by group.

| Source | Condition | Displaced hit difference | False selection difference | W / T / L |
| --- | --- | ---: | ---: | ---: |
| AgentNet | Screen | -32.30 [-40.17, -24.44] | -4.87 [-8.99, -1.12] | 3 / 36 / 50 |
| AgentNet | Tiles | -40.45 [-49.44, -31.46] | -0.37 [-3.00, 2.25] | 3 / 35 / 51 |
| AgentNet | Exact | -29.49 [-37.64, -21.63] | -2.62 [-5.62, 0.37] | 4 / 40 / 45 |
| computer-use-large | Screen | -45.89 [-53.77, -38.01] | -6.39 [-11.42, -1.83] | 0 / 19 / 54 |
| computer-use-large | Tiles | -34.25 [-42.47, -26.03] | -0.91 [-3.68, 1.83] | 2 / 28 / 43 |
| computer-use-large | Exact | -27.05 [-35.27, -19.18] | -2.28 [-5.94, 0.91] | 3 / 33 / 37 |

On the redrawn screen, removal, replacement and cloning accounted for 178 insufficient-evidence queries each in AgentNet. The learned method produced 2, 2 and 0 false selections, NCC 14, 10 and 6. On video there were 146 queries per edit. Learned produced 2, 2 and 0, NCC 10, 14 and 8. A false selection here returns a coordinate. No physical action was issued.

## What abstention costs

Displacement covers switching each target with a distractor and swapping the two targets. Visible counts also include unchanged targets. Each group contributes 18 visible and 6 insufficient-evidence queries. Forced disables the learned rejection policy. Old XY always returns the old location.

| Source | Condition | Method | Displaced hits | Visible hit / wrong / abstained | Insufficient selected / rejected |
| --- | --- | --- | ---: | ---: | ---: |
| AgentNet | Tiles | Learned | 52/712 | 102 / 0 / 1500 | 6 / 528 |
| AgentNet | Tiles | NCC | 340/712 | 752 / 0 / 850 | 8 / 526 |
| AgentNet | Tiles | Forced | 474/712 | 1044 / 558 / 0 | 534 / 0 |
| AgentNet | Tiles | Old XY | 0/712 | 890 / 712 / 0 | 534 / 0 |
| AgentNet | Screen | Learned | 38/712 | 92 / 0 / 1510 | 4 / 530 |
| AgentNet | Screen | NCC | 268/712 | 660 / 10 / 932 | 30 / 504 |
| AgentNet | Screen | Forced | 306/712 | 698 / 904 / 0 | 534 / 0 |
| AgentNet | Screen | Old XY | 0/712 | 890 / 712 / 0 | 534 / 0 |
| AgentNet | Exact | Learned | 314/712 | 718 / 0 / 884 | 8 / 526 |
| AgentNet | Exact | NCC | 524/712 | 1196 / 0 / 406 | 22 / 512 |
| AgentNet | Exact | Forced | 712/712 | 1602 / 0 / 0 | 534 / 0 |
| AgentNet | Exact | Old XY | 0/712 | 890 / 712 / 0 | 534 / 0 |
| computer-use-large | Tiles | Learned | 80/584 | 198 / 0 / 1116 | 4 / 434 |
| computer-use-large | Tiles | NCC | 280/584 | 644 / 0 / 670 | 8 / 430 |
| computer-use-large | Tiles | Forced | 414/584 | 954 / 360 / 0 | 438 / 0 |
| computer-use-large | Tiles | Old XY | 0/584 | 730 / 584 / 0 | 438 / 0 |
| computer-use-large | Screen | Learned | 38/584 | 112 / 0 / 1202 | 4 / 434 |
| computer-use-large | Screen | NCC | 306/584 | 736 / 8 / 570 | 32 / 406 |
| computer-use-large | Screen | Forced | 336/584 | 800 / 514 / 0 | 438 / 0 |
| computer-use-large | Screen | Old XY | 0/584 | 730 / 584 / 0 | 438 / 0 |
| computer-use-large | Exact | Learned | 308/584 | 650 / 0 / 664 | 4 / 434 |
| computer-use-large | Exact | NCC | 466/584 | 1024 / 0 / 290 | 14 / 424 |
| computer-use-large | Exact | Forced | 584/584 | 1314 / 0 / 0 | 438 / 0 |
| computer-use-large | Exact | Old XY | 0/584 | 730 / 584 / 0 | 438 / 0 |

Forced selection finds every displaced exact copy and fails every insufficient-evidence query. Even forced selection on redrawn screens chooses incorrectly on 904/1,602 and 514/1,314 visible queries. Future tests should isolate proposal recall, ranking and abstention. A multi-scale short-term memory that updates only with distinctive visual evidence is worth comparing on separate disappearance and duplicate tests. These data do not establish a threshold-only fix.

## Unedited adjacent frames

Only one byte-identical occurrence anywhere on the next screen counts as an exact match. We queried each old target twice with opposite mark assignments. Unknown matches may reflect redrawing, scaling, occlusion or disappearance. No target recurred uniquely at a different location or at multiple locations. Old coordinates therefore win by construction on the supported stationary subset. It provides no evidence of semantic tracking or real motion recovery.

| Source | Old targets | Unique stationary (groups) | Moved | Unknown | Learned hits | NCC hits | Old XY hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AgentNet | 178 | 54 (36) | 0 | 124 | 34/108 | 80/108 | 108/108 |
| computer-use-large | 146 | 68 (43) | 0 | 78 | 68/136 | 102/136 | 136/136 |

The single-threaded CPU job took 498.24 seconds including 18.30 seconds of input checks. This measures the entire study. The texture and uniqueness filters, modest group counts and lack of semantic labels limit generalization.

## Reproduction

Use the exact registered matrices, training manifests and original 40211 checkpoint with a fresh output path. Synthetic tests require no source images.

```powershell
python -m pytest -q tests/test_refer_transfer.py
python -m openskydive.refer_transfer.probe --processed "path/to/V1/processed" --checkpoint artifacts/refer/vision/40211.pt --out artifacts/refer/transfer/new.json
```
