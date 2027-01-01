# Reusing a location or a thumbnail after cards swap

[中文](REFER_VISION.zh-CN.md) · [Registered method (中文)](REFER_VISION_PROTOCOL.zh-CN.md) · [Decision criteria](REFER_DESIGN.en.md) · [Training](refer_evidence/vision/training.json) · [Development](refer_evidence/vision/development.json) · [Calibration analysis](refer_evidence/vision/calibration_attribution.json)

**On 32 synthetic development scenes, normalized cross-correlation (NCC) with two stored crops outperformed learned reranking.** When the candidates exchanged places, retaining old coordinates failed on all 128 queries. NCC found all 128, the learned path 92. Relative to NCC, learning lost 36 and recovered none. Both declined all 192 queries with insufficient evidence. These results measure point selection. Separate evaluation accounts for language delay, movement and actual release in the simulated editor.

## The two decisions

The [editor](../openskydive/refer/canvas.py) starts with two known boxes from an earlier snapshot. If the agent asks a question, its transparent drawing layer shows a circle and a square. Direct instructions refer to the original order without marks. The application can move, replace, delete or duplicate a thumbnail. Current coordinates and identifiers are hidden. Discovery of the first two boxes is outside this experiment.

The [visual module](../openskydive/refer/vision.py) identifies which candidate was circled from the annotation pixels. It stores two 32×32 RGB patches and a one-byte binding, or 6,145 bytes per stream, excluding parameters, temporary buffers and object overhead. A shape answer selects a patch. Two scales and color versus gray matching yield four full-screen correlation maps and five distinct peaks. NCC ranks the peaks directly. The learned method runs a shared convolutional encoder over the reference and the same five candidates. Its scores include an empty alternative. Both methods calibrate a minimum score and a gap to the runner-up independently.

[Training](../openskydive/refer/vision_train.py) uses 192 groups of original patterns, six changes, two queries and three reference versions per group for 6,912 retrieval examples. The clean crop receives twice the weight of each of the two composites. The complete model has 44,244 parameters, including separate binding heads for isolated marks and flat images. Each seed runs 160 binding updates, 18 retrieval epochs and calibration on a further 48 groups. All three seeds, including data preparation, took 340.95 s on one CPU thread. Seed 40211 was selected in advance. Other seeds check sensitivity.

## How correct matches were lost

A [post hoc calibration audit](refer_evidence/vision/calibration_attribution.py) holds the seed, thresholds and correct historical index fixed. The clean stream contains 576 queries from 48 groups, six changes and two targets. All 432 uniquely visible targets were among the five peaks. In 144 other cases the target had vanished or could not be uniquely identified.

| Stage | NCC | Learned |
| --- | ---: | ---: |
| Correct best nonempty candidate / 432 | 432 | 426 |
| Correct candidates lost to the empty class | N/A | 55 |
| Further correct candidates lost to thresholds | 5 | 78 |
| Final correct / 432 | 427 | 293 |
| Selections without evidence before thresholds / 144 | 144 | 4 |
| Selections without evidence after thresholds / 144 | 0 | 0 |

Calibration prioritizes zero selections without evidence. The minimum score and margin were 0.895 and 0.045 for NCC, versus 0 and 0.99 for the learned method. The two score scales differ. The learned ranking lost six visible targets. Abstention lost another 133. The calibration sample cannot independently establish that a weaker cutoff would be appropriate. A useful follow-up would test ranking, duplicate recognition and threshold transfer separately on fresh material.

## Results on 32 development groups

Six changes, two mark assignments and two answers give 768 queries. Several queries share each visual asset. The swap column covers only the two candidates trading places. A hit requires the predicted point to fall inside the correct half-open 32×32 box.

| Method | Visible hits / 576 | Wrong visible | Visible abstentions | Swap hits / 128 | Selected without evidence / 192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned 40211 | 432 | 0 | 144 | 92 | 0 |
| NCC | 576 | 0 | 0 | 128 | 0 |
| Old location | 320 | 256 | 0 | 0 | 192 |
| Current salience only | 0 | 576 | 0 | 0 | 192 |
| Flat composite only | 424 | 0 | 152 | 90 | 0 |
| Learned, forced choice | 558 | 18 | 0 | 124 | 192 |
| Learned 40213 | 524 | 0 | 52 | 114 | 0 |
| Learned 40217 | 420 | 0 | 156 | 90 | 0 |

The primary model scored 92/128 in each of stationary, exchange with distractors and candidate swap. Deletion, replacement and duplication each left 64 queries about the unaffected object. It found 50, 52 and 54 of those respectively. It declined all 64 affected queries in each condition. The isolated and composite binding heads both scored 384/384, repeating each past annotation across six future changes. The difference between storage methods cannot be attributed solely to recognizing the circle or square.

With direct order instructions and no marks, the learned method, NCC and the composite ablation found 432, 576 and 432 visible targets respectively. Pass `overlay=None` or `asked=False` for direct instructions. The latter ignores even a stale overlay buffer. When a question has been asked, the composite head gets no separate truth signal about whether the marks are legible. Current salience deliberately forces a choice without consulting any stored roles.

On the marker path, single-threaded CPU binding (384 calls) and localization (768 calls) had median / P95 latencies of 0.32 / 0.48 and 9.22 / 12.87 ms respectively for the learned method. NCC took 0.20 / 0.34 and 7.98 / 10.53 ms. These measurements exclude capture, rendering, language, queue and application feedback.

## Reproduction

Run from a fresh project root with Python 3.12, PyTorch 2.12.1, Pillow 13, OpenCV 4.14 and NumPy 2.5.5. OpenCV comes from the optional desktop dependencies and only processes local arrays here. The commands require no Qwen weights or network. Training and development refuse existing reports and weights and allow a fresh common `--out` directory. The post hoc script expects the default `artifacts/refer/vision` directory.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m pytest -q tests/test_refer_canvas.py tests/test_refer_vision.py
python -m openskydive.refer.vision_train --smoke
python -m openskydive.refer.vision_dev --smoke
python -m openskydive.refer.vision_train
python -m openskydive.refer.vision_dev
python -m research.refer_evidence.vision.calibration_attribution
~~~

The [source lock](refer_evidence/vision/lock01.json) includes tests and registration. Ten initial tests and all twelve tests after the safeguards passed. The dry run uses training indices 0 and 1 for fitting, 2 for threshold checks and 3 to check deployment. Before and after adding the explicit no-question flag, bounds and precision checks and output protection, the dry-run weights and all non-timing fields were identical. Full training ran once. The following hashes describe local PyTorch serialization. Check tensors and thresholds when reproducing on a different stack.

| CPU | SHA-256 |
| --- | --- |
| `40211.pt` | `29510d8a37b0777b1666fa5de6897d8b94ab7235dee1346f9bce24a576ffbe92` |
| `40213.pt` | `eb1a6972e503eb150717c87de5ba458e82ea25cb23541ae34e7fe7b9c9cbde0c` |
| `40217.pt` | `c986d9b89545706dc6100887a2a3982308525de4c9d5ef084278aed7ed4266f6` |
