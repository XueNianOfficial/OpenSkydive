# Did we keep both events or just guess their directions?

[中文](REVISION_MEMORY_TRAIN.md) · [Overall design](REVISION_DESIGN.en.md) · [First training plan](REVISION_MEMORY_TRAIN_PLAN.md) · [Mixed-duration plan](REVISION_MEMORY_TRAIN_MIXED_PLAN.md)

**Development results only.** The writer observes one 80×48 RGB image at a time. Before any request arrives it can keep two. Four different histories lead to exactly the same current screen. The user may subsequently refer to the first event, refer to the second, hold or cancel. This report covers retention and readout. See the [controller study](REVISION_CONTROL.en.md) for the separate action problem.

Each development condition has 32 independently generated scenes. Cross four histories per scene with three initializations to obtain 384 history and seed combinations. Coverage means that at least one image from each event survived. Readout is forced to choose two directions. Count a scene only if both answers are correct for each of its four histories. The denominator for that test is 32 scenes per seed. Reusing seeds creates repeated measurements.

## M1 with fixed durations

Train the single-frame and double-frame variants separately on 240 scenes each. Four networks start from the same initialization and see the same batches of six scenes with four histories each. Keep the weights after 400 updates. Each network contains 68,892 parameters. Respectively 59,530, 59,465, 50,217 and 59,579 parameters receive gradients in the joint, pair-only, independent and explicitly supervised runs. All writers use the same explicitly supervised direction reader. The joint writer and reader are separate networks.

An offline teacher evaluates 276 pairs per prefix. Without two distinct readable markers it abstains from placement and can complete only hold and cancel, scoring 0.5. With both markers the reference solves all requests and swap cases, scoring 1. This is a conservative proxy. Its normalized row averages equal the binary cue indicator for all 960 histories of each variant.

Fitting the sum of two independent utilities leaves maximum residuals of 0.45652 and 0.41700. Nevertheless, ranking individual images recovers an optimal pair on every single-frame example. In the double-frame variant four images tie. Only four of the six highest-ranked pairs span both events. Earliest-first tie resolution always duplicates the first event. Network predictions can break those ties.

| Retention | Single coverage /384 | Single both /384 | Single all four /32 by seed | Double coverage /384 | Double both /384 | Double all four /32 by seed |
|---|---:|---:|---|---:|---:|---|
| Joint |384|384|32·32·32|384|384|32·32·32|
| Pair only |384|384|32·32·32|294|339|10·32·16|
| Independent |384|384|32·32·32|214|276|6·5·5|
| Explicit cue |384|384|32·32·32|108|214|2·0·0|
| Explicit cue plus minimum gap |372|375|31·31·31|384|384|32·32·32|
| Mean pixel difference |111|221|0·0·0|99|213|0·0·0|
| Recent |0|96|0·0·0|0|96|0·0·0|
| Every eight frames |0|105|0·0·0|0|114|0·0·0|
| Every 400 ms |12|117|1·1·1|12|117|1·1·1|
| Fixed random priorities |0|108|0·0·0|0|135|0·0·0|
| Template rule |384|384|32·32·32|384|384|32·32·32|

Seeds are 39101, 39102 and 39103. The recent, periodic and fixed random choices always retain zero-based indices 22/23, 8/16 and 7/20. One fixed draw cannot estimate expected random performance. Full-history weighted readout and privileged evidence selection also read all 384 correctly in each variant. The M1 gap rule can only keep indices 0 and 2 on the third arrival. It drops any first event at index 1. This explains all 12 single-frame coverage misses in a post-hoc check.

## M2 with variable durations

A fresh set of 960 training histories includes events lasting one to four images each. The two events can appear next to each other on the same card. A visible 3×2 pixel mark stays fixed within one event and changes location across events. Frame intervals vary from 12 to 120 ms. Training observes 6,320 complementary pairs, 4,992 pairs showing the same event, and 54 histories with adjacent events on the same side. A frame is useful if it participates in any optimal pair. This removes the vote-count advantage of longer events.

One CNN shares 59,613 parameters across writing and reading. A 1×1 convolution maps early features to a two-channel 24×40 representation per image. If d is the squared distance between those representations, the complement estimate is sigmoid(5 × (log(1+d) − log(2))). The base score is the sum of frame qualities. If both exceed 0.5, subtract 0.75 times the estimated probability of redundancy. The network has no access to marker IDs, true positions or a color table. Comparing alternative scores on the same weights isolates the selection rule. A separately trained ablation removes the complement loss. Use 600 updates with initializations 49201, 49202 and 49203.

| Retention | Coverage /384 | Both answers /384 | Both correct without coverage | All four /32 by seed |
|---|---:|---:|---:|---|
| Joint |384|384|0|32·32·32|
| Independent, same network |159|252|93|3·3·4|
| Minimum two-frame gap |251|304|53|8·10·11|
| Minimum 80 ms gap |198|274|76|3·4·5|
| Pixel difference with quality |165|258|93|3·3·5|
| Known marker with quality |384|384|0|32·32·32|
| Retrained without complement loss |140|251|111|5·3·3|
| Pixel difference alone |72|187|115|0·0·0|
| Template rule |384|384|0|32·32·32|
| Recent |0|96|96|0·0·0|
| Full history, ordered weighting |384|340|0|23·23·23|
| Privileged evidence |384|384|0|32·32·32|

Independent selection got both answers right in all 192 same-side cases despite covering both events just 99 times. Only 60 opposite-side cases had both answers right. The full-history reader weights ordered pairs without removing redundant observations. Its mistakes say little about the value of extra storage with a better reader. The template has strong prior knowledge of the color, shape and marker layout.

## Space and timing

The persistent tensors use 23,088 bytes per stream. Two RGB images account for 23,040 bytes. Indices, timestamps and clock state use six int64 entries. The Python counter, weights, incoming image, three-image staging tensor and temporary activations are separate. Measuring process memory would also require accounting for those allocations.

On one CPU thread with PyTorch 2.12.1, 704 warmed updates took a median of 1.99 ms and p95 of 2.51 ms for M2 joint selection. M1 double-frame joint selection took 1.81 and 2.28 ms respectively. Across 32 reads, M2 took 2.06 and 2.47 ms. Other processes were active. These figures exclude capture, control, input delivery and model loading.

## Reproduction

With an activated Python 3.12 project environment, use a fresh output directory. CPU training is available on systems without the original RTX 5090.

~~~powershell
python -m openskydive.revision_memory.train_memory --device cpu
python -m openskydive.revision_memory.memory_dev
python -m openskydive.revision_memory.memory_fit_shared --device cpu
python -m openskydive.revision_memory.memory_dev_shared
~~~

The registered CUDA route uses `--device cuda` on an RTX 5090 with nvidia-smi. It checks headroom three times before optimization and every 100 steps during training. Peak reserved GPU memory was 830 MiB in M1 and 886 MiB in M2. Cross-device training can yield different weights. A partially completed, identically configured run can resume from completed seeds with `--resume`.

After training, verify the reports and inspect single histories.

~~~powershell
python -m pytest -p no:cacheprovider -q tests/test_revision_memory_training.py tests/test_revision_memory_shared.py
python -m openskydive.revision_memory.memory_report
python -m openskydive.revision_memory.memory_report --mixed --json
python -m openskydive.revision_memory.memory_dev --checkpoint artifacts/memory/repeat/39101.pt --history 1 --example-seed 0
python -m openskydive.revision_memory.memory_dev_shared --checkpoint artifacts/memory/mixed/49201.pt --history 1 --example-seed 0
python -m openskydive.revision_memory.memory_dev_shared --verify-only
python -m openskydive.revision_memory.memory_profile
~~~

The [Chinese report](REVISION_MEMORY_TRAIN.md) gives checksums and the complete timing table. The streaming interfaces are [load_memory](../openskydive/revision_memory/memory.py) and [load_shared](../openskydive/revision_memory/memory_shared.py). Push one uint8 image per batch member and an increasing integer millisecond timestamp. Snapshots contain the selected images, times since the first frame and zero-based indices. Rebase times to the fork only when the request arrives. Direction logits are uncalibrated.
