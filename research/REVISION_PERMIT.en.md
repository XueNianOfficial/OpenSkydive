# M6 · A final check before release

[简体中文](REVISION_PERMIT.md) · [Study design](REVISION_PERMIT_DESIGN.md) · [Training plan](REVISION_PERMIT_REGISTER.zh-CN.md) · [Smoothing plan](REVISION_PERMIT_SMOOTH_REGISTER.zh-CN.md) · [Independent evaluation](REVISION_EVAL_PERMIT.en.md)

**A controller can release early for two different reasons.** It can misread the light, or it can issue a release despite its own negative permission score. Both occurred in M5. M6 adds one check after the frozen drag controller. The check can only replace a proposed release with WAIT. The next step receives the command actually issued. Earlier commands in flight still take effect.

## Diagnosing 192 early releases

[Reconstruction](revision_evidence/permit_train/m5-check.json) covered 48 M5 scenes, three paired initializations and 4,608 trajectories under the combined camera and clock changes. We checked 35 source and checkpoint files and 132 result files. Re-rendering with the recorded directions matched the original motor proposals, issued commands and final judgments. All early releases occurred without a swap. The original permission sensor uses zero as its logit threshold.

| Motor seed | Early releases | Negative score, still released | Mistaken permission |
| --- | ---: | ---: | ---: |
| 731229 | 56 | 28 | 28 |
| 731230 | 4 | 4 | 0 |
| 731231 | 132 | 8 | 124 |
| Total | 192 | 40 | 152 |

A shadow controller saw the untransformed frames while retaining identical direction readouts and actual command histories. Its scores were negative on all 192 erroneous steps and it proposed no releases at those moments. The simulation never followed this alternative policy forward. The comparison identifies a response to the images but cannot count recovered tasks.

## Look for permission or for a remaining lock?

The lamp starts amber and turns green. Add an unrelated patch with the same green. Once the lamp lights, the set of visible colors may merely lose amber. A function scoring each RGB pixel independently and taking a maximum cannot increase its score when its input set only shrinks. Detecting the continued presence of amber offers a simple alternative.

Each head uses two affine layers with eight ReLU units between them. The single-image `rgb` and `locked` heads both have 41 parameters. The former uses the maximum pixel score. The latter negates the maximum after pooling. The 65-parameter `pair` head concatenates the current RGB and the matching initial pixel before scoring. Retaining the original control frame costs an extra 11,520 bytes. Every method sees the entire image without coordinates. Each learned arm averages three sigmoid probabilities and passes the existing release only at a mean of at least 0.5.

Each of 192 training scenes crosses permission on or off with a distractor present or absent, giving 768 examples. Matched image pairs share translation and color changes. Each of 256 updates draws four complete scenes. The table counts correct predictions on 128 examples from 32 separate development scenes. The mean column thresholds the average probability.

| Training and input | 89601 | 89602 | 89603 | Probability mean |
| --- | ---: | ---: | ---: | ---: |
| Hard max, RGB permission | 64 | 64 | 64 | 64 |
| Hard max, RGB locked | 64 | 64 | 64 | 64 |
| Hard max, image pair | 64 | 128 | 64 | 128 |
| Smoothed fit, RGB permission | 96 | 96 | 95 | 96 |
| Smoothed fit, RGB locked | 128 | 128 | 128 | 128 |
| Smoothed fit, image pair | 128 | 128 | 128 | 128 |

Only one of the original nine models passed every development condition on its own. For the other eight, the initial maximum was identical across all 384 lamp-change pairs, and every tied maximum lay outside the changing region. For the successful paired seed 22 pairs escaped this pattern. Opposing labels sending gradients through identical maxima can leave predictions near 0.5. The initial association alone does not establish zero gradient throughout training.

After seeing development results we locked one further training contrast. Replace max during fitting by temperature times the log of the mean exponentiated score, computed via logsumexp, with a geometric temperature schedule from 0.2 to 0.02. The locked arm still negates the pooled score. Training is otherwise unchanged and all deployments use hard max. Every smoothed locked and paired seed passed every development case. The forward RGB ensemble permitted all 32 forbidden examples with the distractor present. Failure of the original fit does not establish a need to retain the initial image.

## Verification

The table shows development results. The independent [nine-arm trial](REVISION_EVAL_PERMIT_PLAN.zh-CN.md) used M5 79501 and motor 731229. In its delayed-light condition the original policy and waiting until tick 7 each achieved 542/768. The image pair, a known-position rule and the amber-to-green rule each achieved 768/768. In the [three additional arms](REVISION_EVAL_PERMIT_SMOOTH_PLAN.zh-CN.md), the smoothed single-image lock detector and image pair both achieved 768/768. This synthetic interface permits a simpler solution without storing the initial image. Check late releases, false vetoes and responses to stop requests in the [evaluation](REVISION_EVAL_PERMIT.en.md).

The first command uses the standard library to check summary hashes, development errors, initial-response counts and the original early-release breakdown. Full neural verification requires rebuilding the models. The remaining commands train and reload both sets on a single CPU thread. Use fresh output directories. The smooth comparison verifies the original byte-level training manifest, including line endings, PyTorch 2.12.1+cu132 and NumPy 2.5.5 version strings. No GPU is used. Replaying the original M5 trajectories requires additional local artifacts and checkpoints.

```powershell
python -S -m openskydive.revision_memory.training_report
python -m openskydive.revision_memory.permit_train lock --out artifacts/permit/hard-new
python -m openskydive.revision_memory.permit_train train --out artifacts/permit/hard-new
python -m openskydive.revision_memory.permit_train check --out artifacts/permit/hard-new
python -m openskydive.revision_memory.permit_smooth lock --out artifacts/permit/smooth-new
python -m openskydive.revision_memory.permit_smooth train --out artifacts/permit/smooth-new
python -m openskydive.revision_memory.permit_smooth check --out artifacts/permit/smooth-new
```
