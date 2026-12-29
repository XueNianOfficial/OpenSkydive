# M3 · Did the memory miss the evidence or did the reader fail?

[中文](REVISION_EVAL_M3.zh-CN.md) · [Independent registration](REVISION_EVAL_TRANSFORM.zh-CN.md) · [Training design](REVISION_MEMORY_TRAIN_READER_PLAN.md)

**Augmentation helped recover the directions in retained frames. Neither augmented architecture won the registered comparison.** On combined camera translation and color shift, both augmented readers passed 144/144 groups with the two correct frames supplied by the judge. With the same learned online writer they passed 64/144. The three aligned seeds passed 41, 15 and 8 groups. Relative minus flat was 0 percentage points, with a 95% paired interval of [0, 0]. All 48 scene differences were zero. These data cannot establish architectural equivalence in other settings.

## Paired camera interventions

Fresh M2 regular streams 50000–50047 reuse the range of ordinary layouts. Each scene supplies four histories with the same timeline and final image, covering all left/right combinations of two signals. The writer stores two RGB frames before seeing the request. We align writer seeds 49201–49203, reader seeds 59301–59303 and control seeds 731229–731231. Independent units are the 48 scenes. We bootstrap scenes 2,000 times using seed 29122026 with percentile intervals and no multiple comparison correction.

Training augmentation allowed up to two pixels on either axis and per-channel scaling of 0.94–1.06 with additive shifts up to five. Translation here moved the scene outward by three pixels and up by two without cropping task elements. Color processing scaled RGB by (0.87, 0.90, 0.88), rounded, then added (17, 10, 15). The vertical shift falls inside the training range. Horizontal displacement and the color transform exceed it. This tests specific interventions on familiar layouts.

## Same cache, different readers

Coverage counts histories with both events retained, out of 576. Each other cell gives **online / privileged** group counts out of 144 per side. Success requires all eight answers across four histories. Privileged selection uses the first frame of each actual event.

| Condition | Coverage | Original M2 | Flat | Flat augmented | Relative | Relative augmented |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 576 | 144/144 | 144/144 | 144/144 | 144/144 | 144/144 |
| Translation | 440 | 90/112 | 81/120 | 91/144 | 84/136 | 91/144 |
| Color | 576 | 144/144 | 144/144 | 144/144 | 144/144 | 144/144 |
| Combined | 355 | 58/87 | 59/116 | 64/144 | 62/140 | 64/144 |
| Horizontal only | 518 | 116/132 | 117/144 | 117/144 | 115/139 | 117/144 |
| Vertical only | 566 | 138/144 | 137/142 | 138/144 | 137/143 | 138/144 |

Under the combined shift, augmenting the flat reader gained 28 privileged groups or 19.44 points [9.03, 29.86]. Online it gained only 5 groups or 3.47 points [0, 8.33]. The augmented relative reader got both directions right in 451/576 online histories, including 96 with incomplete evidence. Individual correct answers can overstate actual retention. The relative head uses a horizontal moment prior. The flat head flattens pooled features. Training budgets match, computation differs.

## From readout to action

Each augmented reader ran independent closed loops under both camera policies. Identical counts are shown once. Each route comprises 4,608 requests, 1,152 groups of four requests with the same history and 288 groups of 16, with and without card exchange scored separately. All five routes passed every case for unchanged images and color alone. Single-axis shifts were readout diagnostics only.

| Shift | Directions and live camera | Single | All four | All 16 | Wrong drop | Early release |
|---|---|---:|---:|---:|---:|---:|
| Translation | Online augmented, shifted | 4440 | 989 | 179 | 152 | 17 |
| Translation | Online augmented, restored | 4456 | 1000 | 182 | 152 | 0 |
| Translation | True directions, shifted | 4592 | 1140 | 284 | 0 | 16 |
| Combined | Online augmented, shifted | 4343 | 895 | 126 | 254 | 12 |
| Combined | Online augmented, restored | 4354 | 902 | 128 | 254 | 0 |
| Combined | True directions, shifted | 4596 | 1143 | 285 | 0 | 12 |

Wrong and early drops may overlap. Hold and cancellation had no extra commands or releases. Even with eight correct answers, three groups under translation and two under combined shifts failed the action test. Restoring the live camera after reading removed these failures. Feeding true directions still left three failures under the combined shift. These interventions are diagnostics. There were no mid-drag changes of mind or real desktop actions. A follow-up should augment the writer and check online coverage and actual execution together.

## Verification

The SHA-256 lock is 635d36b42025e79ee771affb84bda3abc89a94208a2ae01bcbb73242b49cfc01. All 34,560 reads and 92,160 actual loops completed without motion result reuse. Fixed checks on 720 scalar reads and 240 scalar control runs found no discrete disagreement. The judge independently reconstructed effects from issued commands.

[Reads](revision_evidence/m3/read.csv) · [Loops](revision_evidence/m3/control.csv) · [Paired intervals](revision_evidence/m3/paired.csv) · [Offline verification](REVISION_EVAL_README.en.md)
