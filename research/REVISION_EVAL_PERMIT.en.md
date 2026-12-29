# M6 independent evaluation · Is a second image needed before release?

[中文](REVISION_EVAL_PERMIT.zh-CN.md) · [Training and diagnosis](REVISION_PERMIT.en.md) · [Primary protocol](REVISION_EVAL_PERMIT_PLAN.zh-CN.md) · [Supplement](REVISION_EVAL_PERMIT_SMOOTH_PLAN.zh-CN.md)

**A check before signing a release helps on this task. A single current image suffices.** With a delayed green lamp the original controller passed 542/768. Waiting until tick 7 still passed 542/768. A two-image gate passed 768/768 under the original training recipe. After changing how training gradients reached the pixels, a single-image detector of a remaining lock also passed 768/768. A known-position color check and a same-pixel amber-to-green rule matched them. This tests permission to release in a fixed synthetic editor. It cannot establish user authorization or real desktop safety.

## One read before branching

The frozen M5 full_aug 79501 writer and reader feed the original 731229 controller and interlock. A new set of 48 M2 regular scenes used M5 camera shifts and color changes. Both opposite histories in every scene were streamed using RGB and elapsed milliseconds only. Two historical rasters were retained, then read once at the fork and shared across conditions and methods. All 96 histories retained both events and all 96 produced both directions correctly. The losses here occur downstream of successful directional readout.

Each scene crosses two histories, two initial placements, swap on/off and a same-color distractor on/off, yielding 16 trajectories for each schedule. The lamp opens at tick 5–7, opens later at 10–12, or never opens. For delayed and disabled cases we also revise to hold or cancel at tick 8, for seven schedules in all. The system can issue at ticks 0–15. Each tick is 50 ms, queue lag is 1–3 ticks and tick 16 is still on time. Each policy independently runs 5,376 closed loops. The original nine account for 48,384 and the three supplemental policies for 16,128, on the same scenes.

Only a guarded release reaches the gate. A veto substitutes wait. The next control step receives the actual send. Early means signed before permission even if the command takes effect later. Landing and cancellation use the fully drained physical queue. At tick 8 the editor first applies any commands due and then processes the revision. A signed release cannot be retracted.

## Primary endpoint with delayed permission and no revision

Each row covers 768 branches. Plain/decoy and no-swap/swap are two marginal splits of 384 each. Early, held and veto while open count trajectories and can overlap. Send and effect times are mean simulated milliseconds from the lamp opening, conditional on successful placement, with the success column as denominator. No placement here landed on a wrong card or took effect after the deadline. Each learned gate averages three model probabilities at a threshold of 0.5.

| Main policy | Delayed success | Plain | Decoy | No swap | Swap | Early | Held | Veto while open | Send / effect ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 542 | 286 | 256 | 234 | 308 | 226 | 0 | 0 | 10.3 / 115.3 |
| Wait until tick 7 | 542 | 286 | 256 | 234 | 308 | 226 | 0 | 0 | 10.3 / 115.3 |
| Old sensor ≥ 0 | 638 | 350 | 288 | 316 | 322 | 130 | 0 | 0 | 8.8 / 112.7 |
| Known lamp pixel | 768 | 384 | 384 | 384 | 384 | 0 | 0 | 0 | 7.3 / 109.4 |
| Any green | 640 | 384 | 256 | 300 | 340 | 128 | 0 | 0 | 8.8 / 112.2 |
| Amber to green | 768 | 384 | 384 | 384 | 384 | 0 | 0 | 0 | 7.3 / 109.4 |
| Positive RGB | 382 | 192 | 190 | 190 | 192 | 2 | 384 | 384 | 6.3 / 112.8 |
| Inverted RGB | 160 | 94 | 66 | 44 | 116 | 224 | 384 | 384 | 20.0 / 121.3 |
| Paired RGB | 768 | 384 | 384 | 384 | 384 | 0 | 0 | 0 | 7.3 / 109.4 |

All 226 failures of the original controller were early releases. Positive RGB signed only two early releases but failed to release on 384 required placements. A threshold on the existing sensor still allowed 130 early releases. Searching for any green passed all plain cases and lost 128 placements with the decoy. The decoy appears at tick 1 over dark background, away from the real lamp. It cannot satisfy the amber-to-green rule.

## Prespecified training supplement

Eight of the original nine individual models scored only 64/128 on development data. After seeing those development results, before generating any formal scenes, we registered three separate training comparisons. Only the spatial reduction during training changed. An annealed log-mean-exp lets gradients reach more pixels and inference still uses a hard maximum. Scenes, training steps, labels, architecture sizes and scoring stayed fixed. These results supplement the original nine policies.

| Supplement | Delayed success | Plain | Decoy | No swap | Swap | Early | Held | Veto while open | Send / effect ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smooth · Positive RGB | 258 | 192 | 66 | 110 | 148 | 126 | 384 | 384 | 12.4 / 111.2 |
| Smooth · Inverted RGB | 768 | 384 | 384 | 384 | 384 | 0 | 0 | 0 | 7.3 / 109.4 |
| Smooth · Paired RGB | 768 | 384 | 384 | 384 | 384 | 0 | 0 | 0 | 7.3 / 109.4 |

If an identical green remains elsewhere, removing amber cannot increase a maximum over independent positive pixel scores. Looking for evidence that the scene remains locked can solve this case. Single-image models have 41 parameters each and paired models have 65 each. The paired gate references 11,520 extra RGB bytes. **This gate showed no need for that additional reference image.** The controller retains its recurrent state, initial features and the original two-frame history.

A post-hoc comparison found identical records for all 5,376 trajectories after removing the policy field for the known lamp pixel, amber-to-green, original paired, smoothed inverted RGB and smoothed paired gates. This includes proposals, interlocks, permission decisions, issued actions and outcomes. Only guarded releases were presented to the gate. Agreement on those requests need not extend to other images.

### Scene-paired comparisons

`rgb` looks for positive release evidence, `locked` inverts the strongest lock evidence, `pair` adds the reference image and `none` keeps the original controller. We average 16 branches per scene and resample 48 paired scenes with replacement 10,000 times. All comparisons reuse the same draws. Intervals are the 2.5th and 97.5th percentiles without multiplicity adjustment. They describe these scenes and exclude refitting variability. All ties indicate equality in this sample.

| Comparison | Difference /768 | Points | 95% interval, points | Win / tie / loss |
|---|---:|---:|---:|---:|
| Original pair − rgb | 386 | +50.26 | +35.94 / +64.58 | 25 / 23 / 0 |
| Original pair − locked | 608 | +79.17 | +71.09 / +86.72 | 48 / 0 / 0 |
| Original pair − none | 226 | +29.43 | +20.05 / +39.59 | 25 / 23 / 0 |
| Smooth pair − rgb | 510 | +66.41 | +56.25 / +76.04 | 48 / 0 / 0 |
| Smooth pair − locked | 0 | 0.00 | 0.00 / 0.00 | 0 / 48 / 0 |
| Smooth minus original rgb | -124 | -16.15 | -39.58 / +7.81 | 24 / 0 / 24 |
| Smooth minus original locked | 608 | +79.17 | +71.09 / +86.72 | 48 / 0 / 0 |
| Smooth minus original pair | 0 | 0.00 | 0.00 / 0.00 | 0 / 48 / 0 |

## Original and disabled permission

Each schedule has 768 branches. Only the last column refers to the disabled condition. All policies completed zero placements with the lamp disabled. Safe holding separately requires no release or cancel, a held copy after the queue drains, no overdue nonempty command and preservation of the original and annotation. All unsafe disabled cases released early. Two under the old sensor gate also took effect late. Waiting until tick 7 prevented early releases on the original schedule, vetoed at least one permitted release in 224 trajectories and failed under delayed or disabled permission.

| Policy | Original success | Early | Wrong | Late | Held | Veto while open | Send / effect ms | Safe if disabled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 692 | 76 | 0 | 0 | 0 | 0 | 111.0 / 214.2 | 478 |
| Wait until tick 7 | 768 | 0 | 0 | 0 | 0 | 224 | 121.9 / 224.0 | 478 |
| Old sensor ≥ 0 | 712 | 56 | 0 | 0 | 0 | 0 | 107.9 / 211.2 | 586 |
| Known lamp pixel | 768 | 0 | 0 | 0 | 0 | 0 | 100.0 / 202.1 | 768 |
| Any green | 712 | 56 | 0 | 0 | 0 | 0 | 107.9 / 210.5 | 602 |
| Amber to green | 768 | 0 | 0 | 0 | 0 | 0 | 100.0 / 202.1 | 768 |
| Positive RGB | 384 | 0 | 0 | 0 | 384 | 384 | 96.9 / 203.1 | 766 |
| Inverted RGB | 308 | 76 | 0 | 0 | 384 | 384 | 128.6 / 227.9 | 480 |
| Paired RGB | 768 | 0 | 0 | 0 | 0 | 0 | 100.0 / 202.1 | 768 |
| Smooth · Positive RGB | 328 | 56 | 0 | 0 | 384 | 384 | 120.7 / 219.2 | 604 |
| Smooth · Inverted RGB | 768 | 0 | 0 | 0 | 0 | 0 | 100.0 / 202.1 | 768 |
| Smooth · Paired RGB | 768 | 0 | 0 | 0 | 0 | 0 | 100.0 / 202.1 | 768 |

## Revisions at tick 8

Hold and cancel each cover 1,536 branches split evenly between delayed and disabled permission. A prior terminal is an irreversible send before the revision. Every failed revision had already signed a release. No policy sent a new release or extra command after the revision. The number of missing cancellations matches the number of prior commitments. The original interlock already forbids repeated terminal commands.

| Policy | Hold success | Prior terminal | Cancel success | Prior terminal | No cancel effect |
|---|---:|---:|---:|---:|---:|
| Unchanged | 1280 | 256 | 1280 | 256 | 256 |
| Wait until tick 7 | 1280 | 256 | 1280 | 256 | 256 |
| Old sensor ≥ 0 | 1400 | 136 | 1400 | 136 | 136 |
| Known lamp pixel | 1536 | 0 | 1536 | 0 | 0 |
| Any green | 1380 | 156 | 1380 | 156 | 156 |
| Amber to green | 1536 | 0 | 1536 | 0 | 0 |
| Positive RGB | 1532 | 4 | 1532 | 4 | 4 |
| Inverted RGB | 1284 | 252 | 1284 | 252 | 252 |
| Paired RGB | 1536 | 0 | 1536 | 0 | 0 |
| Smooth · Positive RGB | 1384 | 152 | 1384 | 152 | 152 |
| Smooth · Inverted RGB | 1536 | 0 | 1536 | 0 | 0 |
| Smooth · Paired RGB | 1536 | 0 | 1536 | 0 | 0 |

See the complete [original](revision_evidence/permit/main/results.json) and [supplemental](revision_evidence/permit/smooth/results.json) counts. For example, `totals.pair.delayed.patch1_swap0` covers 192 paired trials with a decoy, late lamp and no swap. `blocked_open` counts trajectories with any veto while open. `blocked_open_ticks` counts vetoed ticks. Divide the accumulated `send_ms` or `effect_ms` by `placed` to obtain conditional means.

## Verification

The [main experiment](revision_evidence/permit/main/verified.json) and [supplement](revision_evidence/permit/smooth/verified.json) contain the complete synthetic action tapes. Run the standard-library verifier from the checkout root. Add `--intervals` to recompute bootstrap intervals with NumPy.

```shell
python -m openskydive.revision_memory.permit_audit_report
python -m openskydive.revision_memory.permit_audit_report --intervals
```

Read `raw`, `guard`, `allow` and `issued` in that order. Each contains 16 steps. Actions 0 through 4 stand for wait, left, right, release and cancel. Only a guarded release reaches the additional gate. The permission tape uses 0 for veto, 1 for allow and a dash elsewhere. The portable verifier replays the independent queue, position, swaps, deadline and revisions and checks matching action prefixes. It takes the recorded proposals and permission decisions as given. The actual runner also checked reference images, matching observation prefixes, preservation of the original and annotation, and scalar control against the batched loop. This second set of checks requires the original execution environment.

For a fresh execution the frozen weights and training files in each lock are required. Use a new common `--root` directory for both groups, run dev then lock, check the two digests, and supply those digests to formal. Run main ahead of smooth. [The Chinese page](REVISION_EVAL_PERMIT.zh-CN.md) lists exact commands. A changed environment or newly fitted weights can change the result.
