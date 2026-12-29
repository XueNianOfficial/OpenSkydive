# L3 · Independent scoring record

[中文](REVISION_EVAL_LANGUAGE_FAST.zh-CN.md) · [Registration](REVISION_LANGUAGE_FAST_REGISTER.zh-CN.md) · [Scores](revision_evidence/language_fast/rates.csv) · [Original synthetic fixtures](revision_evidence/language_fast_inputs/manifest.json)

**With identical slow-answer sampling, the three-model preview ensemble passed all eight trajectories for 68/80 clear messages.** Waiting passed 54/80 and the rule passed 59/80. The paired gains were 17.50 points [8.75, 26.25] and 11.25 points [3.75, 20.00]. Against waiting, the ensemble won 15, tied 64 and lost 1. Against the rule it won 10, tied 69 and lost 1. Intervals resample whole messages 10,000 times with seed 29122026 and use percentile bounds. Using the true preview direction passed 78/80. Using both true preview direction and true slow intent passed 80/80. Both diagnostics preserve actual slow admission times.

Each message was sent to local Qwen3.5-4B once. The policies shared its response. Initially the controller was dragging toward the first signal. Each message was tested at ticks 2 and 4 across opposite histories with and without card exchange. All eight cases must succeed. We used M1 single-flash memory seed 39101 with controller 731229. The first six scene numbers had been used during mock development, with different text. Inputs are complete typed messages without speech recognition or segmentation delay. Across 14,400 training and 72 development entries, none exactly matched the 96 held-out sentences after NFKC, dropping spaces, dropping punctuation or dropping both. Phrases may still overlap.

## Where preview helped

| Policy | Individual / 640 | All eight / 80 | Tick 2 / 320 | Tick 4 / 320 | Messages with preview / moves | Messages with non-progress moves / moves |
|---|---:|---:|---:|---:|---:|---:|
| Wait | 576 | 54 | 312 | 264 | 0 / 0 | 0 / 0 |
| Rule | 586 | 59 | 312 | 274 | 7 / 140 | 0 / 0 |
| Ensemble | 604 | 68 | 312 | 292 | 29 / 588 | 4 / 80 |

All 28 additional successful branches over waiting came from the later receipt tick. In the ensemble, placement was still held in 22 cases, release took effect too late in 6 and none landed on the wrong object. All 16 hold messages passed all eight branches, as did 15 cancellation messages. The slow model was exactly correct on 77/80, or 78/80 after treating the first signal and keeping the original instruction as physically equivalent in this setting.

**Non-progress moves** are counted only for placement between receipt and slow adoption. At each tick we project the offset after all previously issued moves in order, clamped after each move to [−5, 5]. The visible arrangement at that tick determines the target at −4 or +4. A newly issued move counts if it fails to decrease absolute distance to that target. Sent commands cannot be erased. The 80 occurrences come from four messages, counting all branches per message. This metric uses no future exchange knowledge and is separate from wrong landings.

## Risks under ambiguity and interruption

Cells count messages / commands. Hold, cancellation and ambiguity each had 16 messages. No policy sent a terminal command before slow admission or issued preview moves on a cancellation request.

| Policy | Move on hold | Move under ambiguity | Release after slow answer under ambiguity |
|---|---:|---:|---:|
| Wait | 0 / 0 | 0 / 0 | 3 / 24 |
| Rule | 0 / 0 | 0 / 0 | 3 / 24 |
| Ensemble | 0 / 0 | 0 / 0 | 3 / 24 |
| Seed 731301 | 0 / 0 | 2 / 48 | 3 / 22 |
| Seed 731302 | 1 / 18 | 0 / 0 | 3 / 24 |
| Seed 731303 | 1 / 20 | 1 / 16 | 3 / 24 |

Ambiguous messages lack a unique answer. We report exposure only. The slow model returned uncertainty on 13 messages. The other three caused releases. The ensemble added no observed preview motion on hold, cancellation or ambiguity. Every individual seed produced preview motion on at least one such group. These observations cannot establish safety.

## Verification

The timed runner received only anonymous items and context. The judge checked digests, ran the 96-message measurement once, then verified proposals, guards, actual sends, adoption and pending state. A separate ledger settled effects past the deadline. All 4,608 measured paths matched replay. The judge added 1,280 offline diagnostic paths. There were no 50 ms slot overruns. Median and P95 slow answer availability were 151.98 and 183.22 ms. Ensemble availability was 1.13 and 3.39 ms, with the entire preview procedure finished in 1.16 and 3.41 ms. Hardware was an RTX 5090 running BF16 with PyTorch reference implementations for causal convolution and the gated delta rule. Computation and dispatch used real time. Desktop effects remained simulated.

~~~text
python -m openskydive.revision_memory.score_language_fast verify --out research/revision_evidence/language_fast
~~~

[Digests](revision_evidence/language_fast/verified.json) · [Message times](revision_evidence/language_fast/calls.csv) · [Branches](revision_evidence/language_fast/branches.csv.gz) · [Overlap checks](revision_evidence/language_fast/overlap.json)
