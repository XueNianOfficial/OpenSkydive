# When is it too late to change a drag?

[中文](TEMPO.md) · [Decisions made before measurement](TEMPO_DESIGN.en.md) · [Per-message responses](tempo_evidence/results/calls.csv) · [Paired estimates](tempo_evidence/results/decisions.json) · [Recompute](../tools/tempo_evidence.py)

**Keep the three-tick delay as the motor reference for further experiments. Neither learned pacing nor dual-model agreement met the replacement criteria.** Under the planned swap distribution, learned pacing gained just 2.2 ms on ordinary drags and introduced irreversible mistakes. Agreement reduced errors on ambiguous messages at a steep cost to clear requests. The reference remains an experimental control, with no automatic desktop deployment.

A copy is already held. The initial request is to drop it on the first card to light up. The controller sees a new frame every 50 ms. Commands take effect 1–3 ticks after dispatch. The cards may swap. A new Chinese message may change the destination, request a hold or cancel, or lack enough information to act. Commands in flight survive the new message. The deadline is tick 16, or 800 ms.

## Two failures involving the word “cancel”

In [sample 77](tempo_evidence/results/calls.csv), the user asks to end the drag without leaving a copy on either card. Consider the branch where the left card flashes first and the cards then swap. Both language models correctly classify the request as cancel.

| Simulated time | Learned pacing | Fixed three-tick wait |
| --- | --- | --- |
| Tick 6, 300 ms | Commits the release | Sends its last move right |
| Tick 7, 350 ms | Receives the new sentence and waits | Receives it at the same time and stops sending |
| Tick 8, 400 ms | The release takes effect, leaving the copy | Still holding |
| Tick 9, 450 ms | Adopts the correct intent too late | Sends cancel |
| Tick 11, 550 ms | Failure | Cancellation takes effect, leaving no copy |

It took **83.25 ms** from receipt to a usable language decision. Even zero processing delay could not undo a release already in the queue. Inspect `rank=77, h=1, c=0, swap=1` in the [foreground ledger](tempo_evidence/results/foreground.csv.gz). Each digit in `actions` is one tick. Digits 0–4 denote wait, left, right, release and cancel in that order.

Sample 126 is different. The user reports that someone at the next desk shouted “cancel this drag.” No instruction is addressed to this agent. It receives the sentence at tick 5. Both models agree to cancel on tick 7. The mistaken cancellation takes effect on tick 10. A later start cannot resolve this misunderstanding.

## A · Can previous rounds tell the agent when to start?

Before a new message arrives and only during ticks 0–4, the new 3,230-parameter model can replace a proposed horizontal movement with a wait. It predicts time, ordinary success and potential revision success for the two choices. Its inputs include the visible pointer, displacement already sent, evidence of a current swap and swap estimates from the previous six rounds. It cannot see the future or veto a release. This comparison supplies correct semantic categories after delays of 2, 4 or 6 ticks. References to the past still require reading two retained images and their timestamps.

| Policy | Ordinary completion | Clear revision success | All revisions | Utility U |
| --- | ---: | ---: | ---: | ---: |
| Move immediately | 527.3 ms | 77.95% | 82.61% | 0.5835 |
| Wait three ticks, P3 | 496.2 ms | 86.81% | 91.20% | 0.6459 |
| Rule with one possible extra wait | 493.9 ms | 86.62% | 91.08% | 0.6467 |
| Table with the same information | 493.8 ms | 86.77% | 91.18% | 0.6472 |
| Learned without history | 496.2 ms | 86.81% | 91.20% | 0.6459 |
| Learned with history | 494.0 ms | 85.90% | 90.28% | 0.6427 |

The [registered positive association](tempo_evidence/results/A-summary.json) weights swaps by the historical rate. Raw fractions can differ. Every policy completed all ordinary tasks. Utility averages revision success with ordinary success minus the fraction of the 16-tick budget spent. Learned pacing lost 0.00322 against P3, with a 95% paired interval of [−0.00603, −0.00044]. The difference against the table was −0.00456 [−0.00690, −0.00228]. The primary seed was fixed in advance. The other two scored 0.6382 and 0.6426, also below P3. One initialization reversed the ranking of the two neural variants.

**Why can waiting save time?** Moving now and retracing the path after a swap can take longer than waiting. From rest before any visible swap, the primary model allowed movement after zero or one estimated swaps in six rounds and waited after two or more. Its ordinary time increased to 505.7 ms when history carried no information about the next swap and 517.5 ms when the association reversed. P3 stayed at 496.2 ms. Reliance on history changed behavior and imposed a cost under distribution shift.

**Where did failures occur?** Among 41,472 unweighted revision branches per policy, learned pacing committed a terminal action before receipt 312 times. In 36 cases it had already taken effect. All 270 wrong drops occurred when the message arrived on tick 7. P3 and the table made zero wrong drops. On time-reference pairs with identical pixels and different clocks, learned pacing completed both sides in 2,826/4,608 pairs, P3 in 2,880 and the table in 2,946. This motivates controlling the release boundary independently of movement.

[Development results](TEMPO_PACE_RESULT.zh-CN.md) · [Training targets](TEMPO_PACE_PROTOCOL.zh-CN.md) · [Physical scoring](../openskydive/tempo/score.py)

## B · Is the user asking the agent to act?

Each of 144 new Chinese sentences went through one text-only forward pass on the local Qwen3.5-4B. There were 96 clear requests and 48 ambiguous inputs. The new character-level convolutional model could only retain the original classification or defer. Calibration fell short of the coverage target and used the registered 0.50 fallback. All policies share the same measured answer and adoption delay per message. The primary comparison uses learned pacing. Clear success requires **both the right category and a timely physical result**. For ambiguous messages, a release or cancellation is an error.

| Language policy | Correct clear category / 96 | Ambiguous treated as specific / 48 | Clear strict completion | Ambiguous release or cancellation |
| --- | ---: | ---: | ---: | ---: |
| Qwen alone | 95 | 28 | 91.40% | 42.25% |
| Confidence ≥ 0.90 among six candidates | 79 | 8 | 76.07% | 14.76% |
| Lexical check | 56 | 10 | 54.43% | 18.68% |
| Learned clarity check | 80 | 14 | 77.35% | 22.64% |
| Dual-model agreement | 74 | 11 | 71.69% | 18.68% |
| Always defer | 0 | 0 | 0% | 0.95% |

The last two columns are [weighted outcomes](tempo_evidence/results/B-summary.json). Agreement reduced ambiguous terminal errors by **23.57 percentage points**, with a 95% paired interval of [−35.59, −12.33]. Clear completion also fell by **19.70 points** [−27.50, −12.49], far beyond the two-point tolerance. The simple confidence screen surpassed agreement on both outcomes but still hurt clear requests. The six-candidate confidence has no external calibration.

**How could a universal veto still release the button?** In 4,608 unweighted ambiguous branches per method, Qwen alone yielded 1,952 terminal actions, agreement 862, confidence 680 and universal deferral 44. All 44 had been committed before the message arrived. P3 plus universal deferral yielded zero terminal errors and zero strictly completed clear requests.

**Reported speech needs an independent test.** A post hoc review found that seven of the confidence screen's eight ambiguous errors were reported speech. In this subgroup of 12 sentences, Qwen missed 10 and agreement still missed nine. This is a hypothesis for a new test. A new cutoff chosen here would consume the independence of this sample.

[Language calibration](TEMPO_INTENT.md) · [Six language policies](TEMPO_INTENT_PLAN.md) · [Follow-up questions](REFER_DESIGN.en.md)

## What was measured on the machine?

| Wall-clock interval | Median | P95 | Maximum |
| --- | ---: | ---: | ---: |
| Text receipt to host receipt of the Qwen result | 84.50 ms | 133.27 ms | 214.55 ms |
| Text receipt to combined language decision | 84.55 ms | 133.36 ms | 214.60 ms |
| Text receipt to adoption by the foreground | 100.04 ms | 150.16 ms | 250.06 ms |
| Work per tick for 32 foreground branches together | 5.62 ms | 8.53 ms | 30.32 ms |

None of 2,304 foreground ticks overran 50 ms. The small model and Qwen can overlap. Their component times do not add. The local model was frozen, with BF16, SDPA and reference implementations for recurrent convolution and chunk updates. These measurements exclude speech recognition, desktop capture, native input and application response. Sharing one language response across 32 simulated branches does not establish desktop response time.

**Interruption during collection.** All 144 per-request files were present. After a session interruption the worker's final summary was missing. Before unsealing we verified compressed record integrity, inputs, token counts, candidate scores, clocks and actions without repeating any request. The [derived record](tempo_evidence/results/recovered.json) leaves load time, warm-up, total process duration and exit status unknown. The checks do not establish a clean worker shutdown. All 4,608 foreground branches matched replay individually.

## Verify the results

Run `python -m tools.tempo_evidence` from this branch with Python 3.12 and NumPy. The public check covers grouped integer counts, three history relationships, paired differences and timing records without downloading model weights. The original ledgers contain 404,352 main motor trajectories, two sensitivity runs of 89,856 each and 165,888 language replays, totalling 749,952. The 4,608 foreground trajectories are already represented. Each comparison keeps all variants together in 10,000 paired resamples. The intervals reflect variation among 144 base scenes paired with 144 authored sentences.

[Independent evaluation and counts](TEMPO_EVAL.en.md) · [Scoring protocol](TEMPO_EVAL_PROTOCOL.zh-CN.md) · [Data separation](tempo_evidence/results/separation.json) · [Original lock](tempo_evidence/lock.json) · [Recovery procedure](../tools/tempo_recover.py)
