# Can the agent still find the card it circled?

[中文](REFER_DESIGN.md) · [Earlier decisions](TEMPO_DESIGN.en.md) · [Drawing layer and client](../docs/STATUS.en.md)

31 December 2026. The single-turn Tempo protocol was public but the evaluation outcomes were unknown when this extension was designed. The first language calibration failure had been observed. This study uses new scenes, new interactions and separate criteria. It leaves the previous cutoffs intact.

## Acting after a clarification

“Use the one from a moment ago” could describe either of two thumbnails. The assistant retains both candidates, draws a circle around one and a square around the other on a transparent layer. “The one you circled” comes back after someone else has moved the thumbnails. **The answer refers to the object shown earlier. The agent must find it again before acting.**

We start with two earlier candidates and their order already available from previous proposals. The clarification shows a snapshot of the candidates with a separate, model-visible layer. Drawing leaves the document untouched. No current coordinates, identifiers, disappearance labels or answers come from the judge. This study does not cover finding the initial proposals. It never controls a personal desktop.

| Inspiration | Question for this study |
| --- | --- |
| [Uncertain Pointer](https://arxiv.org/abs/2602.13433) considers highlighting multiple candidates before confirmation. | What if the original locations are stale when the reply arrives? |
| [VoCa](https://arxiv.org/abs/2610.04706) studies a shared canvas during conversation. | A self-drawn mark may ground the next sentence. It cannot establish that an edit took effect. |
| [SiamFC](https://arxiv.org/abs/1606.09549) matches reference and search images with a shared visual network. [OxUvA](https://arxiv.org/abs/1803.09502) evaluates target disappearance. | Can we keep two alternatives available and permit a decision that neither is verifiable? |
| [RegretBench](https://arxiv.org/abs/2607.21143) studies the cost of clarification as a sequential decision. | Can another question help resolve ambiguity without delaying an explicit hold or cancel? |

## Evidence to collect

**Isolate vision.** Supply correct meanings, vary what happens between the two observations and compare retained evidence with old coordinates, a strong pixel match, no history, no separate annotation layer and a forced selection. Both old coordinates and the best-looking match can mislead. When two worlds are indistinguishable from allowed observations, require abstention in both. Never reward guessing the hidden identifier.

**Then test the question.** Pair 96 independently authored exchanges with 96 sets of visual assets. Of these, 48 have clear initial instructions, 12 each for first, second, hold and cancel. The other 48 need clarification. Each exchange has a compatible potential reply that selects circle, square, hold, cancel or continued uncertainty. Balance how the candidates map to the two marks. Also flip the marks for the ambiguous group to see whether an identical reply changes the selected object.

* Measure the frozen local model separately for 96 initial sentences and 96 potential replies. The second pass sees the original sentence, standard question and reply. Record raw candidates, scores, time and version. A path may receive the reply only if it actually asked. Replay the measured latencies in the action simulation. These are scripted inputs.
* Budget two seconds from receipt of the initial sentence in ticks of 50 ms. Allow 600 ms after asking for the scripted reply in the primary comparison, with additional intervals of 200 and 1,200 ms. Both measured inference delays count. Record dispatch and effect separately. Commands in flight cannot be removed. Late completion fails.
* Ask at most once. The main comparison uses valid responses. Separately test supersession before receipt, supersession during inference, silence and an answer to another question. Validate both the session version and question identifier at receipt and at adoption. Without new authority the button must stay held. An outdated answer cannot authorize a new action.
* Compare universal deferral, proceeding on the first answer alone, always asking, and asking after an uncertain first answer. Use both the original classification and a second Chinese model's veto. Pair each selective questioning strategy with its own no-question counterpart. An unnecessary question after an explicit hold or cancel is a first-turn error even if the second turn recovers.

## Decisions

1. **Is the learned visual path worthwhile?** Among visible objects in the swap condition, compare correct, timely placement against a strong match using the same evidence. Prefer the learned path only if the lower endpoint of the paired 95% interval exceeds zero and mistaken releases do not increase when evidence is missing or ambiguous. Beating stale coordinates alone is insufficient.
2. **Is asking worthwhile?** With frozen learned vision and the original first classification, compare asking once on uncertainty against never asking. Among exchanges that need a question and have a clear eventual answer, require a positive lower interval endpoint for the difference in strict timely completion. For the 48 clear first requests, allow at most two percentage points of loss in the point estimate. The total number of mistaken drops or cancellations must not increase, and no stale reply can confer new terminal authority. Report dual-model checking and always asking separately.
3. **Keep all denominators.** Report first-turn understanding, questions asked, replies reached, their meanings, evidence sufficiency, final commands and physical effects. Retain missed and unnecessary questions, timeouts, stale replies, unresolved answers and mistaken identities. An unauthorized placement that happens to hit the target fails strict scoring. Whenever performance is conditional on solvable visible targets, report coverage and all-scene results as well.
4. **Resample whole asset groups.** Keep both command delays, all visual changes and paired policies together. Weight registered conditions equally within each group. Resample applicable groups with replacement 10,000 times using seed 31122027 and take the 2.5th and 97.5th percentiles. Replicates within a group do not create independent observations. These screening criteria confer no authority to operate real devices.

The project's existing public recordings or desktop patches may support a separate probe of the frozen locator. Score artificial changes on real images, naturally occurring changes and closed-loop execution separately. Do not treat unverified cross-frame identity as ground truth.
