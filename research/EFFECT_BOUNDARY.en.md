# effect01 · Can the verification image establish which click occurred?

[简体中文](EFFECT_BOUNDARY.md) · English · [Frozen protocol](EFFECT_BOUNDARY_PROTOCOL.en.md) · [Page study](READER_PAGE.en.md) · [Frame and model records](online/effect01.jsonl.gz) · [Statistics](online/effect01.json) · [Verification and replay](EFFECT_BOUNDARY_EVIDENCE.en.md) · [Visit evidence for two consecutive opens](VISIT_IDENTITY.en.md)

**Keep the current post-action checks and commit requirements.** Among 1384 historical navigation actions, 363 had a capture that started while the dispatch call was pending and matched the eventual verification image. All such captures returned after dispatch had completed. All carried an obsolete generation at publication. From entry into dispatch, 42 returned in under 30 ms and **0 were published within that deadline**.

The model has a separate limitation. In 24 opens the target was already active and ready. The actual before and after images differed in RGB, yet the two sets of visual values reaching Effect were bitwise identical. Repeating the before image also produced acceptance in every case. **Establishing which visit happened requires independent event evidence.**

This is a post hoc study of the previously used `rpage01–24`. The original actions took place in an isolated headless Edge page. The new work ran real CPU Reader and Effect inference offline on the original host. There were no new page actions, Qwen calls, training or online latency measurements. H was the full-image reference and P4 the four-stripe parallel arm. Both arms were re-evaluated on full images. Constructed inputs caused no dispatch. All online clocks come from the original records.

## A case to inspect

Wave 1, layout 416334, `s038`, task 2, query 1, action 2. The previous action had switched pages. C was active and ready. Both arms opened C at `(112,208)`. The original page recorded `window=C, event=C, outcome=applied`. The query visited C once. Times below are in ms with each arm's entry into open dispatch (`issue`) set to 0. B supplied the dispatch decision and V supplied the actual verification.

|Arm and batch|B|Dispatch return `sent`|Frame started during dispatch|Capture start → return|Matches|Original publication|Original read|
|---|---:|---:|---:|---|---|---:|---|
|H `rpage06`|57|16.4023|59|0.8905 → 13.0143|B|23.9583|None|
|H `rpage06`|57|16.4023|60|13.0321 → 31.1089|V|42.5372|None|
|P4 `rpage05`|54|22.5378|56|6.3233 → 23.5627|B|29.6768|None|

The observations carried generation 26. At publication the current generation was 27. H read frame 61 and P4 read frame 57, accepting at 53.4412 and 43.4150 ms respectively. Both frames published within the deadline still contained the old image. H frame 60 already matched V, but frame 61 had its own capture start, publication and read.

For this case, using the actual verification frame, the selected intermediate frames, repeated endpoints or reversed endpoints gave the same vector at Effect's input. The target button, active target and ready scores were approximately 0.999898, 0.999804 and 0.999822. The raw offline logits were `[6.58121395111084, -5.517807483673096, -4.3606719970703125]`, with acceptance probability `0.9999767541885376`. The original online record contains probabilities only. The page event and visit list establish that the action occurred.

## What was visible during dispatch?

Each arm had 528 queries: 364 direct opens and 164 page switches followed by an open, for 692 actions. Pairing used wave, layout, session, task, query and action position. Targets, actual clicks, page outcomes and the RGB of both endpoints agreed across each pair. B and V differed as full images for every action. X denotes a comparison frame, deduplicated by frame number within each action. “During” means `issue ≤ X.start < sent`. Every such image matched either B or V. Each had its own real Reader call and publication. None were cached, skipped, rejected by a read or consumed. Actions from repeated layouts and the same session are dependent.

|Arm and action|Actions|Frames during dispatch|B only|V only|Returned by sent|Published by sent|Current at publication|Offline acceptances: frames / actions|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H page|164|254|180|74|90|1|1|74 / 74|
|P4 page|164|205|162|43|41|1|1|43 / 43|
|H open|528|748|599|149|220|3|3|161 / 154|
|P4 open|528|600|503|97|72|7|7|109 / 109|
|Total|1384|1807|1444|363|423|12|12|387 / 380|

- Each action had 1 capture in flight at dispatch entry and another at return. These were always separate frames. Every frame crossing `issue` matched B. Of the 1384 crossing `sent`, 1021 matched B and 363 matched V. Each action had 1 or 2 frames starting during dispatch. Only 423 actions had one completed by return. The last frame in the full stream to return by `sent` always matched B.
- All 363 V matches crossed `sent`. Cumulatively intersecting return by `sent`, publication by `sent`, current generation at publication, genuine same-frame origin and actual verification read left 0, 0, 0, 0, 0. The last two counts depend on earlier conditions. All these frames eventually received their own real forward pass. All 12 frames current at publication matched B, were unread and yielded retry offline.
- All 1384 original verifications read the first frame with `start ≥ sent`. None waited for a later source. Waiting for that capture to start still has a measurable cost. These clocks cannot establish the instant the image changed, the browser sampled it or the display presented it.

Taking the union of selections by action and frame number, the 4575 B→X calls covered 1384 frames crossing `issue`, 1807 starting during dispatch and 1384 first frames after return. These three sets were disjoint here. Offline acceptance counts were 24, 387 and 1384 respectively, totaling 1795 acceptances, 2780 retries and 0 waits. The 387 accepted frames during dispatch included 363 matching V and 24 matching B. In 7 actions both kinds were accepted, leaving 380 actions. Across all B→X calls, 248 / 490 unique image combinations and 190 / 375 unique actual input vectors were accepted.

The following action pairs are counted as both, H only, P4 only, neither. Conditions are counted separately. Any qualifying frame within an action suffices.

|Condition|Page, 164 pairs|Open, 528 pairs|
|---|---|---|
|Frame during dispatch matches V|23 / 51 / 20 / 70|37 / 112 / 60 / 319|
|Frame during dispatch returned by sent|30 / 60 / 11 / 63|46 / 174 / 26 / 282|
|Frame during dispatch matches V and returns <30 ms from issue|0 / 2 / 4 / 158|1 / 4 / 30 / 493|
|Offline acceptance for a frame during dispatch|23 / 51 / 20 / 70|49 / 105 / 60 / 314|
|Original acceptance <30 ms from sent|22 / 17 / 66 / 59|93 / 87 / 189 / 159|

### Two sets of apparent early acceptances

This [post hoc check](../openskydive/effect_study/diagnostics.py) joins **historical Reader publication times** to the **offline Effect decision** on each X. It identifies records selected by the combination. There is no historical online timestamp for the offline decision.

1. Of 423 frames starting during dispatch and returned by `sent`, 7 received offline acceptance.
2. Applying a strict <30 ms publication deadline from `issue` to frames starting during dispatch selected 507 frames. All matched B and 7 received offline acceptance. These 7 were stale at publication and were never read. Of the 507, only 2 had a current generation, and both yielded retry.
3. The two sets of 7 shared 2 frames, for a union of 12. All involved opens with the target already active and ready. In the replay, select either filter and click the highlighted frame number to inspect the image and generations. This generated no new online acceptances or incorrect visits.

## Which inputs changed the decision?

For each action we evaluated the original B→V, each B→X, repeated before image B→B, repeated verification image V→V and reversed V→B. Target and action type stayed fixed. The endpoint results below are per arm and identical across arms. “Same action” requires localization on the constructed first image to give the original action type and coordinates. Every unaccepted input yielded retry; wait count was 0.

|Action|Input|Accepted / total|Accepted and same action|Unique image combinations: accepted / total|Unique actual vectors: accepted / total|
|---|---|---:|---:|---:|---:|
|Page|B→V|164 / 164|164|62 / 62|51 / 51|
|Page|B→B|0 / 164|0|0 / 62|0 / 51|
|Page|V→V|164 / 164|0|62 / 62|49 / 49|
|Page|V→B|0 / 164|0|0 / 62|0 / 51|
|Open|B→V|528 / 528|528|183 / 183|139 / 139|
|Open|B→B|12 / 528|12|3 / 183|3 / 137|
|Open|V→V|528 / 528|528|81 / 81|31 / 31|
|Open|V→B|12 / 528|12|3 / 183|3 / 139|

**Page.** V already contained the target button. With V repeated, Effect accepted the page postcondition, while localization selected open in every case. These 164 acceptances give no justification for another page switch.

**Open.** In 492 cases per arm another window had been active. Both B→B and V→B yielded retry. The 36 cases with the target already active fell into two groups:

- In 24 direct opens, B peaked at “saved”. B→B acceptance probabilities ranged from 0.00013918 to 0.00013963. All yielded retry. For instance, in `rpage01 / s035`, task 1, query 1, H was already active. The saved score on B was 0.999804 and the ready score on V was 0.999820. B→V acceptance probability was 0.999973.
- In 12 opens immediately following a page switch, B peaked at “ready”. The 6 visual values supplied by B and V were bitwise identical. All 4 fixed inputs were accepted, with probabilities from 0.99997652 to 0.99997675. These came from H in layout 416332 and C and D in 416334, just 3 distinct vectors. Route and state varied together across the two groups, so their individual effects cannot be isolated.

**Holding one endpoint fixed.** This table restricts each arm to the 164 page switches and 516 opens with different visual features at the endpoints. Probability differences are right minus left for acceptance. Medians are rounded. Each row reuses the same actions.

|Substitution|Page: verdict changes / median probability difference|Open: verdict changes / median probability difference|
|---|---|---|
|Hold V second, B→V to V→V|0 / +0.000011802|0 / +0.000004888|
|Hold B second, B→B to V→B|0 / −0.000006944|0 / −0.000269084|
|Hold B first, B→B to B→V|164 / +0.999936684|516 / +0.998839955|
|Hold V first, V→B to V→V|164 / +0.999955847|516 / +0.999113870|

With the second image fixed, replacing the first changed the logits and acceptance probability in every comparison. The final class always stayed the same. With the first fixed, replacing the second changed all retries in the table to acceptances. The first image still influenced the scores. This is consistent with the [training objective](../openskydive/relay/train.py): images were sampled independently, and the label depended on the second image's busy or refused state, target visibility, or the target being active and ready. These selected navigation inputs support no extrapolation to arbitrary images or saves.

### Did rounding hide changes in score?

As a post hoc check, we subtracted the larger of the wait and retry logits from the acceptance logit and measured how that margin changed when replacing the first image. Again, only actions with different visual features are included. Each arm gave the same results. No original acceptance probability rounded to 1, and no comparison holding the second image fixed had both acceptance probabilities equal to 1.

|Group per arm|Actions|B→V to V→V: increases / decreases / median change|B→B to V→B: increases / decreases / median change|
|---|---:|---|---|
|Page|164|152 / 12 / +0.247710|0 / 164 / −1.225655|
|Open, other window active|492|492 / 0 / +0.138099|0 / 492 / −0.271856|
|Open, target active|24|24 / 0 / +0.023731|24 / 0 / +0.469611|

### Where did the full-image change disappear?

Following an [independent review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110840582), we traced the 3 distinct image pairs for which repeating the before image yielded acceptance. In each pair, all 29 pooled scores were bitwise identical across B and V, and all 29 selected cells matched. Providing the classifier with the remaining pooled outputs would still give it no evidence of a change between the images.

Read-only comparison of the full grids on the original host showed that 1920 / 16200 FP32 values differed in each pair before pooling. These covered 64 spatial positions. Counting from 0, all were in rows 14–17. None intersected the selected cells for any class. Maximum absolute differences for targets H, C and D were 0.336776, 0.333799 and 0.199944 respectively. These are differences between endpoints of an action. Recomputations on the same image still agreed exactly. A grid difference alone cannot identify which action took effect.

We also compared original RGB separately for `y < 496` and `y ≥ 496`. The upper region covers the launcher and window. The lower region includes the [independently changing activity bar](../openskydive/relay/desk.py). In each arm, precisely these 12 opens differed only in the lower region. Both regions changed for the other 680 actions. This was a pixel comparison only. All model inputs used full images.

The 191 distinct RGB images had 191 grids but only 131 distinct representations after pooling all scores and cells. There were 103, 6, 12 and 10 representations corresponding to 1, 2, 3 and 4 different images respectively. We separately checked the [broader count](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110869064) against the [original page archive](online/reader-page.jsonl.gz): 11647 real forward passes, 328 distinct RGB images, 328 grids and 250 pooled representations, with counts 205, 23, 11 and 11. The larger set contains the images studied here. The denominators cannot be added.

## Historical online clocks

Cells show P50 / P95 in ms and the count strictly <30 ms in parentheses. `q.start` follows query submission. `issue` is entry into the action's dispatch and `sent` its return, including processing and drawing by the test environment. Each duration is an integer nanosecond difference in the same session.

|Interval|H page, 164|P4 page, 164|H open, 528|P4 open, 528|
|---|---|---|---|---|
|Query → acceptance|88.594 / 134.156 (0)|78.854 / 125.143 (0)|94.290 / 176.191 (0)|88.428 / 169.735 (0)|
|issue → sent|19.518 / 29.668 (156)|20.766 / 32.001 (152)|18.686 / 30.709 (493)|18.753 / 32.833 (490)|
|issue → V start|27.920 / 42.442 (84)|24.299 / 48.434 (117)|24.638 / 42.570 (340)|24.188 / 47.126 (434)|
|issue → V return|43.251 / 59.808 (0)|41.932 / 66.504 (0)|41.654 / 60.561 (7)|41.780 / 65.061 (0)|
|issue → V publication|54.642 / 71.731 (0)|48.050 / 73.283 (0)|53.102 / 72.151 (0)|47.877 / 72.110 (0)|
|issue → V read|54.664 / 71.758 (0)|48.073 / 73.321 (0)|53.128 / 72.180 (0)|47.900 / 72.150 (0)|
|issue → acceptance|54.890 / 71.987 (0)|48.250 / 73.615 (0)|53.371 / 72.444 (0)|48.087 / 72.460 (0)|
|sent → acceptance|36.658 / 47.402 (39)|29.243 / 46.659 (88)|33.441 / 44.977 (180)|29.451 / 40.583 (282)|

From `sent`, P4 had a median verification time under 30 ms. Including dispatch, neither arm met the deadline even once. The median paired P4−H difference from dispatch entry to acceptance was −3.93755 ms for page and −2.4271 ms for open. For opens alone, H / P4 medians in ms were 6.2091 / 6.51725 waiting from `sent` for V to start, 14.59045 / 16.97185 for capture, 10.56925 / 5.5678 for Reader and 0.20415 / 0.17715 for Effect. We checked the sum of all 12 stages for each action. Quantiles cannot be added.

## Verification scope and decision

The [protocol](https://github.com/XueNianOfficial/OpenSkydive/commit/5a54b7139b1040dbc260a335b5c86df9783265e0) and [code](https://github.com/XueNianOfficial/OpenSkydive/commit/cd864d2644e002f13ba07ced5308934e8693d61b) were frozen in that order. On 2026-12-27 UTC, [75 synthetic tests and the input check](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110436027) passed. The [formal offline run](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110498682) started once, ran from 03:08:38 to 03:09:57, exited with status 0 and [released the slot](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110530743). CUDA stayed uninitialized.

- There were 191 RGB images and 191 FP32 grids. All 764 original image copies and 764 grid files were checked. Grids from 8135 matching historical forward passes agreed byte for byte, as did the values of 235915 scores and cells and 97620 localization results. The maximum score difference in independent FP64 pooling was `5.66992107264852e-07` with no cell or threshold changes.
- All 1384 B→V calls reproduced the original probabilities. Adding 4575 B→X calls and 3 constructed pairings of 1384 calls each gave 10111 calls and 877 distinct combinations of image digests, target and kind. Comparing the 15 FP32 inputs bitwise gave 639 distinct vectors. Independent layer-by-layer FP64 evaluation yielded maximum differences of `2.539992810746128e-06` for logits and `1.1434025737333542e-07` for probabilities, with 0 verdict or threshold changes.
- The [review of the candidate copy](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110926458) included 54 archive tests. An independent reconstruction joined events, frames, sources and visits from the original page archive and checked 21 groups covering 609 timing distributions. Recomputing probabilities from the offline logits with Decimal gave a maximum difference of `1.1436036950751571e-07`. That check isolates softmax. The FP64 calculation above also recomputes the linear layers and activations.
- [Final archiving](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8111073356) included a read-only replay with the original weights, with no additional scored samples. The public archive, report and local ZIP matched the reviewed copy byte for byte. Offline Edge 159.0.4402.78 checked the extracted final ZIP across 191 images, 692 paired panels, 15378 clock positions and 4844 frame selections, including both languages, the example button and a 375 px layout. The [audit guide](EFFECT_BOUNDARY_EVIDENCE.en.md) provides digests, standard library examples and replay instructions.
- [Supervised archiving and regression](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8111253458) ran from 03:46:03 to 03:52:31. All 10 jobs exited with status 0. With CUDA hidden, 3646 repository tests passed, including the 75 boundary tests and 54 archive tests for this study. The 2 skips were a session isolation test requiring a trained GPU fixture and the opt-in Qwen CUDA integration test.

Keep H as the preferred research reference. Retain default scheduling, verification source, generation, actual consumption, request version and commit checks. The next isolated study should record action identities and applied events together, testing whether one visit, repeated visits and no visit can be distinguished when the visual outcome is identical. Saves remain subject to Receipt and duplicate suppression. This study cannot estimate real-world false acceptance rates or justify earlier publication or commit.
