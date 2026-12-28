# Relay · Closed-loop comparison of same-frame inference

[简体中文](CHECK_FORWARD_RUN.md) · English · [Protocol](CHECK_FORWARD_PROTOCOL.en.md) · [Scoring](CHECK_FORWARD_SCORE.en.md) · [Implementation and preflight](CHECK_FORWARD_IMPLEMENTATION.en.md) · [Analysis code and evidence scope](force01/README.md)

**Collection stopped with 0/12 complete session pairs.** Only the first F session, `P01F`, was sealed. The offline audit verified its 20 positions and established that the other 460 never started. All 480 scheduled positions remain in `force01`. With no C session, the effect on correct completion, additional computation and the strict 30 ms metrics cannot be estimated. The series is ineligible for a recommendation. The default path is unchanged.

**The available evidence tells us what the forced forwards saw.** The 5 affected save requests triggered 37 forced forwards. The marked check consumed the result each time. The images and model inputs matched their respective prior sources, producing 37 more `wait` decisions. All 8 recorded save acceptances came from ordinary forwards. The question of timely completion still requires a control.

## What happened during collection

The collector ran once after [confirmation within the window](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142467999). Times are UTC on 2026-12-28, with separate host and GitHub clocks. The session receipt interval includes supervision overhead and cannot measure task latency.

|Time|Event|Evidence|
|---|---|---|
|07:10:20 (GitHub)|Confirmation|The predecessor had exited. The proposal, approval and confirmation texts and timestamps were checked online.|
|07:10:49.064973 (host)|Outer worker resumed|Single collection under the frozen set of 11 scripts.|
|07:11:26.579590–07:11:43.134899 (host)|`P01F` receipt|Root exit 0. Two CPU endpoint samples. The inner Job closed with 13 cumulative processes, 0 active and 0 forcibly terminated.|
|07:11:43.268608 (host)|Raw exit|`complete=false`. 1 intent, 1 session directory and two chain entries: the manifest and the first receipt.|
|07:11:43.672173–07:11:44.004880 (host)|Outer root exit 1 to supervisor seal|Job closed at 07:11:43.700191. Supervision and input checks passed. The work failed and the supervisor returned 1.|
|07:12:27 (GitHub)|[Early release](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142516210)|The first interruption stands. No retry or backfill.|

The outer Job took 409 samples. The largest observed active count was 15. The final two samples each recorded 43 cumulative processes, 0 active and 0 forcibly terminated, with empty rosters. Both Jobs drained without forced cleanup. The monitor stopped its own query subprocess during normal teardown. The outer worker logged 10 permitted process creation commands and 0 denials. These commands do not enumerate every descendant.

### Three distinct failures

1. **Admission lost.** The [collection loop](../openskydive/check_forward/supervise.py#L319-L361) waits for joint admission only at the beginning of the series. The second launch check recorded the number of visible samples, then raised `ValueError: lost continuous cold admission` before a second launch intent was registered.
2. **Missing end check.** The outer worker's `finally` block recorded the return timestamp and raw exit digest. The exception skipped the subsequent `final_interpreter` check. All initial interpreter predicates passed. Their final values are unknown.
3. **Exit summary failed.** The summarizer looked up the missing field and raised `KeyError: 'final_interpreter'` after collection had stopped. Both exceptions and the missing field were preserved. No retrospective sign-off was added.

### What the admission failure can explain

The [original rule](../openskydive/visit_study/admission.py#L22-L54) measures the continuous qualifying interval ending at the last row received by the check. Utilization, free memory or health can reset it. A gap over 3 seconds also excludes the first row after the gap. Time between the latest row and the check does not extend the interval. Activity during the previous session can fall within the lookback. The exception alone cannot identify the reset row, CPU overload or a responsible process.

**Artificial examples: 20/20 passed.** These use only the standard library and hand-written times and flags. In one example, rows arrive every 250 ms. The first launch qualifies at 30 seconds, one utilization reading exceeds the limit at 36 seconds, and the next check sees rows through 45.75 seconds. The qualifying interval restarts at 36.25 seconds and spans only 9.5 seconds. A free-memory violation alone on the same row gives the same duration. These are synthetic inputs. The measurements below come from the [separately authorized audit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142684801).

The [audit rules](../openskydive/check_forward/chain.py#L167-L227) allow one terminal failed launch check without a subsequent intent. Establishing that the other 460 positions never started requires consistent integrity checks, directories, intents, seals and the full monitor record. If only the prefix through the first exit can be verified, the tail stays unknown. Verification of all 20 first-session positions could not establish the outcome of the other arm.

### Measurements: why the second check failed

The original audit accepted the entire monitor record. Counting backwards from the last visible row at each check agreed with the original forward scan in `tail`. The first launch had **30.8526889 seconds** of continuous qualifying observations. The second check had **5.0849989 seconds**, short of the required 30 seconds. Of the 82 new rows between launch checks, 6 exceeded 15% whole-board utilization. All fell in the 30 seconds ending at the last row visible to the second check. Free memory, health and gaps caused no resets.

|Phase when the host received the row|New rows|Rows over the limit|
|---|---:|---:|
|Resume to T0|23|1|
|Fixed 10 seconds|49|5|
|End of the fixed interval to root exit|9|0|
|After the exit check through the second launch check|1|0|
|Total|82|6|

The host received the first violation 0.6959281 seconds before T0 and the last 6.6112992 seconds after T0. The last violation was 5.3274291 seconds before the second check. The qualifying span starts at the first good row after that violation and ends at the last visible row. The remaining 39.4326 ms to the check do not count. Just 92.1992 ms separated the previous exit check and the next launch check. The 30 seconds ending at the last row overlapped the previous session from resume to root exit by 16.5412393 seconds, including the entire fixed 10 seconds.

This explains how rows received during one session affected the next launch. Host receipt timestamps cannot locate the device's sampling interval or identify the process responsible for the load. The [proposed waiting rule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143475573) remains under discussion. These data cannot establish how many sessions such a rule would have admitted.

## Fixed conditions

- Both arms continuously capture an owned headless Edge page with full-frame H, `paced`, `latest_only=False`, the same pixel gate, publication rules and memory verification. C keeps the original cache decision. F replaces one would-be reuse with one real forward only if the marked capture, read call, command version and publication generation still meet the original conditions. Later images can diverge between the two closed loops.
- The [schedule](CHECK_FORWARD_PLAN.json) covers 6 previously used layouts, 2 waves and 12 pairs of isolated sessions. Wave one follows layouts 0–5. Wave two reverses both the layout order and the order within each pair. After 3 initialization events, each session has 10 one-second slots with two independent releases each. The first request is due at 160 ms and the second at 172, 340, 380 or 560 ms. The slot closes at 960 ms. The sender never waits for the earlier request to finish. Each arm includes 96 saves and 144 navigation requests, with 72 planned routes each for same-page and cross-page navigation. These layouts do not constitute a new blind evaluation.
- Use both actual enqueue and scheduled release as origins. Service budgets are 320 ms for D and X, 180 ms for K, 250 ms for U and 160 ms for other navigation requests. Report correct completion, timely correct completion, first dispatch strictly under 30 ms with eventual correctness, and correct completion strictly under 30 ms separately. The first dispatch can be a page flip. Opening, check acceptance, actual mutation, memory commit and completion have distinct endpoints. Fixed commands provide no estimate of language generation time.
- The [handoff rules](CHECK_FORWARD_BOUNDARIES.en.md) drain pending writes before transferring control. A revision, the end of the previous operation, its effects and the replacement dispatch can occur at different times. Withdrawals earn no completion credit. Missing arrivals, unstarted positions, untriggered cases, failures and unknowns stay in the denominator. Unresolved authority for a delivery or mutation retains its uncertainty and the original veto.

## Collection limits

The [proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8141132678) and [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8141258305) cover one exclusive collection and termination review from 07:10 to 07:36 UTC on 2026-12-28. The outer worker has a 1,380-second limit. The collector reserves 1,320 seconds: up to 180 seconds for cold admission, 45 per session and 60 for closure. The first infrastructure error stops the series. Keep the schedule without retries or backfill.

Admission requires 30 continuous seconds of board utilization at most 15% with at least 20,480 MiB free, and each of the last 15 valid host CPU intervals at most 35% busy. Recheck the board before each launch. Host measurements are for load and admission only. Models run on CPU with CUDA hidden from workers. Edge 159.0.4402.78 starts without explicitly disabling hardware acceleration. Page requests are blocked. All content comes from the owned Relay page. No personal desktop, native application or audio input is involved.

Each session starts in its own Windows Job with separate CPU accounting for the fixed 10 seconds and the entire lifetime. Natural exit requires observed quiescence before the handle closes. The outer Job tracks its own root, membership samples and exit. A sampled roster cannot identify every process between observations. Images, FP32 grids, original logs, process identities, host telemetry and local replays stay on the host.

## Interpreting the evidence

1. Collection checks seals and termination only. Having a record does not establish task validity. Preserve the original failed independent preflight review separately from the [later path diagnostic](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140971101).
2. The separately authorized audit reconciled trusted inputs, effects, frame provenance, model outputs and commits under the [event requirements](CHECK_FORWARD_LEDGER.en.md) and independently recounted scores. A subsequent local check reconstructed the same report using only the public fields and integer nanoseconds relative to T0. Verified early sessions alone cannot establish complete supervision.
3. The [supplemental plan fixed before collection](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142277206) links prior sources, capture phases, consuming calls, raw decisions and commits by forced frame, request and session pair. Separate gross forced calls from the net change in Reader work. Same-input comparisons require computations actually performed on matching inputs in both arms. Conditional subsets cannot identify the causal effect of a single intervention. Artificial checks, supplemental analysis, replay and publication each require separate authorization.

## How to verify an interrupted series

The [audit proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142650896) covers the sealed evidence, 13 isolated copies and the original audit. Under the [thread agreement](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142727223), Torch, OMP, MKL, OpenBLAS, NumExpr and BLIS are each set to 1. OpenCV retains its collection setting of 32. These settings cannot establish actual parallelism. Offline verification may overlap another group's untimed training. Its elapsed time is excluded from online statistics.

1. [Check the seals first](../openskydive/check_forward/chain.py#L345-L385). Reconcile intents, directories, receipts, visible monitor prefixes and time bounds. Separate verified positions, known non-launches and unresolved evidence. `not_launched` means that the position had no opportunity to execute. It supplies no workload measurement. `missing_session` cannot rule out side effects.
2. [Check each session](../openskydive/check_forward/audit.py#L37-L84). The checks proceed through request clocks, frames, page events, policy decisions, numerical results, outcomes and a separate recount. Preserve the original failure stage. Keep recoverable events at their own positions without treating a partial session as verified. Series `supervision` and the natural exit of an individual Job are assessed separately.
3. [Local numerical verification](../openskydive/check_forward/numerics.py#L173-L355) requires byte identity for JPEG-decoded RGB, painted images, gray inputs and every full FP32 Reader grid. Independently recompute pooling and cells from the same grid in FP64, the Effect layers and probabilities, and the Receipt sigmoid. Absolute error limits are `1e-4` for logits and `1e-5 + 1e-5 × abs(reference)` for scores and probabilities. Check cells, thresholds and decisions separately. Replay Delta in event order, retaining the candidate state only when `advance` is true. Recheck the gate and evidence visible to the consumer. The FP64 checks do not independently implement the full network from pixels to grids.
4. [Independent counting](../openskydive/check_forward/recount.py#L79-L145) expands layouts, order, targets and deadlines again and checks completions and first dispatch in integer nanoseconds. Scheduled score differences remain arithmetically defined. Missing measurements in one arm preclude the corresponding paired time difference, net forward count and workload ratio.

## Formal audit results

`audit01` ran once after the [preceding experiment exited](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143161356) and [confirmation within the window](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143430159). On 2026-12-28 UTC the worker resumed at 07:53:21.813125, the root exited 0 at 07:53:45.535914, the Job closed at 07:53:45.568470, and the supervisor sealed the result at 07:53:45.872817. The supervisor exited 0. Across 179 samples the peak observed membership was 4. The last two samples each recorded `43/0/0`. The Job drained naturally without forced cleanup. Interpreter checks agreed at both ends. CUDA remained uninitialized. The outer receipt passed verification and the [window was released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143458679) at 07:54:08. The original collection failure stands.

### One verified session and scores over the entire schedule

The original count and independent recount covered all 240 pairs of request positions. All 240 positions in C were unlaunched. F had 20 verified positions and 220 unlaunched positions. Launch status was unknown for 0 positions. The table gives the [prespecified credits](../openskydive/check_forward/outcome.py#L164-L190). The separate `P01F` column shows the sole contributor to the F totals. C had no opportunity to earn credit.

|Metric|C: 240 scheduled|F: 240 scheduled|Of which: 20 in `P01F`|
|---|---:|---:|---:|
|Correct completion `Y`|0|17|17|
|Timely correct completion from actual enqueue `T_a`|0|4|4|
|Timely correct completion from scheduled release `T_d`|0|4|4|
|First dispatch `<30 ms` from actual enqueue with eventual correctness|0|0|0|
|First dispatch `<30 ms` from scheduled release with eventual correctness|0|0|0|

Each clock yielded 4 timely completions. The analysis below checks the request numbers separately. The 3 uncredited positions need not all be erroneous actions. `first30` requires eventual correctness and cannot describe the timing of all dispatches. Neither arm reached ranks 120 and 228 needed for full-schedule completion P50 and P95. The [series criteria](../openskydive/check_forward/paired.py#L284-L324) for completeness, supervision, costs, exposure and safety require complete evidence. Failing these criteria alone does not establish harm, initialization errors or additional computation.

### Replaying the actual CPU models

The audit checked 53 paints, 584 captures and 410 pixel gate decisions. The counts below cover local verification of recorded model calls. The 222 Reader calls include all real forwards. The forced subset is reported separately below. The pixel gate and the memory gate are counted separately.

|Model|Calls|Checks against the original record|Maximum absolute difference in the independent FP64 checks|
|---|---:|---|---|
|Reader|222|Every full FP32 grid matched byte for byte. Scores and cells agreed.|Pooling `3.705147403332276e-07`|
|Effect|75|Inputs, logits, probabilities and original decisions agreed.|Logits `2.8416678325982048e-06`; probabilities `9.825074487324059e-08`|
|Receipt|8|Gray inputs, logits, probabilities and recorded decisions agreed.|Mismatch probability `4.687309481526958e-11`|
|Memory gate|6|Logits agreed on the recorded inputs.|No independent FP64 implementation|
|Delta|36|State advanced as recorded. Logits and proposals agreed.|No independent FP64 implementation|

Every reported error was within its prespecified tolerance. Replaying the models establishes agreement with the record. Page targets require separate checks. Call counts alone do not establish valid publication, actual consumption, verification acceptance or successful commit.

## Can the public fields reproduce the report?

**Yes. The local `release01` check passed.** The [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143576348), [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143667300), [preceding exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145156649) and [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145168505) were verified. The [original projection and built-in check](../openskydive/check_forward/release.py#L178-L354) ran once. The report reconstructed from public fields matched the canonical bytes of the original audit report. The schedule retains 24 sessions and 480 positions, with 20 verified, 460 unlaunched and 0/12 complete session pairs. The interrupted collection and series veto stand.

1. Verify the collection and audit exits, intents, session chain and monitor integrity. Select fields from the allowlist and express events in signed integer nanoseconds relative to T0. [Recover sessions](../openskydive/check_forward/rebuild.py) from these fields, recalculate outcomes, costs, paired statistics and all gates, and compare with the report digest sealed at audit.
2. Write `evidence.json.gz` and a separate `receipt.json`. Built-in `inspect` checks directory membership, the externally supplied receipt digest, compressed and expanded bytes, structure and privacy constraints. It then recounts from the decompressed sessions. The archive contains 238,666 compressed bytes and expands to 2,313,420 bytes. Both files stayed local. Images, full grids, process identities, host readings and private paths are excluded.
3. Host UTC: resumed at 09:05:56.183555, root exited at 09:06:16.009646, Job closed at 09:06:16.040040, seal completed at 09:06:16.319769 and the outer check passed at 09:06:22.634706, followed by [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145196776). Worker and supervisor both exited 0. The supervisor took 152 samples with final counts `43/0/0` and natural drain. Admission checks imported Torch; CUDA remained uninitialized. There was no weight loading, inference, capture, browser or upload.

This establishes that the selected fields suffice to reconstruct the scoring for this batch. Evidence for the original inputs still depends on the preceding private audit. Recounting cannot recover a missing control or an unobserved alternative trajectory.

## Prior confirmation and use of a new result

The [supplemental review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142314644) distinguishes the following events. One save can produce several `wait` decisions. Each forced forward has its own entry and marked read call. A request counts once in the main comparison.

|Question|Evidence|Interpretation|
|---|---|---|
|Was anything already confirmed at entry?|For the same request, compare the first acceptance of any action, acceptance of the final action and successful commit to this entry. Require strictly earlier timestamps.|An earlier acceptance may cover a page flip alone. Final action acceptance still requires authority and commit checks.|
|Who used the new computation?|Trace the new source to its actual recipient and delivered frame. Separate the marked call, a later call, published but unread, and unpublished.|The marked call can receive a later frame that reuses the source. Validity and a strict same-frame read are distinct.|
|Did the model change its decision?|Require the preceding `wait` to have consumed the prior source and the current model to have used the new source. Compare actual Effect inputs, raw decisions, Receipt and recorded checks separately.|The comparison describes observed changes only. A skipped computation has no output to compare.|
|Did this save earn credit?|Reconcile trusted Enter delivery, the entire write, valid acceptance, revalidation, commit, return and both deadlines.|Acceptance alone cannot establish a correct save, a successful commit or timely completion.|
|Did the policy deliver a net gain?|Match the scheduled positions across arms, including changes in both directions and unexposed requests. Count every Reader call in each session pair.|Use the full criteria to decide whether to expand the study. One forced forward need not add one to the net count.|

### Artificial checks: counting when a comparison arm is missing

`fixtures01` ran once after [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143060982). [All 40/40 passed and the window was released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143080717): 28 covered frame sources, calls and commits; 12 covered the tables. The planned, started and successful test names matched in order. Failures, errors, skips and unexpected successes were all 0. The supervisor took 8 samples with at most 1 member. The final two samples each recorded `1/0/0`. The Job drained naturally. The worker and supervisor both exited 0.

For example, a request that triggers multiple forced forwards counts once by request and separately for each forward. A forced forward in the only observed arm gives no estimate of net work. Other checks covered strict deadlines, unpublished frames, use by a different call, cleanup and operations drained after timeout. All inputs were `artificial_fixture`. The checks accessed no sessions, images, models or scores. They verify table logic and cannot establish what happened in `P01F`. The 20 admission examples are counted separately.

## Observations: why did the checks keep waiting after reading the results?

`describe01` ran once under the [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145285585), [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145347996), [preceding exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145482821) and [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145833307). The original `inspect` rechecked the verified projection against the receipts. Five bilingual tables stayed local: outcomes, timing and revisions, paired requests, forced forwards, and work and verification. They retain all 240 pairs and 480 positions. The measurements below use the original online timestamps of the only verified session. This analysis ran no models.

### Tracing each source

|Request and type|Forced frame numbers|Count|Valid same-frame reads|Cleanup reads|Request outcome|
|---|---|---:|---:|---:|---|
|0 D|64–71|8|8|0|Correct, over budget|
|4 D|168–176|9|9|0|Correct, over budget|
|10 D|331–339|9|9|0|Correct, over budget|
|12 X|385–386|2|1|1|In-flight write, authority lost|
|14 D|440–448|9|9|0|Correct, over budget|

All 37 followed a `wait` on the same action. At entry the counts for prior acceptance of any action, final acceptance and commit on the same request were all 0. Each prior source matched the actual preceding read. The marked call consumed every new source. None went unpublished, unread or to a different call. There were 36 valid, strict same-frame reads. Call 74 consumed frame 386 during cleanup. All entered Reader before the authority cutoff; 1 finished outside it and 1 was published outside it. Work crossing a cutoff does not establish a late delivery.

Across 37/37 comparisons, the RGB digest, grid digest, 29 FP32 scores and selected cells matched the preceding source. With the same target, action and pre-action image, successive Effect calls had identical 15 FP32 inputs, 3 logits and probability vectors. Both raw and recorded decisions remained `wait`. The number of forced sources directly linked to acceptance, commit or completion credit was 0. The calls repeat within requests and cannot be counted as 37 independent tasks.

Of these captures, 28 fell entirely within the action's acknowledged `busy` interval, 5 crossed a paint boundary, 4 fell within painting and 0 fell entirely within the acknowledged `saved` interval. Captures crossing a boundary or taken during painting also matched their respective prior sources. For example, frames 69 → 70 → 71 moved from busy to crossing to painting, yet the model kept waiting. The paint intervals use host acknowledgments and cannot locate internal browser sampling.

|Interval involving a forced forward|Observed / missing|P50 / P95 (ms)|
|---|---:|---:|
|Entry to Reader start|37 / 0|1.7329 / 4.37264|
|Reader forward|37 / 0|10.3085 / 11.20048|
|Entry to publication|37 / 0|12.4807 / 15.8478|
|Publication to marked call return|37 / 0|0.0521 / 0.17458|
|Read return to Effect return|37 / 0|0.3933 / 0.6945|
|Effect return to recorded decision|37 / 0|0.0041 / 0.00748|
|Prior wait to read return|37 / 0|17.7982 / 22.7477|
|Prior wait to valid read|36 / 1|17.79025 / 22.837625|

The fixed 10 seconds contained 216 real Reader calls including 37 forced calls. The lifetime count was 222, with 0 forced calls outside the window. D accounted for 35 forced calls and X for 2. The session also recorded 9 read rejections. Work was counted in 21 segments by model entry. Net work is missing for all 12 pairs. Gross forced calls cannot estimate the net increase. These durations cannot be deducted as time savings.

### Acceptance and commit by request

All 8 saves had trusted, authorized delivery and a full write. There were 58 verification reads and 58 Effect calls for saves, with 47 valid, strict same-frame reads. All 8 recorded acceptances used ordinary forwards: 5 sources fell within `saved` and 3 crossed a boundary. The former included 2 cleanup reads. Only 3 positions met all conditions for a full write, valid read, full `saved` interval and Reader recognition. Receipt changed 0 acceptances into retries.

- The 4 D and 2 K requests retained authority at acceptance but exceeded their service deadlines. All 6 passed through the memory gate, candidate generation and commit and were eventually correct.
- The 2 X requests (2, 12) were revised after legal delivery. The original writes remained attributed to X as `in_flight`. Acceptance came after loss of authority, and neither committed. Both successor U requests (3, 13) completed correctly over budget.
- O (16) was withdrawn and received no credit. Its successor V (17) was correct over budget. Checking both clocks by request number identified the same timely completions: R (1, 9, 15) and A (6). B (7) and the other R requests (5, 11, 19) completed correctly over budget.

### Request latency by stage

Each row retains all 240 scheduled F positions. All 240 C observations are missing. `a` starts at actual enqueue, `d` at scheduled release. Quantiles interpolate only observed values, retaining overruns. In-budget counts require both authority and the service deadline. Strict `<30 ms` counts are a further subset. The observed, missing and in-budget counts happened to agree across clocks for each row. Only the correct completion row directly requires completion credit.

|Stage|Observed / missing|In budget|Strict `<30 ms` a / d|a P50 / P95 (ms)|d P50 / P95 (ms)|
|---|---:|---:|---:|---:|---:|
|Work begins|20 / 220|20|18 / 18|0.2007 / 158.467095|0.61385 / 158.692245|
|First candidate capture returns|20 / 220|19|7 / 7|32.3016 / 178.59977|32.59945 / 178.82492|
|First real publication|20 / 220|19|1 / 1|44.0036 / 190.06038|44.201 / 190.28553|
|First valid read|19 / 221|19|1 / 1|44.109 / 192.24921|44.4013 / 192.49311|
|Proposal|19 / 221|19|1 / 0|44.8092 / 193.03224|45.0921 / 193.27614|
|First dispatch|19 / 221|19|0 / 0|45.3446 / 193.13081|45.438 / 193.37471|
|First dispatch returns|19 / 221|18|0 / 0|138.2569 / 223.60529|138.8534 / 223.84919|
|Open dispatched|11 / 229|10|0 / 0|111.402 / 246.44125|111.6371 / 246.83515|
|Open returns|11 / 229|8|0 / 0|149.0557 / 277.51975|149.2908 / 277.91365|
|Page effect returns|19 / 221|10|0 / 0|162.1498 / 349.29801|162.8658 / 349.40748|
|Recorded final action acceptance|19 / 221|4|0 / 0|201.3551 / 379.4964|201.5944 / 379.97123|
|Acceptance under authority|17 / 223|4|0 / 0|201.2576 / 379.759|201.4519 / 380.18816|
|Correct completion|17 / 223|4|0 / 0|201.2799 / 387.04004|201.4742 / 387.4692|

Among the 96 scheduled F saves, from actual enqueue, 8 had observable `saved` paint acknowledgments with P50 / P95 of 334.3829 / 349.373735 ms and 2 within budget. Raw Effect acceptance was observed for 8, at 371.44605 / 377.26469 ms, with 1 within budget. Recorded acceptance was observed for 8, at 376.21055 / 380.9407 ms, with 0 within budget. Memory commit was observed for 6 at 376.60805 / 389.8602 ms and correct completion for 6 at 376.63535 / 389.888325 ms. Populations and intervals differ. Subtracting quantiles cannot isolate time spent at a bottleneck.

**Research implication.** The forced forwards delivered results to their marked calls, but the repeated inputs had not changed. Keep continuous observation and preemption. Separately test when new visual evidence becomes available and whether authority survives until verification and commit. The first dispatch faces an earlier constraint: from actual enqueue only 1 first real publication met the strict 30 ms target, and 0 first dispatches did. Forcing occurs during verification after dispatch and cannot directly advance the first dispatch of that same request. In-flight work may affect successors. Measuring that effect requires paired observations.

Host UTC: resumed at 09:31:45.216045, root exited at 09:31:46.556327, Job closed at 09:31:46.586271, seal completed at 09:31:46.896279 and outer review passed at 09:31:53.249266 before [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145853730). Worker and supervisor both exited 0. There were 14 samples, with `1/0/0` in the final two and natural drain. The analysis accessed no original sessions, images, models or host telemetry, launched no browser and uploaded no tables.

## Local replays preserve the interruption and unstarted sessions

`replay01` ran once under the [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145421433) and [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145498168), after checking the analysis exit, [schedule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145678157) and [confirmation within the window](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8146038011). The fields-only replay passed before the private image replay was built. Both preserve the event timestamps, all 24 scheduled sessions, 480 positions and the veto on the series. Only the 20 positions in `P01F` have an audited timeline. The other 460 never started. Scores with a missing arm cannot support a policy comparison.

|Local version|HTML|Page PNGs|Grayscale PNGs|ZIP members|ZIP bytes|
|---|---:|---:|---:|---:|---:|
|Fields only|1|0|0|1|272,448|
|Private images|1|97|8|106|10,783,705|

Both embed the same verified projection. It references 584 RGB captures, 53 paint PNGs and 8 Receipt grayscale planes. Deduplicating by type and content leaves 48, 49 and 8 sources respectively. The fields-only version carries fields and digests. The private version deduplicates by output path, naming page images by decoded RGB and storing grayscale planes separately. The [original verifier](../openskydive/check_forward/replay.py#L187-L256) compared each member against the manifest and ZIP, decoded every PNG and checked pixel digests. A separate standard-library check covered embedded data, program, content security policy, ZIP metadata, image dimensions, PNG chunks and CRCs. No JPEGs, full grids or images from other sessions were accessed.

Host UTC: resumed at 09:39:50.039113, root exited at 09:39:57.741308, Job closed at 09:39:57.770928, seal completed at 09:39:58.084207 and outer review passed at 09:40:04.120114 before [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8146058656). Worker and supervisor both exited 0. There were 61 samples with `1/0/0` in the final two and natural drain. File checks cover replay contents and seals only. Creation involved no browser, new capture, model run or upload. Both versions stay local. [Interaction checks require separate authorization](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8146112670).

## Both replays passed offline interaction checks

After [separate approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147227460), [release of the previous slot](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147373037) and [confirmation in the window](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147547166), `viewer01` checked the sealed fields-only replay once, then the sealed private image replay once. Both used Playwright `1.66.1` and headless Edge `159.0.4402.78` with a temporary profile, GPU and background networking disabled. The [offline context](../openskydive/check_forward/replay_check.py#L312-L455) allowed only listed local files. The same seal was checked before and after each pass. No system input, screenshots, new captures, model calls, rebuilds or uploads occurred.

The table counts page checks **per version and per language**. Both languages and both versions agreed. Panels were visited using scheduled time and actual enqueue time as separate origins. The whole timeline was stepped through at the first request of each pair. Frame navigation was checked once at the scheduled origin. These are multiple views of the same evidence.

|Page check|Count|Meaning|
|---|---:|---|
|Request panels|960|Two origins for each of 480 positions. Sessions for 920 panels lacked complete verification.|
|Clock cells|54,720|57 endpoints per panel, checking both available and absent values.|
|Timeline steps / cursors|31,254 / 31,254|Completed captures, latest publications and reads were checked step by step for `P01F` alone.|
|Event rows / raw views opened|2,072 / 2,611|Original content, attribution and relative times.|
|Read calls / actions / Effect|206 / 50 / 150|Recorded calls and checks under both origins.|
|Delta / memory gate|66 / 12|Both origins; Delta excludes initialization.|
|Frames / class rows|584 / 16,849|29 classes, cells and centers for each frame with an output.|
|Frame links / time jumps|3,853 / 6,980|Source, replacement, previous frames and actual timestamps.|

The [filter checks](../openskydive/check_forward/replay_check.js#L140-L167) compared membership, counts and navigation for all 17 filters across 240 pairs of scheduled positions. There were 12 nonempty filters and 5 empty ones with navigation disabled. Both `partial` and `missing` matched all 240 pairs. The 17 matches for `difference` indicate unequal score fields only. `forced` matched 5 pairs. Every pair lacks a verified session on at least one side, precluding an estimate of policy benefit.

[Frame checks](../openskydive/check_forward/replay_check.js#L428-L547) covered displayed fields and image references across the full sequence. For the image replay the checker also awaited decoding of the first picture, checked its 960 × 576 dimensions and tested zoom and close. The fields-only and private versions registered 1 and 26 distinct local URLs respectively, with 0 external page requests in either. URL counts cannot establish that the browser decoded every image. Both versions passed column-count and horizontal-overflow checks at widths of 390, 820 and 1440 pixels.

Host UTC: resumed at 10:40:39.567083, root exited at 10:40:56.157578, Job closed at 10:40:56.186791, seal completed at 10:40:56.502146 and read-only outer review passed at 10:41:05.174393 before [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147575287). Worker and supervisor both exited 0. There were 127 samples with `25/0/0` in the final two and natural drain. Interaction checks added no experimental samples and left the series veto unchanged.

## Frozen inputs

|Item|Identifier|
|---|---|
|Tested commit|`ae2f83344f8e2e12d85d82f9698838f5a73766eb`|
|Git tree|`de568c54300d0398646e47cd8c973f72c036828f`|
|533 source files|`49dc284b1d764a1170606bb2264b9c9e53d47c86d46f4ffab28f8a7e737239d5`|
|Full source lock|`5bb5e66804e1040a00d2d6f1fa9bf38716cce0db2ad3365540e29acc6e4fa849`|
|11 collection and supervision scripts|`c4b2952044a6f9a06c3d2380483affa75a17070815ca31e008f69c534544c9b4`|
|Model metadata fingerprint|`b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`|
|13 isolated copies|`0ef130852840f3d2ddee9faf244d5451a724217b0c8f64a1c3514deb459a42b9`|
|Outer collection permit file|`1dbf7dc3d09d7fb3dc467938ac9d5822786c67bc1e5b6b7bb12f3d1d2ae512e9`|
|Inner booking object|`cef10f2e1b89d4eede7383555e57082c4e83f73b1b08dabb35d977a2017619c1`|
|First child seal|`260e872c6e81c58133c7a7816dcd0069b357ddbb617d6ae57946b2a74f9ca009`|
|Raw exit|`f5d3d8e32259e513b1dc8b09e584c69f36a93d4323c1dfd8932b7c2cd78b3c11`|
|Outer worker|`99846c54b65b5bb08c874b145fe40ecb8109827d7617f0bbf218e0e516b80dbd`|
|Outer Job|`e9f6901d8d699fe0a7855ab2f458e1f8730779f9cae021969a2a2defac54329b`|
|Outer supervisor exit|`40df54e8ee6345e49403c3218dc5ef24ada1bce8190abf93846bcb3c78fe3396`|
|Admission interval analysis|`1b43e5946ca7275b0eaf98664fd9223ef2b03d4a2c151d6f2e4f85e345ec7ef7`|
|20 artificial examples|`96e8312cc886350233b9e4e9a01d6fc082bc0b77a37af75ac4b4e0bc498dfaba`|
|15 table check scripts|`04bf8a8cf208d4ae446e57f6a514ae4ccfe72e54c5375475a7d6cc9960647776`|
|40 test names|`7e1282f932cdb07a3113c7d32305024d8c599d699403769aa0f6c956ac12c23e`|
|Artificial table check results|`1c77d853451d009cac7d9ab43a45564aff686ca3dd706346f26118735afd8ed7`|
|Table check supervisor exit|`76792607153163895efb4a70ab7eb8ea36585ebaf52e2b319a1c4c8fca0126c2`|
|12 audit and supervision scripts|`20c183105bc9d5e02ef85a87441c4687b66ec7c13e2a8e8d78f27dc2de71729a`|
|Audit permit file|`0d3cd1320a0ce33348a3f82a3b85f80331159c68a185afa05ac2a653374d14b4`|
|Audit worker|`20ffcbe50e1e3c9924b82455ebf4dd4f6b435ad898735e1997a3022d9b0d4c7b`|
|Audit Job|`bb5a6cd47c87dfa993d66ee9612946cd8f17c4915a2acc6e0541214ca762f9f5`|
|Audit supervisor exit|`a7043faed99ded7bdbdf2dd7a8fbc28e5d352266d8bd79aea1f041e29a546128`|
|Formal audit exit|`e42ad8d1f3af9c9ab35c81dbeedf92259f2a5f1529f755257eee2306674a1247`|
|Formal report|`6f14320ae7a7f0da715e5d449075d9db00ca8eb4a4139733a4b7a841f31fa32b`|
|11 projection and supervision scripts|`1ee874dde5b5efd00ac8423d763010e5f1cf6264e671d3fa451e4a162cddfeac`|
|Projection permit file|`cf953e2cff738926d6ad9b44e83a07fc7d3d6019966c506bf4b7b4876275549a`|
|Projection worker|`614ba67988066633e8b345735ab29900835582145af1dd72c4209b8e10c78e61`|
|Projection Job|`dc36925e6c1a7ae31a2f2d06fc3782f4eb82da58a839670024cf8a52c9f586ec`|
|Projection supervisor exit|`d5363caa1ef5a133018fe69600af82ebbec1a387f5edac03af97543fbd4b635a`|
|Projection receipt|`5414ce582e32d18b55871188b14baf93eff255be64e826d12a466344f14567cd`|
|Compressed archive|`6ab0ec2fbcf203c7bda02864ff67a217ac9ecd19878dd3f17e1a679dfce7fb04`|
|Expanded canonical content|`b81ca5f9b5f6e6898eb682cd2ade7a156d6c763e09612a16f4e84544b35c24da`|
|13 analysis and supervision scripts|`f933dac0e832fbb9c118c53269a88c7ffe3b792ab477a91726c128534e06ad42`|
|Analysis permit file|`645346483f71ec91c90f0371122198785549713900d54132b514e21abc9bbc0d`|
|Analysis worker|`3196199ed1ea6d45d06afe126c264a56505ec7956e6012c57003f544598229f0`|
|Analysis Job|`0994a06c81092d10cfe4d702bb45f3a2d07bfdaba5e64e7afc1687ae3d1d88b5`|
|Analysis supervisor exit|`fc96e87a34bee0ce949b47fae1fd8a3984018436931aed6e8dd5cbb61763348b`|
|Descriptive summary|`720beba19c8b4d9b2834a804e58ac1e31dcfa00556a110905059e43b23934f70`|
|Local TABLES|`7994a8856f007acedf64d409da433289d8aed19c8605d9eb1a93b7631f745e22`|
|Local TIMES|`227ad65720d5a6cc295c860217ba2040ee121f4ffb5cdfabf305572969b419e9`|
|Local CASES|`9edc3b7ce409b57e444848d13b8360085059ee73ae1dea3a9ab9986a684acbaa`|
|Local FORWARDS|`58aaa54921eae55d12f6229d0f2a2afdf708dea58633adc35fc30d649e8d3c03`|
|Local WORK|`2cfc2c5a526adecf615310f28bd9044f4a2a651b738b12711e8bf4023fe82c2d`|
|12 replay creation and supervision scripts|`e464e47008e129b8705fdde266d5f47583bb415cf89ad00bf198186cd24ab6b9`|
|Creation permit file|`02aec68af696c80d0505a22bec0c141959d2bd48d3e840c43808220d5e2daeb5`|
|Creation worker|`0dc4a894155b40f45ed37c062b5d9560ba1901cd0b3a380bfa69ac8f8a8c6dd6`|
|Creation Job|`1cbe44a456e99e0ca3d59e54c210ffca70714009a6d420899271d6e36f79fcf8`|
|Creation supervisor exit|`b8c8cfccb3898bf1fbadd17863698ce2acd8bdf1dcc978d313a38050a9e82c9d`|
|Fields-only receipt|`1fc4bd50ef3a2e4756fedc1710d85ea973cf60bc770ab6a6fd4b1771b4568a95`|
|Fields-only HTML|`ca4d7bff69915beec894ae0cc3d0274a622041878107957db3642ea16d640681`|
|Fields-only ZIP|`c1f6f8c8e55c93a82ac40dd20b37027b4ab42cbc716d0cf6997403ee8fa8da86`|
|Private image receipt|`796a59fb4bbd6630afe5a5819a54f2ad688e2ca0b4dcdc317116b941143e09c6`|
|Private image HTML|`95b90d2dda5299c8fdb7ae54997df6d3495c10df58f7224b5e72b6bc67da9ae3`|
|Private image ZIP|`f52dcf64c0a1f31a78e8f86131a9268facbe5189750b5ac784b871fa79ce251d`|
|12 interaction and supervision scripts|`2a3acb8d061a0c55a6e1e6cc3606db9bd5bb6a8685286bcfcba1264a7d69d119`|
|Interaction checker JS|`ae2802b9e44cb9804963103b626726d0a145b5288ca3795afad0c30a6e06020b`|
|Interaction permit file|`009867cc0843bdec441958d81b4cb423175fc51cc87b4c54574079905ccb942a`|
|Interaction worker|`84ba653814fd43dcf3819ece603e548493868b99851e7f00ec01fcca8c983751`|
|Interaction Job|`33dff1da49b7d9dd21ee64661c40743e28b6395744eaf86022e4647fc9f0038d`|
|Interaction supervisor exit|`26adc920c2b9bfb22189dec918f0c84ff909863df3013b46167409a01a2175d5`|
|Fields-only interaction result|`c722ae1c025d5dea8431d4401ed67793b287c715ba3354e8bca9a695cba5df17`|
|Private image interaction result|`2b515adfbc79ea705314906237b6f7d3d94f246202954f5d2722f5715e4d9735`|
