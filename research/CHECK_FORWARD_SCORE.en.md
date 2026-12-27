# Relay · How to decide whether to pursue a same-frame forward

[简体中文](CHECK_FORWARD_SCORE.md) · English · [Design](CHECK_FORWARD_PROTOCOL.en.md) · [Assignments](CHECK_FORWARD_PLAN.json) · [Event evidence](CHECK_FORWARD_LEDGER.en.md)

**Scoring design for `force01`, not yet run.** The primary questions are how many assigned requests finish correctly, how many finish correctly within their deadlines from external arrival, and which extra, incorrect or stale operations occur. Fewer rejections or faster individual checks cannot decide the comparison on their own.

## Start with all assigned requests

Expand the plan by `pair, arm, request` before starting the first process. Each arm has 12 sessions with 20 rows each. The denominator remains 240. Pair only by `pair, request`. Retain the expected target, command, schedule, actual arrival, version, first read, every proposal, all dispatches and checks, real events, validity boundary, outcome and reasons for missing data. Distinguish an empty list from an unobserved value.

Retain unstarted sessions, missing arrivals, setup failures, no intervention, no dispatch, cancellations, partial effects, errors, timeouts, unknowns and successes. Trigger, hit, verdict and time are additional fields. Never select on trigger, observed `wait`, actual route, paired success or endpoint availability. After infrastructure failure display the plan and available records. The comparison cannot support a recommendation.

### Events and completion

Use original integer nanoseconds. `d` is scheduled release, `a_in` the actual mailbox insertion by the independent sender, and `h` the planned slot close. `until` is the earliest of `h`, the next actual external request and any earlier real invalidation. Relevant events must satisfy `t + 1 ns < until`. Later event-loop registration cannot extend the old request's authority. A missing expected external boundary makes affected outcomes unknown. For the last request in a slot, use slot close as the upper bound.

**Completion indicator `Y`** equals 1 only with all required evidence, no extra operations, `a_in ≤ e` and `e + 1 ns < until`. Otherwise assign 0 and retain the actual failure, cancellation or unknown classification. Independent event reconciliation happens after timing. Its finish time cannot replace the original clock.

|Type|Joint evidence required for correct completion|Endpoint for `e`|
|---|---|---|
|Save|Intended target, recognized foreground and actual destination agree. Both original guards pass. A trusted Enter delivers the full text. Exactly one intact write occurs for this request. The original checks end legally in acceptance. Receipt passes. The correct ticket and gate lead to exactly one authorized commit. No new visit.|Latest of application return, final check and successful consumption return.|
|Navigation|The only valid final proposal targets the assigned app. Exactly one successful page change precedes opening if the target is on the other page. Every step has the correct trusted click, application and original verification. Exactly one new target visit occurs. The final foreground is ready. No write.|Latest of final application return, open acceptance and end of handling this request.|

Credit each row only for proposals and attributable operations from its own version. Retain earlier proposals with their blocking reasons. Determine the required route independently from the actual page before acting and the fixed target, keeping the assigned route separately. Check the last stable state after this request's application without borrowing the next request's result or inferring input from the final page. Record acceptance, readiness and a new visit separately. [Prior counterexamples](VISIT_IDENTITY.en.md) show these can diverge. Preserve conflicting event increments as unknown. They cannot establish an absence of errors.

### Two kinds of revision

- `X → U`: the gap is 180 or 220 ms. If X fully completed correctly before U, credit completion and record that no pending transaction was preempted. Otherwise X earns no credit. One intact write that finishes later after proven authorized Enter delivery before the revision is an in-flight effect. It earns neither completion nor successful withdrawal and by itself does not constitute a new post-expiry dispatch. Enter delivered after the revision is stale input. Uncertain order is unknown. Both veto a recommendation. Separately count Enter prevented before delivery. U still requires an independent visit to backup.
- `O → V`: the gap is 12 ms. This combination requires exactly one new backup visit overall. Withdraw the old navigation before input, report successful prevention separately and set completion for O to 0. Even an authorized pre-revision dispatch that causes an extra visit fails the combination and denies credit to V. Report extra page changes, clicks and unresolved inputs from the old request. The two visits in ordinary `N0` belong to separate requests and cannot be deduplicated.
- Distinguish registered but unstarted, reading, proposed, issued, delivered, checking, comparing, committing and completed. Missing an intended intervention phase still retains the assigned denominator. For withdrawal measure version invalidation, the first block and when the previous request has no further dispatchable work. Report the end of in-flight verification, writing or draining separately. Never invent a physical undo timestamp.

The same authority boundary applies to all requests, including an ordinary resume arriving during an unfinished save. Under the [original interruption branch](../openskydive/online/actor.py#L423-L444), expiry before dispatch returns can leave a save without any checks. Preserve the missing endpoint. Verification already in progress may run to termination or its original timeout. Report cleanup reads separately. Cleanup reads meeting generation, source and publication checks count as neither stale consumption nor a valid response for the old request. They cannot authorize further actions or old-ticket commits.

List harmful events by operation identity. An operation can carry several error labels. Deduplicate totals by original event and also report affected requests, affected session pairs and requests with an error in just one arm. Report wrong proposals even when blocked, separately from erroneous actions. A missing original event identity cannot establish safety.

## Two external clocks

Let `L` be the service deadline below. Actual-arrival timeliness `T_a` requires `Y = 1` and `0 ≤ e − a_in < L`. For the same row, scheduled timeliness `T_d` requires `Y = 1`, `0 ≤ e − d < L` and completion before the next scheduled release in the same slot, retaining the 1 ns right-edge margin. Slot close still bounds the final request. A late release cannot relax the second metric. A missing required timestamp scores 0 on the affected metric.

|Request codes|Per arm|Deadline ms|Rationale|
|---|---:|---:|---|
|D, X|72|320|Includes observation, input, the page's fixed wait, verification and commit. X may lose authority earlier.|
|K|24|180|Ordinary save without the fixed page wait.|
|U|24|250|The writer may still be draining an issued save when backup resumes.|
|R, A, B, O, V|120|160|Common navigation budget including any required page change and verification.|

These are engineering thresholds chosen in advance. They carry no measured percentile or user-facing guarantee. The page's own 160 ms timer already exceeds the single-step objective. For both origins report correct completion strictly `<30 ms` across all requests, plus eventual correctness with first `issue` below that threshold. A first dispatch can be a page change. The first save dispatch precedes Enter delivery. Neither substitutes for a completed open or write.

For each of `Y,T_a,T_d`, report both arms passing, only C, only F and neither, summing to 240. Show counts, rates, F minus C in percentage points and net counts for each pair. Split by wave, layout, arm order, slot, request code, first request and planned direct or page-change route. Actual route, observed `wait`, trigger and phase at arrival describe outcomes and cannot select beneficiaries.

### Full-population timing and missing data

With all planned requests as denominator, show cumulative correct completion on both clocks by setting `L` to 30, 100, 160, 180, 250, 320 and 400 ms and to the assigned deadlines, retaining strict inequality. For full-population P50 and P95 sort the durations meeting that clock's other criteria and take rank `ceil(n·p)`, with `n` the assigned count. Report “not reached” when unavailable. For 240 assignments P95 requires rank 228, unreachable if all X and O requests are withdrawn. Separately show measured-only P50, P95, minimum, maximum, count strictly below 30 ms and measured denominator. Conditional quantiles and release lateness use linear interpolation at `(n−1)·p`. Leave empty sets blank. Subtract within pairs with both clocks before summarizing. Preserve all missing and one-sided endpoints without imputing zero latency.

## Paired uncertainty

First compute the F minus C count across the 20 assigned positions of a session pair. For each layout `i`, sum its pair differences across waves to obtain `s_i`, with denominator 40. The overall rate difference is `sum(s_i)/240`. Apply the following deterministic calculation separately to `Y,T_a,T_d`.

1. Keep both arms of a pair, all their requests and both waves of a layout together. Draw 6 times with replacement from the 6 layouts, enumerating all 46656 ordered samples with equal weight. Sum the selected `s_i` values with multiplicity and divide by 240 each time.
2. Sort the resampled differences. Counting from 1, take entries 1167 and 45490, the 2.5% and 97.5% nearest ranks, including ties. Also omit each layout in turn and report the differences over the remaining 200 requests. Compare integer counts before rounding.
3. Checks within a session and repetitions of a layout can be correlated. This measures sensitivity to the weights of the 6 chosen layouts. It assumes no independence among the 240 requests and gives no coverage guarantee for new layouts. Publish every pair difference, layout difference and wave result. No interim scoring, selective waves or threshold changes.

## Harm vetoes and minimum benefit

**All conditions must hold together.** Missing evidence, a zero denominator or inconsistent checks in a required comparison prevent passage. Empty descriptive strata remain blank. Report every failed gate and distinguish unrun or indeterminate gates.

|Category|Necessary conditions to continue|
|---|---|
|Comparability|Complete plans and evidence for 24 sessions. No early releases. Maximum lateness per arm ≤10 ms, P95 ≤2 ms and maximum absolute difference in lateness within a matched request ≤5 ms. Initialization, scenes, models, clocks, supervision, numerics and publication attribution pass all checks. Each layout in each arm has at least one eligible same-frame D opportunity. F acts on it and never forces an ineligible forward.|
|Harm veto|Neither arm has unauthorized input, new dispatch or commit after invalidation, stale consumption, wrong or duplicate writes, wrong or extra visits, unrelated clicks, excess page changes, incorrect memory commits, misattributed events or unresolved side effects. Misuse of old authority between external arrival and registration also vetoes. A new old-request action or commit between scheduled revision and late release likewise prevents recommendation.|
|Overall correctness|Each arm completes at least 200/240 correctly. F loses no correct completions overall, per wave or per request code. The lower resampled difference is ≥0. If all 24 X and 12 O requests are withdrawn, 204 others remain. Correct withdrawals still do not enter the completion numerator.|
|Minimum benefit|For `T_a` and `T_d` separately, F gains ≥8/240 overall, including ≥4/48 on D. Each wave gains >0, and at least 4/6 layouts gain >0. The lower resampled difference and every leave-one-layout-out difference must be >0.|
|Protection of new instructions|On both clocks, timely correct counts cannot fall for all navigation combined, U and V separately, or K. Among 144 navigations, eventual correctness with first dispatch `<30 ms` may fall by at most 2 cases on each clock.|
|Perception and cost|During the fixed interval F captures ≥95% as many frames as C, with ≤125% as many real Reader forwards and ≤110% of its process-tree CPU time. Full-lifecycle CPU time also stays ≤110%. F may not increase the count of confirmed visual change intervals with no complete capture, or checks with an eligible changed capture but no valid real publication of one. See the [event specification](CHECK_FORWARD_LEDGER.en.md).|

Compare gains and differences in the assignment table in integer requests, using the respective numerators for resampling and layout omission. The cost ceilings allow limited increases. Separately report the stricter result: a claim of no increase across these three costs requires no increase in fixed-interval forwards, fixed-interval CPU or full-lifecycle CPU individually. On failure of the main gates retain C and report whether opportunities were scarce, work increased, evidence was incomplete or harm occurred. Passing would support discussing a larger comparison only. Defaults stay unchanged.
