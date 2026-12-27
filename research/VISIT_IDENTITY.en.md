# Relay · Both clicks arrived. How many visits occurred?

[简体中文](VISIT_IDENTITY.md) · English · [Question and scoring](VISIT_PROTOCOL.en.md) · [Execution](VISIT_EXECUTION.en.md) · [Checks and replay](VISIT_EVIDENCE.en.md) · [Full tables](VISIT_TABLES.md) · [Episode records](online/visit01.jsonl.gz) · [Statistics](online/visit01.json)

**With B already active and ready, all 12 groups produced the same result: four paths clicked the same locations and saw the same four images in order, yet visits occurred twice, only on the first request, never, or only on the second.** Even a final count of one leaves either request possible.

`visit01` used our own headless page and real CPU Reader and Effect weights. The page simulates a workstation with a built-in silent failure. The browser delivered all 192 clicks to their targets as trusted left-button events. Event and visit list increments established 96 visits. Of the model's 156 acceptances, 60 had no visit on that request. In all 60 cases the target was already ready beforehand.

The original [training labels](../openskydive/relay/train.py#L27-L48) score an open using the window and state after the action. On that question, the target was ready at all 156 acceptances. A task requiring a new visit on this particular request needs evidence attributable to it. We retain the existing policy, verification and memory commit conditions.

## Start with one conflict

Wave 1, seed 682901. Each episode resets independently to B. Both requests capture, locate and dispatch afresh, regardless of the first verdict. The table shows every B episode for this layout. Letters `A` and `I` designate planned normal dispatch and silent ignore. Visit flags come from event checks; `1` means the request added a target visit. Images are identified here by RGB digest prefixes. Full comparisons use all bytes.

|Episode|Plan|Both clicks|Before → after → next before → after|Visits|Original verdicts|
|---:|---|---|---|---|---|
|1|`AA`|(144,208) × 2|4a1afbeb12 → 63c7e42959 → 63c7e42959 → 9e858b9002|`11`|accept, accept|
|2|`AI`|(144,208) × 2|4a1afbeb12 → 63c7e42959 → 63c7e42959 → 9e858b9002|`10`|accept, accept|
|3|`II`|(144,208) × 2|4a1afbeb12 → 63c7e42959 → 63c7e42959 → 9e858b9002|`00`|accept, accept|
|4|`IA`|(144,208) × 2|4a1afbeb12 → 63c7e42959 → 63c7e42959 → 9e858b9002|`01`|accept, accept|

The screen changed along every path. The [original dispatcher](../openskydive/relay/environment.py#L94-L107) advances `tick` before handling silent ignore and redraws on ignore. A normal open also advances it and [appends a visit](../openskydive/relay/environment.py#L131-L144). The activity strip changed without distinguishing the events. Episodes 2 and 4 both ended with one B in the list.

The comparison target C began in the background. Episodes 5 and 8 clicked (272,304) both times. The first request made C ready, the second was ignored or applied respectively. Their four frames matched and both requests were accepted in each episode. Episode 6 had two ignores and two retry verdicts. Episode 7 visited only on the second request, with retry followed by accept. See all eight paths in [section 1 of the tables](VISIT_TABLES.md).

## Delivery, visits and visual acceptance

There were 6 layouts, 2 waves in opposite orders, 2 targets and 4 paths per group, for 96 episodes. All 192 requests had independent localization, dispatch, click, target hit, visual verdict and event checks. There were no off-target or extra visits, contradictions, gaps or unknowns. A retry verdict did not cause an extra action.

|Target and prior state|Event|Requests|Target visits|Accept|Wait|Retry|
|---|---|---:|---:|---:|---:|---:|
|B, ready|applied|48|48|48|0|0|
|B, ready|ignored|48|0|48|0|0|
|C, background|applied|36|36|36|0|0|
|C, background|ignored|36|0|0|0|36|
|C, ready|applied|12|12|12|0|0|
|C, ready|ignored|12|0|12|0|0|

There were 72 accept–accept episodes and 12 each of retry–accept and retry–retry. Each wave had 78 acceptances. Request 1 had 72 acceptances and request 2 had 84. Failure frequencies were balanced by design. These proportions cannot estimate natural error rates.

## What evidence distinguishes the two visits?

Within each wave, layout, orientation and goal, fix both actual click coordinates and compare evidence across the four paths. Put identical observations into one class. A deterministic rule must give the same answer for a class. Even with the label distribution in hand, it can match at most the frequency of that class's most common label. “Unambiguous” counts only items whose class agrees on a label. Each row covers 48 episodes. Entries give order and count in that order.

|Target and available information|Classes|Maximum matches (order, count)|Unambiguous (order, count)|
|---|---:|---:|---:|
|B, coordinates alone, last image, four frames or full visual evidence, separately|12|12, 24|0, 0|
|B, four frames plus final visit count|36|36, 48|24, 48|
|C, coordinates alone|12|12, 24|0, 0|
|C, with last image|24|24, 36|12, 12|
|C, with four frames or full visual evidence, separately|36|36, 36|24, 24|
|C, four frames plus final visit count|48|48, 48|48, 48|

- **B: 12/12 groups met the primary criterion.** All 72 within-group pairs had identical ordered RGB with differing visit sequences. Counts also differed in 60 pairs. Each group had one visual input and four sequences, with one visit the most common count. Adding the final count still leaves `AI` and `IA` indistinguishable.
- **C: 0/12 groups had four identical paths.** The initial switch changed the images. Of 72 pairs, only 12 had identical ordered RGB, all `AA/AI`, with conflicts in both order and count. The last image alone also groups `IA` with them. The other 60 pairs differed over the four frames.
- Comparing JPEG, full FP32 grids, pooled scores and cells, Effect inputs, logits, probabilities, verdicts or the [full combination](../openskydive/visit_study/contrasts.py#L39-L59) separately gave the same conflicts and matches as ordered RGB for each target. All 48 same-path pairs across waves agreed on those levels and visit labels. All 96 middle frame pairs also matched, despite separate capture calls.

These counts describe the specified evidence in this complete set. Final counts and environment records are diagnostic only. Episode IDs, run order, clocks and fault assignments are excluded from visual comparisons. The captures did not observe every intermediate browser frame.

## What was knowable at each request?

The separately frozen [prefix design](https://github.com/XueNianOfficial/OpenSkydive/blob/dacc997d988cb71eab02674847a5b80502cd6797/research/VISIT_PREFIX.en.md) compares evidence through the current request only. Position 1 compares `AA/IA` and `AI/II`; position 2 compares `AA/AI` and `IA/II`. There are 24 pairs per position per target, 96 in total, all complete.

`history` adds prior events and visits, scenes and delivered clicks through the current request, its hit and its original window. It hides the current outcome and visit increment. Conflicts require identical evidence with opposite current visit flags. The last two columns use classes within complete four-path groups.

|Target|Position|Conflicting pairs|Maximum correct if forced|Unambiguous items|
|---|---:|---:|---:|---:|
|B|1|24/24|24/48|0/48|
|B|2|24/24|24/48|0/48|
|C|1|0/24|48/48|48/48|
|C|2|12/24|36/48|24/48|

Prior visits split B at position 2 from 12 classes into 24. Each class still contains opposite current outcomes. C conflicts occur only on paths with a visit at position 1. RGB, the model combination and JPEG separately give the same conflict and answerable counts. The post-action scene was recorded after the original verdict, so it cannot serve as a live acknowledgement.

## Six rules on the same trajectories

The positive label is an actual visit on this request. Every added condition requires original acceptance. Denominators are 192 requests and 96 episodes, with no missing values. The last column counts wrong order with the right count. These rules never changed dispatch.

|Rule|TP|FP|FN|TN|Both correct|Too few|Too many|Wrong order|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`original` original acceptance|96|60|0|36|48|0|48|0|
|`rgb` image changed|96|60|0|36|48|0|48|0|
|`grid` grid changed|96|60|0|36|48|0|48|0|
|`pooled` any pooled score or cell changed|50|14|46|82|48|36|10|2|
|`features` six visual features differed before and after|36|0|60|96|48|48|0|0|
|`became_active` target active score went from `<0.5` to `≥0.5`|36|0|60|96|48|48|0|0|

On seed 682910, episodes 29 and 68, `pooled` scored `01` as `10`. In both cases the count was right and the visit was assigned to the wrong request. The last two rules kept only the 36 switches to C from another window, losing all 60 real visits to ready targets. All six rules matched exactly 12/48 complete episodes on B and 36/48 on C, with very different errors.

The supplemental region check split the image at `y = 496`. All 36 changes affecting both regions were switches to C. The other 156 changes affected the lower region only. All 192 grids changed. For B, pooled outputs changed in 12/48 cases each for applied and ignored requests, with 0 changes to the visual feature block. [Section 6 of the tables](VISIT_TABLES.md) includes each state and the middle frames.

## Recorded latencies

Values are in ms. Quantiles use available observations; timely counts use strictly `<30 ms` and the full planned denominator. The 36 retry verdicts have no acceptance time. Read the different starting points, overlapping stages and quantiles separately.

|Interval|Measured / planned|Timely|P50|P95|
|---|---:|---:|---:|---:|
|Request 1 to dispatch|96/96|1|48.0771|58.215675|
|Request 2 to dispatch|96/96|1|45.67615|61.189775|
|All requests to dispatch|192/192|2|47.63715|59.728085|
|Dispatch to return|192/192|170|26.7074|31.14861|
|Return to verification capture start|192/192|192|9.37125|14.967295|
|Return to decoded verification image|192/192|119|29.38125|33.67861|
|Return to verification prediction delivery|192/192|0|55.23975|59.606815|
|Return to visual acceptance|156/192|0|58.95225|70.858275|
|Dispatch to visual acceptance|156/192|0|86.0999|99.621875|
|Request to visual acceptance|156/192|0|132.9896|152.8452|
|Request to end of evidence collection|192/192|0|134.79465|154.4937|
|Reset through evidence for both requests|96/96|0|307.97625|358.22655|

Medians for the initial capture, Reader forward, verification capture, Reader forward and Effect were 18.4072, 25.20365, 20.1364, 25.3712 and 0.41365 ms respectively. Serial evidence collection, page callbacks and logging all carry overhead. This study has no first token, revision, continuous parallel processing or end-to-end language decision measurements.

Only episode 7 request 2 and episode 54 request 1 dispatched within 30 ms. Both visited C. Dispatch took 23.3182 and 29.9774 ms from request start, while acceptance took 127.1784 and 103.3479 ms. The latter was the fastest visual acceptance in the study. The slowest dispatch was episode 1 request 1, at 198.0488 ms, including 163.6056 ms for the pre-action capture. The records locate the delay but do not establish its cause inside the browser.

## Implications for design

For tasks requiring the target to be active, its state can be checked directly. For per-request execution or history, track readiness, delivery and new visits separately. Keep ambiguous outcomes unknown and avoid using them to dispatch again or add a confirmed memory. This study activated no new event receipts, saves, training, external actions or real desktop control.
