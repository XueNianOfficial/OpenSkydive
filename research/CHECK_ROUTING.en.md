# Relay · Which cache rejections are visible at encoder entry?

[简体中文](CHECK_ROUTING.md) · English · [Protocol](CHECK_ROUTING_PROTOCOL.en.md) · [Method](CHECK_ROUTING_METHOD.en.md) · [All tables](CHECK_ROUTING_TABLES.md) · [Examples, checks and replay](CHECK_ROUTING_EVIDENCE.en.md) · [Session records](online/check-routing.jsonl.gz)

**All 719 cache rejections occurred on a subsequent check after a save returned `wait`.** At encoder entry, `E/risk` matched every rejection to the correct delivered frame and pending outer read. It also marked 801 frames that already received a real forward and were consumed by the same call. None of the 1384 checks for opening an app or changing pages encountered this rejection. The signal warrants a separate study of subsequent checks. The records establish no navigation speedup.

`route01` examines only the published records of the [page experiment](READER_PAGE.en.md) and [capture demand study](CAPTURE_DEMAND.en.md). The original experiment ran real CPU vision models with fixed commands on a controlled headless page. H uses a full-frame Reader and P4 processes 4 stripes per call. We count one forward per frame-level Reader call. Together the arms provide 48 sessions, 13875 captures, 11647 non-cache calls, 4921 reads, 2617 action checks, 1864 actions and 1056 queries. This analysis ran no model, collected no new observations and made no scheduling intervention. All 6 layouts had been used previously.

## Two denominators

`T` is the return of the complete capture. `E` is encoder entry. Each probe sees only the current frame ID and capture start plus strictly earlier read entries, read exits, real publications and closure events. `all` requires a pending read with `seq > min_seq > 0` and `start ≥ after`. `risk` additionally requires the last published real source to satisfy `p.seq ≤ min_seq` and `p.start ≥ after`. Reuse would meet the time requirement but fail the sequence requirement. We mark before checking the cache decision, generation, publication, rejection and actual consumption.

A hit requires the same session, delivered frame and outer read. The first ratio measures how many original rejections were visible at the probe. The second measures how many marks subsequently led to a rejection by that call. The last column gives the second ratio as a percentage to 2 decimal places.

|Arm|Rule|Hits / rejections|Hits / marks|Same-call share of marks|
|---|---|---:|---:|---:|
|H|E/risk|354/354|354/753|47.01%|
|H|E/all|354/354|354/1661|21.31%|
|H|T/risk|329/354|329/750|43.87%|
|H|T/all|329/354|329/1687|19.50%|
|P4|E/risk|365/365|365/767|47.59%|
|P4|E/all|365/365|365/1675|21.79%|
|P4|T/risk|365/365|365/767|47.59%|
|P4|T/all|365/365|365/1677|21.77%|

The arms had 354 and 365 outer calls with a rejection, respectively. Each rejected exactly once. `E/risk` shares some constraints with the original rejection rule. Coverage measures when these signals are observable. We trained and evaluated no predictor. A mark cannot authorize consumption.

## The waiting call can change before encoding

Of the 25 misses for H at `T/risk`, 20 selected the correct delivered frame while a different call was pending. The other 5 were still classified as `check`. Widening the rule to `T/all` assigned these 5 to another call as well, adding no same-call hits. At `E`, all 25 matched the correct call. P4 had full coverage at both probes. These differences describe the recorded timing.

For example, in `rpage01/s035`, when frame 27 returned, call 7 was still waiting and the last published real source was frame 24. Frame 26 then published and call 7 consumed it. When frame 27 entered the encoder, call 8 was waiting and both its minimum and the last real source were 26. It rejected the cache on delivery 27 and eventually consumed frame 28. The [event examples](CHECK_ROUTING_EVIDENCE.en.md) also show a transition from `check` to `risk`.

The four conditions share the same historical records. Real forward, cache and no encoding of the same ID are mutually exclusive and sum to the mark count. Rejections count delivered frames, reads count actual sources. A change means the full RGB digest differs from the preceding capture. The first frame has no predecessor.

|Arm|Rule|Marks|Same-call rejects|Other-call rejects|Original real forwards|Cache|No same-ID encode|Consumed sources|Of which changed|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H|E/risk|753|354|0|399|354|0|399|72|
|H|E/all|1661|354|0|1307|354|0|1307|671|
|H|T/risk|750|329|20|399|351|0|399|72|
|H|T/all|1687|329|25|1316|370|1|1307|671|
|P4|E/risk|767|365|0|402|365|0|402|72|
|P4|E/all|1675|365|0|1310|365|0|1310|793|
|P4|T/risk|767|365|0|402|365|0|402|72|
|P4|T/all|1677|365|0|1310|367|0|1310|793|

Among H frames marked at `T/risk`, 398 were consumed by the pending call and 1 by a later call. At encoder entry every marked source that was consumed belonged to the same call. Under `E/risk` in both arms, the pending call rejected every cached delivery and consumed every real forward. Each arm had 72 changed frames among those marks, all consumed.

### What happened to the other 399 and 402 frames?

Every one supplied a new real source for a subsequent save check. Each check eventually consumed exactly one frame. Even an unchanged image must meet the frame minimum. A previous prediction cannot count as a new source. The table splits these reads according to whether the check first rejected a cached delivery. Changes still compare against the preceding capture.

|Arm|Original real forwards|Same-call reads|Read after rejection|Of which changed|Read first eligible capture directly|Of which changed|Later-call reads|Unread|Replaced after entry|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|399|399|354|27|45|45|0|0|0|
|P4|402|402|365|35|37|37|0|0|0|

Here 354 and 365 count **different frames consumed after the rejection**. An outer read that rejects an old cached source and then consumes a fresh one contributes both a rejection mark and a real-forward mark. `E/risk` cannot distinguish those outcomes at entry. The consumed forwards cannot be counted as dispensable work.

### What does widening the rule to all checks add?

These rows include only the additional frames selected by `all` over `risk` at each probe, the exclusive `check` class.

|Arm|Probe|Extra marks|Same-call rejects|Other-call rejects|Original real forwards|Cache|No same-ID encode|Consumed sources|Of which changed|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H|E|908|0|0|908|0|0|908|599|
|H|T|937|0|5|917|19|1|908|599|
|P4|E|908|0|0|908|0|0|908|721|
|P4|T|910|0|0|908|2|0|908|721|

`E/all` added 908 frames per arm, exactly one initial check for each of 528 opens, 164 page changes and 216 saves. Each already received a real forward and was consumed by its pending check. The broader rule can identify verification frames worth retaining. The additional marks found no further same-call rejections.

## Why rejections concentrate after a wait

Let `m` denote the minimum frame ID and `sent` the dispatch return. The first check takes `m` from the pre-action read, or the draft during a save. If `m.start < sent`, serial capture implies that every source with `p.seq ≤ m` satisfies `p.start < sent`. This conflicts with the `risk` requirement `p.start ≥ sent`. An initial query read has `min_seq = 0`, which also excludes it from `risk`.

After a `wait`, `m` advances to the check frame just consumed, while `sent` stays fixed. Now `m.start ≥ sent`. Even when the captures look identical, reusing the previous source cannot meet the new sequence requirement. This table covers only subsequent save checks.

|Original record|H|P4|
|---|---:|---:|
|Checks after a wait / calls with an entry risk mark|399 / 399|402 / 402|
|First eligible capture returned before read entry|26|0|
|Consumed first eligible capture|45|37|
|Consumed first eligible return strictly after entry|69|37|
|First eligible return after entry occurred after exit|1|0|
|Eligible frames skipped / of which cached and rejected|354 / 354|365 / 365|
|Consumed first eligible real publication in the current generation|399|402|
|Changed sources consumed / of which first eligible|72 / 45|72 / 37|

All other 908 initial checks per arm also consumed the first eligible capture and first eligible real current-generation publication. None of the 2617 checks had such a publication before read entry. In H a changed eligible frame returned before the next call entered and subsequently supplied that call. Selecting only the first return after entry would overlook it.

## Unencoded frames, replacements and changes

|Arm|Captures|Encoder entries|Replaced entry frames|Replacement frames encoded|Unencoded|Of which changed|
|---|---:|---:|---:|---:|---:|---:|
|H|7203|7178|0|0|25|0|
|P4|6672|6648|0|0|24|0|

Each arm had 24 captures return at or after closure. None was encoded. H had 1 additional frame that at `T` qualified as `check` but had no same-ID entry. Neither probe had a `tie` with a state transition. The original records contain no post-entry replacements. Only synthetic examples exercised that path.

H/P4 had 2253/1755 frames with no pending read at `T` and 2287/1760 at `E`, including 1430/1157 original real forwards at entry. Neither set of `idle` frames had any reads, rejections or changes. An open environment can change when no read is pending. This analysis did not measure uncaptured changes and cannot establish that previews may be dropped.

Each arm had 1574 changed captures. H/P4 consumed 1048/1206 of them. The remaining 526/368 were `early` at both probes. All received a real forward and none had a live current-generation publication. Each arm's 528 initial query sources were in the `read` class. See sections 3–8 of the [tables](CHECK_ROUTING_TABLES.md) for dispositions, publications and attribution, and section 13 for waves, layouts and session positions. The primary condition covered all rejections without cross-call errors in every stratum. Groups overlap.

## Original clocks: marking, rejection and consumption

Durations are in ms. P50 / P95 use measured values only. Timely requires strictly `<30 ms`. Each row uses its own interval. Quantiles cannot be added.

|Interval|H|H timely / measured|P4|P4 timely / measured|
|---|---:|---:|---:|---:|
|Entry mark to same-call rejection|0.8293 / 1.262885|354/354|0.8343 / 1.2983|365/365|
|Rejection to consumption by that call|26.4832 / 30.45507|331/354|22.4112 / 25.75852|363/365|
|Read entry to consumption after a wait|30.1176 / 36.37404|186/399|30.35685 / 36.644605|157/402|

At all 719 rejections, the capture immediately following the rejected delivery had already started and had yet to return. The original pipeline already overlapped this work. A real forward takes time and can change subsequent captures, the number of checks and the state encountered by new commands. The interval from rejection to consumption cannot be treated as recoverable time.

### Per action

`issue` is dispatch start and `sent` is dispatch return. The archive has no independent browser reception timestamp. Endpoints are the first check's first eligible real current-generation publication, first read and last recorded verdict. The 240 saves per arm include 24 interruptions. They remain in the action total with all three timings missing. Save timings describe historical checks only. This analysis did not reassess contents, Receipt or memory.

|Arm|Action|Origin|Total|To publication|Timely / measured|To read|Timely / measured|To verdict|Timely / measured|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|H|open|issue|528|53.102 / 72.151165|0/528|53.1278 / 72.18033|0/528|53.37095 / 72.44413|0/528|
|H|open|sent|528|33.1981 / 44.69892|186/528|33.22305 / 44.7229|185/528|33.4409 / 44.97682|180/528|
|H|page|issue|164|54.64205 / 71.731345|0/164|54.66415 / 71.757915|0/164|54.89025 / 71.98736|0/164|
|H|page|sent|164|36.39255 / 47.16307|39/164|36.41725 / 47.18755|39/164|36.658 / 47.40185|39/164|
|H|save|issue|240|111.47 / 144.454275|0/216|111.4968 / 144.479675|0/216|126.04505 / 294.844|0/216|
|H|save|sent|240|36.4615 / 47.370725|52/216|36.4931 / 47.3941|51/216|43.3763 / 210.896325|23/216|
|P4|open|issue|528|47.877 / 72.11026|0/528|47.8998 / 72.15001|0/528|48.08705 / 72.460045|0/528|
|P4|open|sent|528|29.24015 / 40.23477|290/528|29.2631 / 40.274435|287/528|29.45145 / 40.58254|282/528|
|P4|page|issue|164|48.05015 / 73.283395|0/164|48.0727 / 73.320595|0/164|48.2499 / 73.615485|0/164|
|P4|page|sent|164|29.03925 / 46.30529|91/164|29.06165 / 46.34572|91/164|29.2431 / 46.659055|88/164|
|P4|save|issue|240|96.60395 / 142.610175|0/216|96.62885 / 142.646925|0/216|113.59955 / 300.715625|0/216|
|P4|save|sent|240|28.033 / 41.4167|129/216|28.05695 / 41.439875|129/216|33.9662 / 208.396725|62/216|

### Per query

The original query start is unchanged. The first dispatch can be a page change. Only the last two rows start at revision submission. Each arm also had 24 displacement rereads that retained the original proposal. All 14 distributions agree with the [upstream tables](CAPTURE_DEMAND_TABLES.md).

|Interval|H|H timely / total|P4|P4 timely / total|
|---|---:|---:|---:|---:|
|Query → first dispatch|31.1472 / 72.31287|135/528|30.8957 / 68.234145|156/528|
|Query → open dispatch|36.4641 / 107.39997|81/528|35.2508 / 108.123945|96/528|
|Query → open return|57.79475 / 135.27561|0/528|58.4711 / 140.541375|0/528|
|Query → verification acceptance|94.29025 / 176.19127|0/528|88.42775 / 169.73454|0/528|
|Query → query end|94.2961 / 176.20059|0/528|88.437 / 169.74144|0/528|
|Revision → replacement dispatch|31.18525 / 39.000795|8/24|30.58185 / 36.6892|8/24|
|Revision → verification acceptance|79.915 / 149.32922|0/24|80.13615 / 121.48906|0/24|

## Decision

Both arms met the [preregistered conditions](CHECK_ROUTING_PROTOCOL.en.md) for designing a separate comparison that forces a real forward on the same frame. The first question is whether it improves subsequent checks without increasing errors, stale consumption, missed changes or total load. Response to new commands and the first valid observation after an action need separate measurements. These historical marks cannot establish an additional visit, a saved forward or achievement of the 30 ms target.

Retain continuous capture, the full-frame baseline, real-source and latest-publication requirements, and all generation, verification, cancellation and commit checks. No scheduling change, online comparison or separate save integrity experiment was started.

The [attribution code](../openskydive/routing/join.py#L404-L490) requires reproduction of this archive's uniformly successful navigations. That requirement checks the integrity of this particular archive. A future online comparison must fix the requests and denominators before execution and retain failures, cancellations, preemptions, missing dispatches, extra visits and unconfirmed outcomes individually. Unreached endpoints remain missing. Eventual success, rejection and marking cannot determine inclusion.
