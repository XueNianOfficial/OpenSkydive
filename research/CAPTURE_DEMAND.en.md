# Relay · A read is waiting for the last frame. Can the next capture wait?

[简体中文](CAPTURE_DEMAND.md) · English · [Analysis plan](CAPTURE_DEMAND_PROTOCOL.en.md) · [Original page results](READER_PAGE.en.md) · [All tables](CAPTURE_DEMAND_TABLES.md) · [Session records](online/capture-demand.jsonl.gz) · [Checks and replay](CAPTURE_DEMAND_EVIDENCE.en.md) · [Follow-up: action checks at encoder entry](CHECK_ROUTING.en.md)

**Keep continuous capture.** When an action check is still waiting as a frame returns, the very next frame may supply that same check. Under the prespecified 12 ms condition H had 329 such immediate successors and P4 had 365. A further 68 and 37 supplied the following check. Pausing solely because a read is pending risks delaying verification already in progress.

`capture-demand01` is a retrospective analysis of the sealed `rpage01–24` traces. H uses the full-frame Reader and P4 uses four parallel stripes. Each arm has 24 sessions and 528 navigations. The original closed loop ran CPU vision weights, fixed commands and Delta on our own headless page. This analysis reads the recorded clocks, events and model outputs. It involves no fresh captures, inference, new prompts, scheduling interventions or desktop input.

## What was visible then, and what can be matched later?

Continuous capture proceeds serially. Frame `i` returns at time `T`. Mark that return before closing if a read is already waiting, `i > min_seq` and capture began no earlier than the read's `after` boundary. `V` restricts this to action checks with `min_seq > 0`; `G` includes other reads as well. Marking cannot see what the call will consume or when a query will arrive.

For each mark, consider `[T, U)`. The end `U` is the earliest of expiry, the next outer read entry, a cache rejection, dispatch start, dispatch return and the start of producer shutdown. Count subsequent original captures that started inside this interval. `V12` means action checks with a 12 ms cap. An interval may cover several frames but has at most one immediate successor.

In retrospect, take the source of the last read before each query as its anchor. A **query match** requires a marked anchor, the initial read entry of this query alone ending the interval early, and the immediate successor starting in that interval and strictly straddling `q.start`. This count uses future information to describe historical timing. **Timely** means the duration from the original `q.start` to actual first dispatch is strictly `<30 ms`, including a page turn as a first step. These counts can differ.

|528 queries per arm|H|P4|
|---|---:|---:|
|Capture in flight at query start|523|527|
|Immediate successor in flight|435|525|
|Later frame in flight|88|2|
|No straddler|5|1|
|`V12` anchor marked|480|480|
|Anchor interval covers straddler|404|479|
|Initial read alone ends anchor interval early|244|458|
|All match criteria met|240|456|
|Of those, originally timely first dispatch|48|131|
|Of those, originally late first dispatch|192|325|

Rows overlap. Of H's 244 early ends, 4 had a later straddler. Of P4's 458, 1 had a later straddler and 1 had none. Other marks covered 15 and 1 straddlers respectively. Counting all marks, 406 and 479 straddlers were covered at least once. Sections 5–8 of the [tables](CAPTURE_DEMAND_TABLES.md) include disjoint intersections and strata by wave, layout, session position and reread.

## Which queries match?

Pair by wave, layout, session, job and query position. Cells count query matches, with historical timeliness in the final row. The four counts sum to the number of pairs in each row. Strata can overlap.

|Condition|Pairs|Both|H only|P4 only|Neither|
|---|---:|---:|---:|---:|---:|
|`V8`|528|0|0|286|242|
|`V12`|528|240|0|216|72|
|`V16`|528|375|1|102|50|
|`G8`|528|0|0|307|221|
|`G12`|528|248|0|232|48|
|`G16`|528|398|1|103|26|
|`V12` first query: resume|264|15|0|177|72|
|`V12` second query: switch|264|225|0|39|0|
|`V12` revision reread|24|0|0|23|1|
|`V12` displacement reread|24|0|0|22|2|
|Originally timely first dispatch|528|47|88|109|284|

Under the primary condition P4 alone matched in 216 pairs, of which 177 came from first queries. All second queries on P4 matched, with timely first dispatch in just 39/264. On H, 225/264 second queries matched and 58/264 dispatched in time. None of the 48 revision and displacement pairs had a timely original first dispatch. Earlier work advances the query clock in this fixed script. External arrivals may follow a different distribution.

## Which frames were actually used?

|Original records under `V12`|H|P4|
|---|---:|---:|
|Marks, all with a successor|1687|1677|
|Immediate successors covered|1685|1677|
|Mark–frame links|1725|1685|
|Covered frames, unique by session and frame ID|1689|1684|
|Covered by multiple marks|36|1|
|Actual forward / cache / no encoding|983 / 681 / 25|1051 / 609 / 24|
|Published / current generation before close at publication|1664 / 1078|1660 / 1011|
|Cache rejection|354|365|
|Delivered / read source / action check source|397 / 397 / 397|402 / 402 / 402|
|Initial query source / closing discard|0 / 0|0 / 0|
|Changed RGB since previous frame / also a read source|71 / 71|72 / 72|

All conditions retain the original frames. H had 2 empty intervals, after `rpage04/s037` frame 46 and `rpage07/s041` frame 209. Both times the next call entered before a new capture started. Summing individual intervals gives 15778.0748 and 10982.1213 ms. Taking the union per session before summing gives 15724.7016 and 10979.4006 ms. These durations describe the extent of the marked intervals on the original traces.

**Supplemental attribution.** All 397 and 402 consumed sources were immediate successors of marks. Join those successor IDs to actual calls by source and separate them by call order:

|Call using the successor|H sources|H changed|P4 sources|P4 changed|
|---|---:|---:|---:|---:|
|Read still waiting at the mark|329|21|365|35|
|Immediately following read|68|50|37|37|

Every case in the first group involved a cache rejection in that same call. The next capture had already begun when the previous frame's cached result was rejected for its old source. Captures for the second group also started before the following call entered. Even with unchanged RGB, the original check requires a fresh source. A cache hit cannot replace it. Reducing the cap to 8 ms, increasing it to 16 ms or including other reads still covered these check sources.

## Original latencies

Cells show P50 / P95 in ms. Straddler residuals use 523 / 527 observations; other rows each use 528. Each initial query read used the first eligible capture. Stage quantiles cannot be added to recover a total latency quantile.

|Interval|H|P4|
|---|---:|---:|
|Previous source return to query|11.956 / 16.24887|6.99315 / 11.78179|
|Previous read end to query|0.49115 / 4.691805|0.45275 / 4.603555|
|Residual on the straddling capture at query start|4.6124 / 15.88922|8.2273 / 12.06685|
|Query to eligible capture start|4.5654 / 15.895955|8.25005 / 12.08402|
|Capture from start to return|15.85375 / 18.366975|16.46725 / 18.498995|
|Initial Reader forward|10.54285 / 11.256145|5.59205 / 6.70644|
|Query to first actual read|30.432 / 42.223965|30.1886 / 36.346365|
|Query to first dispatch|31.1472 / 72.31287|30.8957 / 68.234145|
|Query to open dispatch|36.4641 / 107.39997|35.2508 / 108.123945|
|Query to open return|57.79475 / 135.27561|58.4711 / 140.541375|
|Query to verified open acceptance|94.29025 / 176.19127|88.42775 / 169.73454|

H had 135 timely first dispatches and P4 had 156. Open dispatches were timely 81 and 96 times, with 0 timely open returns or acceptances. For the 24 revisions measured separately from replacement submission, each arm had 8 timely first dispatches and 0 timely verifications. First dispatch, open and acceptance keep separate endpoints.

## Research decision

Keep the current scheduler and checks for source, generation, consumption and commit. `V12` identifies some straddling captures and also covers many frames used for action verification. A future scheduling study should trace replaceable previews separately from actions awaiting verification, retain actual capture, instruction insertion, dispatch, receipt and read clocks, and compare first response, first valid post-action observation, stale reads, missed changes and total load.

This analysis moves no frame boundaries. Pausing could change the page, rereads, subsequent queries and shutdown. Neither coverage nor recorded waits estimate net speedup. This supplies no new closed-loop, open-world memory or language decision results.
