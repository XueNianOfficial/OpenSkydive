# Relay · Can we recognize a waiting action check at encoder entry?

[简体中文](CHECK_ROUTING_PROTOCOL.md) · English · [Previous evidence](CAPTURE_DEMAND.en.md) · [Page study](READER_PAGE.en.md)

`route01` is a separate retrospective analysis design. Its sole inputs are the published `rpage01–24` and `capture-demand01` archives. This document is frozen before computing new results. It covers no new collection, inference, latency simulation, live intervention or device authorization. Keep continuous capture and all publication, verification, version, cancellation and commit checks.

## Why encoder entry?

Of the immediate successors covered under the earlier 12 ms condition, H had 329 and P4 had 365 that supplied the very action check waiting at the mark. Only after those captures began did the same call reject the preceding cached observation. Another 68 and 37 successors supplied the following check. A fixed pause would touch both groups.

The [actual encoder](../openskydive/duplex/streams.py#L938-L1007) can attach the previous real prediction to a new capture. Even when the time requirement holds, the [reader](../openskydive/paired/bridge.py#L92-L127) still requires a source sequence above the minimum. After a `wait` verdict, [verification](../openskydive/online/actor.py#L340-L380) keeps the original dispatch return time and advances the minimum ID. We ask how many rejections had recognizable source conditions before the current cache decision and future outcomes, and which conditions also mark frames that already received a real forward.

## Fixed inputs and clocks

- Source revision `bd1917488875601b5cb7cb8591e82340c0d2e282`. [Page archive](online/reader-page.jsonl.gz) SHA-256 `8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`; [demand archive](online/capture-demand.jsonl.gz) SHA-256 `c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a`. Do not rerun previous analyses, experiments or replays. Check only shared fields, required provenance and original denominators.
- Order each session separately in relative integer host nanoseconds. Convert the original decimal milliseconds exactly. Each outer `get` has one entry and exit. Rejections remain in that call. Require unique attribution by `start, after, min_seq` and interval containment. Never split a rejection into another outer call.
- `T` is the full return of each original capture and `E` the [actual encoder entry](../openskydive/paired/bridge.py#L56-L90). At `E` inspect only the frame identified by `entry_seq`. Require the preceding final encoding ID to be strictly below `entry_seq`, which must be at most the current final encoding ID. The entry frame must already have returned. Retain captures without entry, replacements after entry and encodings without publication. Stop on missing entry IDs, inconsistent ordering or ambiguous attribution. Never substitute the final ID for a missing entry ID.
- [Publication](../openskydive/paired/publication.py#L24-L45) requires an actual signal. Check the recorded receipts against consumption, rejections, generation, source and close frame by frame. A cache hit does not advance the latest real source. Bind all checks in original action order and retain original `issue`, `sent`, `get` and verdict times. `sent` means dispatch returned. No independent host timestamp in this archive establishes browser input receipt.

## Mark only from events visible at the time

Feed outer read entries and exits, published real forwards and close in clock order. At each `T` or `E`, expose only strictly earlier events, the current frame ID and its capture start. A coincidence with an entry, exit or real publication is `tie` and unmarked. At or after close use `closed`, taking precedence over ties. The marker cannot receive pixels, cache outcome, current output, final source, final generation, read result, final `boundary`, check index, later actions, target, arm or layout. A mark can flag a candidate to retain. It cannot authorize consumption.

|Disjoint class|Rule|
|---|---|
|`idle`|No outstanding read. A possible preview whose safe removal is unknown.|
|`early`|A read is pending but this frame ID is at most `min_seq` or capture started before `after`.|
|`read`|Both requirements hold and `min_seq = 0`. This includes drafts and queries. Retain them.|
|`check`|Both requirements hold with `min_seq > 0`, excluding the case below.|
|`risk`|Action check candidate whose latest published real source `p` meets `p.seq ≤ min_seq` and `p.start ≥ after`. Reusing that source cannot meet the sequence requirement.|

The primary condition is `E/risk`. Ablations use all check candidates at `E`, `T/risk`, and all check candidates at `T`. For the latter two, the preceding forward may still be in flight. Use only published sources. Join replacements and eventual reads only after marking. Unresolved ties remain in the overall denominators.

## Primary counts and failure conditions

1. For every historical cache rejection in H and P4, check whether the primary condition marked the **same outer read** and **same frame ID** in the same session. Record hits and misses, cross by `T` and `E`, and retain reasons. Denominators are 354 and 365 rejections. Also deduplicate by affected outer call and separate multiple rejections in one call. Keep these 719 rejections separate from the previous study's counts of consumed successors.
2. For all four conditions count marks, same-call rejections, different-call rejections, actual forwards, cache hits, no encoding of that ID, live publications, consumed sources, changed frames and changed consumed sources. Separate sources consumed by the same or a later call, checking for earlier calls and unexplained gaps. Marked real forwards represent work already performed. Cache reuse need not occur. A `risk` mark alone does not predict rejection.
3. For every capture class at `T` and entry class at `E`, report consumed sources, action check sources, initial query sources and RGB changes. Also attribute each **actual encoding frame** to its entry class. Count replacements after entry, unencoded changes and unread changes separately. Never transfer an entry image's change flag to its replacement. Report subsequent reads and changes under `idle` explicitly. A lack of current demand cannot establish that a preview may be dropped.
4. Bind each action and check position in order. Separate `open`, `page` and `save`, and initial checks from checks after `wait`. For saves retain only historical action type, clocks and frame uses. Do not reassess content, Receipt or memory. For every check identify the first raw capture meeting only `seq > min_seq` and `start ≥ after`, the first eligible return after entry, and the actual source. Separate images already eligible at entry. Retain skips, cache hits, rejections, hits, changes and non-use.
5. For each action record time from `issue` and `sent` to first real same-generation publication, first consumption and final original verdict. First publication must also meet the first check's original time and sequence restrictions, have identical source and delivery frame and be current and open at publication. It may precede read entry. Also report time from read entry to consumption, rejection to consumption in the same call, mark to rejection, and whether the next capture had started or finished at rejection. Retain all missing values. Timely means strictly `<30 ms`. Use measured values for quantiles with `(n−1)·p` interpolation.
6. Separate H and P4, then stratify by wave, layout and session position. Retain all 48 sessions, 13875 frames and 11647 real forwards. There were 2459 and 2462 reads, including 1307 and 1310 action checks and 528 initial query reads each. Check the original 135 and 156 timely first dispatches and 0 timely open acceptances per arm. Use original clocks and keep query origins fixed. For every rejection retain frame indices for prior publication, mark inputs, original cached source, rejection and final read. Original vectors and full records remain accessible by joining both inputs on session and sequence.

Check the ordered scan against an independent point lookup and compare integer timings and quantiles using `Decimal`. First exercise synthetic counterexamples for ties, substitutions, frames available before entry, stale sources, cross-call attribution, capture after rejection, closure, missing records and isolation from future data. Stop and preserve discrepancies if digests, provenance, clocks, denominators or independent checks disagree. Do not adapt conditions after seeing results. Consider a separate small study of forcing real encoding of the same frame only if the primary condition covers every historical rejection in each arm with no cross-call misattribution. Meeting this condition cannot bypass existing checks or directly change scheduling.

## What remains unknown?

Earlier encoding could alter the next capture, the number of `wait` results and the phase of later commands. A static mark cannot establish that one extra forward saves a frame. External command insertion, actual receipt, first response after a switch, missed unsampled changes and new total load require a separately frozen live comparison. The six layouts have already been used and cannot count as blind tests.
