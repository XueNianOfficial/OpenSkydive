# Relay · When the next capture starts, is anyone waiting for the last one?

[简体中文](CAPTURE_DEMAND_PROTOCOL.md) · English · [Original page results](READER_PAGE.en.md) · [Session records](online/reader-page.jsonl.gz)

**Design for a retrospective analysis of sealed traces.** Across 528 H navigations, a capture was in flight at query start on 523 occasions. For P4 the count was 527. Median time from the preceding consumed source's return to query start was 11.956 and 6.99315 ms. This study asks a narrower question: using a pending read visible when the preceding frame returned, could we flag the very next capture that would straddle a new query? We also check which useful frames the same conditions would cover.

At `7f50eb9832deb067872645bfc5d7372cb3ab0be2`, use only the published `rpage01–24`, compressed archive SHA-256 `8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`. These sessions have been used for development and timing analysis. The rules below precede the new counts. No new captures, inference, inputs, reruns or latency forecasts.

## Two conditions visible at the time

1. Keep sessions separate. Convert decimal milliseconds exactly to integer nanoseconds. For every original frame `i`, take [`Frame.end`](../openskydive/studio/capture.py#L115-L133) as `T`, including frames never encoded. Check consecutive IDs and `start[i] ≤ T ≤ start[i+1]`. Keep the final frame without inferring a successor.
2. Each outer [`Instrumented.get`](../openskydive/paired/bridge.py#L92-L127) records `start` once. Recover outstanding calls from the start and end of `reads`. Entries in `rejects` are intermediate attempts blocked on old sources. Join them to that same call by `start, after, min_seq` and time range. Check non-overlapping calls and rejections before return. Stop reporting if a binding is missing or ambiguous.
3. Mark a return when `T` is strictly between a call's `start` and `end`, `i > min_seq` and `start[i] ≥ after`. Record ties with call endpoints separately and leave them unmarked. `V` marks only reads with `min_seq > 0`, made by [post-action verification](../openskydive/online/actor.py#L340-L380) in this version. `G` also marks calls with `min_seq = 0`. Check the correspondence with actual call sites. The conditions are nested.
4. Marking uses only the read entry, the fact that it is still pending, and the current frame's identity and times. Exclude the eventual frame consumed, final `boundary`, rejection or verdict, future query occurrence, pixels, layout, task and arm. Marks confer no source, generation, publication or consumption eligibility.

## Which original capture starts fall inside a wait interval?

Consider `h = 8, 12, 16 ms` independently for each mark, with `V, 12 ms` as the primary comparison. The interval runs from `T` to the earliest `U` among `T+h`, the next outer `get` entry, cache rejection, `issue`, `sent` and producer close initiation. Use events at or after `T`. Keep all tied reasons. Mark nothing at or after close. All original frames remain in the trace. Evaluate each interval against the original clock without propagating changes.

- A covered original capture satisfies `j > i` and `T ≤ start[j] < U`. Count marks, marks with a successor, marks covering at least one start, end reasons, interval lengths and within-session union duration. List covered IDs per mark and also deduplicate by session and frame ID within each condition and cap.
- For covered frames, count RGB differences from the immediately preceding frame, actual forward passes, cache hits, publication, publication in the current generation before close, rejection, delivery to a read, use as a consumed source and discard at close. Keep captures without observations. Also report the intersection of RGB changes and consumed sources, sources of original verification checks and sources of initial query reads. Flags may overlap. Coverage alone cannot justify deleting a frame.
- An original start may be covered by multiple marks. List all associations by frame ID and retain marks with zero coverage. The sum of individual interval lengths cannot stand in for total pause duration.

## Relation to first dispatch within 30 ms

Use 528 queries per arm. Follow the [existing source alignment](../openskydive/page_study/diagnostics.py#L18-L98) to locate the initial query read and the actual read immediately before it. Take that preceding read's real source `i` as the anchor. Verify `T ≤ previous.end ≤ q.start ≤ initial.start`, where `previous` and `initial` denote the preceding and initial query reads, respectively. The anchor is for retrospective attribution only. Count a primary match only when both conditions hold:

1. `i` is marked and the initial read entry of this query alone triggers `U`, strictly before `T+h`;
2. The capture immediately after `i` satisfies `start[i+1] < q.start < end[i+1]` and its start is covered by that mark.

Count additional intervening captures and straddling frames covered by other marks separately. Split all queries by whether their original first dispatch took strictly `<30,000,000 ns`. Keep original `q.start`, `get.start`, first dispatch, actual open dispatch and acceptance, and remaining time on the straddling frame. Absent dispatch and acceptance stay null and remain in denominators. Report observed wait, capture, first read and dispatch intervals separately with measured counts, P50, P95 and strict timely counts. Interpolate linearly at `(n−1)·p`.

Separate H and P4. Stratify by wave, first resume versus subsequent switch, and re-read for revision or displacement. Reconstruct 528 pairs by wave, layout, session position and query position. Show both, H only, P4 only and neither in each stratum. For H and P4 check the original timely first dispatch totals of 135 and 156, with 0 timely verified opens in each. Preserve any discrepancies in clocks, pairing, calls or original totals and stop drawing new conclusions.

## Limits

Prior work in the [fixed script](../openskydive/online/run.py#L154-L208) determines `q.start`. External instructions need not arrive that way. Actually changing capture timing would change the page, reads, subsequent requests and shutdown. Marking a straddling frame only identifies a timing relationship worth measuring. Keep the original query origin and all elapsed waits. Do not predict when a new frame or dispatch would return. Even a short pause could delay the next check, miss a change or impair preemption. All previous metrics, strict source requirements and default scheduling remain intact.
