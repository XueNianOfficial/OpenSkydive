# Can two matching locations rule out stale frames?

[简体中文](PULSE_SOURCE_PAIRS.md) · [Analysis plan in Chinese](PULSE_SOURCE_PAIRS_PROTOCOL.md) · [Code](../openskydive/reencode/source_pairs.py) · [Window records](pulse_source_pairs.json.gz) · [Counterexample tests](../tests/test_reencode_source_pairs.py)

**No.** Across 960 windows from [Pulse05](PULSE_CONSUMPTION.en.md) and [Pulse06](PULSE_REENCODE.en.md), accepting the first uncached localization left 227 wrong first proposals. Requiring two distinct captures to agree left 188. The 39 avoided errors all turned into no result, as did 447 strict hits. All 174 first pairs arriving before 30 ms were wrong. The comparison fails the agreed criterion of no wrong pairs and no decline in strict or timely first hits in any group. We retain the existing defaults. No actions were authorized.

## Replay

The previously published C streams cover 24 formal Pulse05 requests and 96 Pulse06 requests. The eight windows per request are correlated. Applying three filters to one stream adds no independent observations. These are three known layouts with a Search icon alternating between two locations. No novel layouts, revised commands or real actions were tested.

1. Each request starts at its first actual subscription read. Warmups, coalesced publications and unread tails cannot supply extra evidence. `raw` keeps every proposal except missing. `single` retains uncached open proposals with identical source and delivery sequence numbers. `pair` additionally requires a strictly increasing source number and agreement with the previous such read on generation, goal and exact coordinates. A non-open or conflicting read clears support. Matching caches cannot add evidence. Three matching sources retain the last two.
2. The filter sees only these identities and routes. It processes each complete stream before scoring, without window resets. No ACKs, clocks, layouts, arms, boundaries, pixel labels or image digests enter the filter. A later correct proposal cannot erase a first error.
3. Score the first retained localization completed in `[ack, until)`. Each axis must be within 16 px of the target center. Strict credit requires both the original encoding capture and the delivered frame of that proposal to start at or after ACK, return within the window and match the public pixel state. We check the original grid at the 0.5 threshold, generation zero, publication, observation of the latest result, actual retrieval and localization. The strict upper bound is `t + 1 ns < until`. A timely strict result must finish less than 30 ms after ACK. ACK is an offline scoring boundary. Physical display time is unknown.

Across the full streams, 15,196 actual reads yielded 1,529 singles and 449 pairs. One unread tail in `c47-C-priority` is counted separately. Of 2,959 in-window proposals, 899 were wrong. All 899 had the opposite public source pixel label. The original capture had already returned before ACK in 787 cases and straddled ACK in 112. Allowing later hits gives 815 windows with any strict hit, including 312 under 30 ms. The first-proposal evaluation below counts each window once.

## First retained outcomes

Each cell gives **strict / correct but non-strict / wrong / absent** and the timely strict count in parentheses. The last column requires both supporting reads of the first pair to be strict in the same window. Durations of 40 and 75 ms are nominal. The recorded end time defines the actual right boundary. Pulse05 compares paced and priority modes. Pulse06 retains its A, S, F and R arms.

| Batch and arm | ms | Windows | raw | single | pair | Both strict |
|---|---:|---:|---|---|---|---:|
| 05 paced | 40 | 48 | 1/2/44/1 (0) | 22/2/11/13 (3) | 0/0/0/48 (0) | 0 |
| 05 paced | 75 | 48 | 0/10/38/0 (0) | 37/11/0/0 (18) | 0/0/0/48 (0) | 0 |
| 05 priority | 40 | 48 | 0/6/42/0 (0) | 41/6/0/1 (26) | 0/0/0/48 (0) | 0 |
| 05 priority | 75 | 48 | 0/9/39/0 (0) | 39/9/0/0 (21) | 0/0/0/48 (0) | 0 |
| 06 A | 40 | 96 | 0/7/89/0 (0) | 89/7/0/0 (42) | 0/0/0/96 (0) | 0 |
| 06 A | 75 | 96 | 0/14/82/0 (0) | 79/17/0/0 (40) | 0/0/0/96 (0) | 0 |
| 06 F | 40 | 96 | 0/4/92/0 (0) | 43/4/48/1 (6) | 6/0/48/42 (0) | 2 |
| 06 F | 75 | 96 | 0/16/80/0 (0) | 80/16/0/0 (36) | 96/0/0/0 (0) | 80 |
| 06 R | 40 | 96 | 0/5/91/0 (0) | 29/5/62/0 (16) | 5/0/62/29 (0) | 0 |
| 06 R | 75 | 96 | 0/19/77/0 (0) | 77/19/0/0 (37) | 96/0/0/0 (0) | 77 |
| 06 S | 40 | 96 | 30/10/54/2 (23) | 37/10/47/2 (26) | 0/0/19/77 (0) | 0 |
| 06 S | 75 | 96 | 0/2/94/0 (0) | 34/3/59/0 (9) | 2/0/59/35 (0) | 1 |
| Total | — | 960 | 31/104/822/3 (23) | 607/109/227/17 (280) | 205/0/188/567 (0) | 160 |

All 393 first pairs used distinct capture IDs with matching public RGB digests. The 205 strict confirming reads arrived +34.0109 to +75.2634 ms after ACK. Both reads were strict for 160 of them. In the other 45 the earlier capture straddled ACK and already gave the correct position. Of 280 timely strict singles, 204 became absent and 76 were delayed beyond 30 ms. No two eligible successive direct reads agreed in Pulse05 or Pulse06 arm A, so those groups abstained throughout.

Among 188 wrong first pairs, the second capture had returned before ACK in 90 cases and straddled ACK in 98. The earlier proposal finished before ACK in 187 cases. The unfiltered stream eventually delivered a strict hit in 149 of the 188 windows. In the exception, `r49-F` window 6, **both proposals finished after ACK**. Capture #39 ran from −24.0419 to −4.2297 ms and proposed at +1.1720 ms. Capture #40 ran from −4.1890 to +12.9260 ms and proposed at +18.1028 ms. Both gave the previous location (144, 176) while the current center was (365, 275). Even a retrospective restriction to decisions completed after ACK would retain this pair.

## Exploratory comparison of identical read histories

After scoring, we grouped the 393 first pairs by the exact sequence of `Read` fields from the start of the subscription. There were 292 distinct prefixes. Six groups covering 35 windows contained both strict and wrong first pairs. This diagnostic does not change the filters. Window numbers below start at one.

| Request and window | Target center | Capture #30 relative to ACK, ms | Proposal #30 from request origin, ms | From ACK, ms | Outcome |
|---|---|---|---:|---:|---|
| r33-R window 1 | (336, 271) | +16.1240 to +33.7346 | 597.9260 | +38.6475 | Strict |
| r59-R window 2 | (337, 178) | −15.6851 to +1.3133 | 549.6715 | +5.3022 | Wrong |

Both requests used layout 7654, 40 ms and arm R. All 14 reads from #17 through #30 match on sequence, source, generation, cache flag, goal, type and coordinates. Both #29 and #30 proposed (336, 272). Tests also compare every original and delivered RGB digest and every cell and score of the source grids across these prefixes. They match. **The clocks differ.** At this decision point a deterministic rule seeing just these identical fields cannot distinguish the cases. It can abstain on both or wait for another observation. The example leaves open the value of observable timing, additional signals and later frames.

## Reproduction and scope

```sh
python -X utf8 -B -m openskydive.reencode.source_pairs
python -X utf8 -B -m pytest -q tests/test_reencode_source_pairs.py
```

The first command uses only the Python 3.12 standard library. It verifies the compressed input digests, parses decimal milliseconds into exact integer nanoseconds and compares the reconstructed canonical JSON byte for byte after decompression. Tests compare the first strict source, timestamps and all wrong proposals against the two original reports. A separate join over adjacent direct reads checks selections. `runs[].windows[]` records ACK, end, first selections and every in-window event. `events[].support` includes the previous read, even if outside the window, and whether its RGB digest agrees. Timestamps use integer nanoseconds from each request origin. `exploratory_pair_prefixes.mixed` lists every conflicting prefix group by request and window.

```sh
python -X utf8 -B -m openskydive.transient.consumption_archive --git
python -X utf8 -B -m openskydive.reencode.archive --git
```

These upstream checks also require the project dependencies and collector history. On Linux, the original renderer used Noto Sans CJK Regular in place of the Windows font for checking button centers only. The independent replay uses no fonts. Original images, process supervision, model weights and device clocks were not independently verified. This analysis ran no new inference or dispatch and makes no claim about action completion.

Supplementary archive SHA-256 `bf5cbcecba6b85e4114f580513ce6ca73007618b0a0cd7c6976e54a303aa6706`.
