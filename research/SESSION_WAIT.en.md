# Relay · How long does each session handoff take?

[简体中文](SESSION_WAIT.md) · English · [Decision rule](../openskydive/session_wait/interval.py) · [Independent check](../openskydive/session_wait/review.py)

**`wait01` is a separate handoff design with artificial clocks only. No collection has taken place.** In the previous [force01 audit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143458679), the board had been continuously eligible for 30.8526889 seconds at the first launch check and only 5.0849989 seconds at the next. The 30 seconds before the last visible row overlapped 16.5412393 seconds of the previous process lifetime. Board utilization reset the interval on 6 rows. Host receipt times cannot identify the actual device sampling interval or the process responsible for load.

The earlier series stopped before launching session 2. Of 480 positions, 20 could be verified and 460 were never launched. Complete pairs: 0/12. The original failure stands. C and F cannot be compared. This design starts a separate series and leaves all request latencies intact. Base `ae2f83344f8e2e12d85d82f9698838f5a73766eb`; the old programs and default behavior are unchanged.

## Which row starts the clock?

Following the [handoff review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143475573), start each fresh interval at the first eligible row received after the preceding exit check. This excludes observations received during the prior session. Waiting only after the original check fails would let the preceding arm influence the next launch through the historical suffix. Starting over increases total overhead and cannot guarantee the absence of device sampling lag, cache effects or temperature differences.

- Keep the initial joint admission limit of 180 seconds. For the other 23 handoffs, take the exit check as time 0. Only rows strictly after that check count toward the fresh span. Keep the original span at exit for comparison. Distinguish an empty suffix from 1 eligible sample with a span of 0.
- Require utilization ≤15% and free memory ≥20,480 MiB. Before the first qualification, record every applicable limit violation and reset. Require at least 30 seconds from the first to the last row of a continuous eligible run. A check cannot add time since the last row. A gap or check age over 3 seconds, free memory below 12,288 MiB, temperature ≥85°C or failed external supervision stops the series.
- Use integer nanoseconds from a monotonic clock. Row times strictly increase. A guard tied with a row must see it. Keep the cursor of first qualification; any subsequent violation stops the series. Registration must start and finish strictly before both the exit check plus 60 seconds and the outer limit. A late write remains recorded and vetoes launch. Intent alone cannot prove a launch.
- The artificial program takes Boolean flags, cursors, exit boundaries and guards. It has no device, system clock, browser, model or real data interface. A real implementation must verify natural drain, handle closure, receipt chaining, raw monitor rows, order under the lock and complete supervision. These artificial checks alone cannot establish operational safety.

## How can a missing row be detected?

The [sequential rule](../openskydive/session_wait/interval.py) accumulates rows in order. The independent check partitions a separate monitor sequence into runs. It uses binary search to find the first row at least 30 seconds after the start of each eligible run. For every event, the cursor must equal the number of rows at or before that time. Compare all rows, the separate guard ledger and actual intents, then recover first qualification, each reason for loss and the first terminal event. A final cursor alone is insufficient.

Evidence boundary: this detects differences between records and holes left in the numbering. These copies cannot reveal a row lost and renumbered upstream before any copy was made. Future work must independently seal the initial ordinals, counts, digests and closing conditions. The decision table cannot supply the original stream.

Count each wait from the exit check through the terminal decision or end of registration. Where qualification occurred, report 3 parts: time before the qualifying run, its span through first qualification and time from then to the endpoint. Leave these parts missing if no qualification occurred. Failed waits still count toward the total; unreached rows remain empty. Report total series time, summed waits and the difference separately. That difference includes startup, sampling, work and shutdown and cannot be attributed to model time.

## Initial artificial check: 61/62, exit 1

2026-12-28 08:15 UTC: [coordination](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143924367), [scope](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143937639), [exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8143979845). Direct CPython 3.12.13 in isolated mode without site or bytecode, using only the standard library and 5 new files. All 62 cases started. [Order and boundaries](https://github.com/XueNianOfficial/OpenSkydive/blob/1b9cf28b1c50d6dd89066494669343ec25f41de4/tests/test_session_wait.py) passed 33/34; [independent evidence and totals](../tests/test_session_wait_review.py) passed 28/28. There was 1 error, with 0 assertion failures, skips or unexpected successes. The initial version ran 1 time.

`test_watch_cannot_ignore_outer_limit` raised `ValueError: terminal decision`. At 2 seconds after exit, row 43 and a guard hit the outer limit together. The row was visible first and had already stopped the interval. The fixture submitted a further guard and was refused before it reached the intended assertions. This case did not exercise a guard reaching the limit on its own.

Among the successful cases, 1 enumerated 64 violation masks at each of 1, 2 and 2.5 second intervals, for 192 artificial histories. Another checked 23 equally spaced handoffs: 33 seconds plus 3 ns each in a `23 × 48` second series. Both are constructed inputs. Neither estimates hardware acceptance rates, throughput or overhead.

|Initial material|SHA-256|
|---|---|
|Sequential rule|`538ea4192d256f31330f2a3da7386637b74c99dbf92317f511bb0c2804594c0c`|
|Independent check|`a307c8471e38e273831b79435cc2ba12a43ce85fdb430b44813a0b54060553ba`|
|Order and boundary tests|`ceceb101e2be8926c256d77df8263dca9dc35ab0e1a5be42cf2e88a285754ede`|
|Evidence and total tests|`5a0a38911a73a0368d9109a5aca96c08d056dfcca464a5aa5739c3cd2001ebb8`|
|Sources and case manifest|`1af172c384475d868539d8d38a0efcb5e45ae747b1e7cde85e2ada0c10123561`|
|Planned and actual start order|`5d206e712b1bad2fc8f33700bb5f3a19cc9a22329ed0436c344212839d8d4067`|
|Local original result with error|`5713c429219bc0b369d04d1ead208df000624a9b3fd218ee90d86eef92420d91`|

## Separately authorized artificial check: 65/65, exit 0

[Separate permission](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8144014357) covered just the revised standard-library examples. The revised suite ran once at 08:19 UTC, followed by the [exit report](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8144086718). Tested commit `5669cb90047b941c0559a315589cdb10ab023491`. Of the 5 files, only the [boundary tests](../tests/test_session_wait.py) changed. Order and boundaries passed 37/37; independent evidence and totals passed 28/28. Planned, started and successful case sequences matched exactly, with 0 failures, errors, skips or unexpected successes. The first error stands. The two passes overlap and cannot be added together.

|Input|Independent check|
|---|---|
|Last row 1 ns early, guard exactly at the limit|The guard stopped the interval without writing an intent.|
|Row at the limit, then guards tied or 1 ns later|Both ordinary checks and registration were refused. The original terminal state remained intact.|
|Guard 1 ns early, next row at the limit|The guard kept waiting; the next row stopped the interval.|
|Already qualified, registration checks at −1, 0 and +1 ns relative to the outer limit|Only the early registration was accepted.|

|Revised material|SHA-256|
|---|---|
|Revised boundary tests|`2c929778fa58cd8ecbce801eb11db8686693a35a5ff8e2adc96a211be7ce4d3d`|
|Sources and case manifest|`844ec75305537652b2f8e5312da6e833cbb467a5feaae457a581ba4609763515`|
|Planned, started and successful order|`45cf7bae3b14b442e4cee7071b767d3700ac8b57eecbd1d6fc740a1de3a617ac`|
|Local result|`d1f1e5441e7d45720f42219888421668694c55c81f9f35d650d6cd0ae8b944bc`|
