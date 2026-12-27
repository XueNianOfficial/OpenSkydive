# Relay · Attribution and clocks for action checks

[简体中文](CHECK_ROUTING_METHOD.md) · English · [Frozen protocol](CHECK_ROUTING_PROTOCOL.en.md) · [Capture demand](CAPTURE_DEMAND.en.md) · [Original page study](READER_PAGE.en.md)

This implementation note was fixed before running `route01`. It uses two published historical archives. Measurements on this page come from upstream reports. The worked example below uses synthetic data. Execution requires separate coordination. This page makes no new speed or accuracy claims.

## What the decision can see

On the original monotonic session clock, the [projection](../openskydive/routing/inputs.py) supplies the [scanner](../openskydive/routing/marker.py) only the events below. Original decimal milliseconds convert exactly to integer nanoseconds. Outer `get` calls start at 0 and captures at 1. Both reset at session start.

|Event|Visible fields|Purpose|
|---|---|---|
|`Enter`|`at, call, after, minimum`|Start a read. `after` is the original time constraint and `minimum` the original frame minimum.|
|`Leave`|`at, call`|End a read. A cache rejection leaves the same call pending.|
|`Real`|`at, seq, start`|Update the last source after a real forward has signaled publication.|
|`Close`|`at`|Stop marking from this instant.|
|`Probe`|`at, stage, seq, start`|Use the returning frame at `T`. At encoder entry `E`, use the original `entry_seq`.|

A cached publication never counts as `Real`. Even if the generation was stale when a real prediction signaled, the signal still identifies the latest published real forward. Eligibility for consumption is checked separately. In-flight and unpublished results never enter this state. On a tie with a state change, keep the preceding call and source IDs for inspection, assign `tie` and give closure precedence. Simultaneous probes alone do not cause a tie.

The primary `E/risk` condition requires `seq > min_seq > 0` and `start ≥ after` at entry while a call is pending. The latest published real source must also satisfy `p.seq ≤ min_seq` and `p.start ≥ after`. The original reader still checks generation, closure and latest publication. `E/all` includes the other eligible checks. `T/risk` and `T/all` evaluate at capture return. All decisions precede use attribution and aggregation.

## From marks to actual use

The [join](../openskydive/routing/join.py) uses session, outer call and frame ID. For `frames[i-1]`, `T.at` is the return of frame `i`; `E` can be absent. `encoded` maps an entry to its final encoding frame. `entry` maps that frame back to its entry. Preserve direction. `observation.source` identifies the true prediction source, which can be earlier on a cache hit. `source_call` identifies the original consumer of this image. `rejected_by` identifies the call that rejected a delivered frame.

For example, if the encoder entered on frame 5 and encoded frame 6, the entry class contributes only to same-ID matches for frame 5. In a separate `final` table, frame 6 inherits that class. Compare the RGB of frame 6 to the preceding capture. If frame 6 lacks a matching entry, even an inherited `risk` leaves its same-ID `E/risk` rejection classified as `no_entry`.

Match each rejection by `start, after, min_seq` and the requirement that the call is still pending. A `hit` requires both the same call and the same frame. `different_call` means the condition selected the frame for another call. Otherwise retain the observed class. `calls_with_hit` counts calls with at least one hit. `calls_all_hit` requires every rejection in the call to match. Count cross-call errors against actual rejection owners. A later call consuming the frame cannot count as a hit for this call.

## Checks and intervals

Separate `open, page, save`. The first check uses the pre-action frame for `min_seq`, or the draft frame for a save. Each `wait` advances the minimum to the latest consumed ID and keeps the original `sent`. Interrupted saves without checks remain in the action denominator with `null` times. Retain only action type, clocks and frame uses for saves. Do not reassess contents, Receipt or memory.

|Field|Definition for each check|
|---|---|
|`first`|First capture satisfying the sequence and capture start requirements.|
|`available_before, at_entry`|Eligible returns strictly before entry and returns tied with entry.|
|`first_later`|First eligible return strictly after entry. It can follow the exit or be absent.|
|`first_live`|First eligible real publication with the same source and frame, current generation and open signal, no later than read completion. It may precede entry.|
|`source, skipped`|Consumed source and number of eligible frames from `first` up to, but excluding, that source.|
|`rejections`|Indices in the original rejection array. Keep repeated rejections within a call.|
|`marked`|Original frame IDs marked for this pending call under each of the four conditions, regardless of later consumption.|

`first_frame`, `first_later_frame`, `skipped_frames` and `read_frame` count occurrences by check. Their `same_source` and `same_rejection` refer to the call observed at `T`. Separately, `first_supplied`, `later_supplied` and `first_live_supplied` compare against the current check's actual source. `changed` compares the full RGB digest with the preceding frame within a session. The first frame lacks a predecessor. Counts can overlap.

For each condition, `candidates` groups the call pending at the probe by action kind and check position. `calls` counts calls with at least one mark; `n` counts marked frames. A check can own several frames. Marks, original forwards, cache uses, consumption, rejections and other columns must each sum to the corresponding condition total. The independent check looks up the read interval directly without using the recorded call ID to assign ownership.

Measure each action from `issue` and `sent` to the first check's `publication`, first `read` and final `verdict`. `sent` is dispatch return. Query `submitted`, `start`, `revision` and `end` are session stamps. `first_issue` and `accept` are durations from the original `start`. Timeliness requires strictly `<30 ms`. Each distribution retains total, measured, timely and P50/P95 over measured values. Do not add intervals or quantiles across rows.

`before` is the pre-navigation image or the draft captured during a save. An interrupted draft never counts as a verification image. Query `source` identifies the input to the first proposal. `first_proposal` and `ready` are the session stamps for proposal completion and dispatch readiness. When a reread occurs, `reread_call` and `reread_source` identify its outer call and actual image. A `revision` replaces both version and proposal. A `displacement` changes only the image. The first action must use the new image after a reread. Each subsequent action must use the preceding action's last check. The original `to_open_issue` and `to_open_return` durations start at the original query. Separately measure replacement dispatch and acceptance from revision submission, using only queries with a navigation revision.

`blocked_at` records when [Actor.eligible](../openskydive/online/actor.py#L289-L311) blocked the original observation as `obsolete` or `changed_view`. It is null without a reread. `ready_checks` records successful eligibility checks in navigation action order. Check versions, observation generations, consumed frames, dispatch goals, applied events and the final window. Use the upstream navigation answer without reconstructing saves or bookmarks. These joins and clock checks follow marking. The marker receives no information on why an observation was invalidated.

Independently check 14 distributions from the [upstream clock table](CAPTURE_DEMAND_TABLES.md). Measure from the original query to capture start, return, prediction, publication and consumption for the first read, then to first proposal, readiness, first dispatch, open dispatch, open return, acceptance and end. Also measure replacement dispatch and acceptance from revision submission. Check coverage, P50, P95 and counts `<30 ms` for each. The first read follows the first proposal's input; a reread never resets the query origin.

## Synthetic counterexample and independent checks

In the [worked example](../tests/test_route_reference.py), frame 6 starts at 50 ms and publishes at 58 ms. The first check reads at 59 ms and records `wait` at 60 ms. The next `get` runs from 61 to 89 ms. It keeps `after = 49 ms` and advances the frame minimum to 6. Frames 7 and 8 enter at 66 and 76 ms. The same read rejects their cached predictions at 69 and 79 ms and consumes frame 9. Each mark precedes rejection by 3 ms. Rejection-to-read times are 20 and 10 ms. Move only the call entry to 67 ms and frame 7 now enters with no pending read. Hits fall from 2 to 1 while calls with any hit remain at 1. This example checks counts and boundaries.

Both input digests are checked before decompression. The [independent lookup](../openskydive/routing/lookup.py) enumerates original calls and real signals at each instant and reconstructs frame usage, checks and clocks. The [independent summary](../openskydive/routing/reference.py) recomputes full records and strata using `Decimal` and compares types, fields, order and values. Neither imports the scanner, attribution code or upstream window analysis.

Upstream reported that H/P4 each had 692 navigation checks, all consuming the first eligible frame. Saves had 615/618 checks including 399/402 `wait` results. This study checks those denominators. Even complete identification of the 354/365 historical rejections cannot establish a navigation speedup. Continuous capture, verification, commit and scheduling defaults remain unchanged.
