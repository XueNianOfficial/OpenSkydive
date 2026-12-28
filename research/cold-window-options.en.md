# Admission for a future series: which observations can count?

[简体中文](cold-window-options.md)

**Draft for review. No new collection requested.** The [interruption](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142516210) and [proposal for a bounded wait](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8142627584) raise a design question. The previous session can occupy part of the 30 seconds before a launch check. Even if waiting begins after exit, the wait can depend on the previous arm when the continuous interval can start before exit. The board record cannot identify the process responsible. The original 480 positions remain permanently assigned to `force01`. This draft grants no authority to backfill, retry or alter the original program.

## Three rules

|Rule|Which samples count|Cost and limitations|
|---|---|---|
|Original check|The last continuous qualifying interval in the entire history visible at launch|The first failed check stops the series. Rows received during the previous session can affect the decision.|
|Bounded wait only after a failure|Rows from the previous session can still count until the interval qualifies again|The original immediate launch remains possible. Waiting could systematically depend on the previous arm and affect the next arm's initial conditions.|
|Restart the interval after each exit|The first row must arrive strictly after the previous exit check. Apply the same rule to every subsequent session.|Each handoff requires at least 30 seconds of new observations. This excludes rows received during the previous session. Hardware sampling and driver buffering remain unobserved.|

The third rule is preferable. Record the original duration test at the exit boundary before starting a new interval, regardless of its outcome. This observation cannot replace the later launch check. Preserve its first failure independently. A later successful wait cannot rewrite the first decision. Report both decisions, reset conditions and wait length. Waiting lies outside the 10 seconds of scheduled requests. Report total series time and monitoring cost separately.

## Candidate rules for independent verification

1. Keep the original 180-second limit for initial joint admission. At each of the 23 later handoffs, require natural quiescence of the previous process tree, closed handles and a chained session receipt. The exit check sets the boundary. No overlapping sessions. Number each handoff separately and bind the previous receipt before registering any new launch intent.
2. Use only the prefix actually visible at a check. Stop the series on a gap over 3 seconds, reversed clock, conflicting cursor, lost monitor, failed health check, supervision fault or change of identity. Preserve the health requirement of at least 12,288 MiB free and temperature strictly below 85°C. Supervise only the owned job. Never identify, stop or adjust external processes.
3. If only utilization above 15% or free memory below 20,480 MiB prevents admission, record all violations and reset the interval. The next qualifying observation starts a new interval. Its first and last qualifying rows must span at least 30 seconds. Time from the last row to the check cannot extend the span. The original CPU condition applies to initial joint admission only. Any additional CPU screen would require a separate design change.
4. The proposed handoff limit is 60 seconds from the exit check. A launch must qualify strictly before that limit. Consume each opportunity once. Process new rows in order and record the first qualifying visible prefix and decision under the lock. Recheck the cursor, clocks, seals and remaining budget before launch. Check every new sample and stop if eligibility is lost, retaining the reason. A past qualifying interval cannot overrule a more recent disqualifying row.
5. Retain the actual check sequence on success or failure. Independently reconstruct each visible prefix, first qualification, first failure, violation counts, continuous interval, boundary and launch intent. Each handoff can succeed only once. A timeout or hard stop precludes a session ticket. Wait events cannot offset errors during measurement. Keep the original task, authority, generation, correctness, service and cost criteria.

The sum of the worst-case limits is 180 + 23 × 60 + 24 × 45 + 60 = 2,700 seconds. With the same outer margins, the worker would have 2,760 seconds and the booking 2,940 seconds. The 23 additional intervals alone require at least 690 seconds before considering sampling phase. These are budget calculations. No new session latency was measured. If an exclusive window is unavailable, retain the design without splicing separate runs.

## Checks with artificial clocks

The standard-library sketch `handoff_sketch.py` takes relative integer nanoseconds, visible row counts and Boolean conditions. **32/32** tests in `test_handoff_sketch.py` passed in one run, with no failures, errors, skips or unexpected successes. The tests used no monitor or task records, loaded no models and connected to no launch path. Here `accepted` means only that the arithmetic permits a handoff. Real locking, row visibility, handle closure, load and identity still require independent verification.

For example, put the previous exit check at 0 seconds, with one row per second before it. If all rows qualify, the original span is 32 seconds. Change just the row at −1 second to busy and the original span is 0 seconds. Hold subsequent inputs fixed. With the first new row at 1 second, the interval reaches 30 seconds at 31 seconds. Both histories produce the same subsequent decisions under the proposed rule. If a violation arrives between the first qualifying prefix and registration, retain that first qualification time and stop the series.

One of the tests enumerates 128 artificial histories. With one row per second, vary the violation flag at 1, 12, 28, 29, 31 and 47 seconds. Apply each of the 64 patterns to both prior histories. Deliberately delay final registration to 1 ns after 59 seconds. An independent reference scans windows of 31 consecutive rows and checks first qualification and the final decision. These counts depend on the constructed inputs and give no estimate of live probabilities or a recommended wait limit.

|Artificial outcome|Count|Reason|
|---|---:|---|
|Registration permitted|16|The interval and health requirements still held at registration.|
|Qualified, then revoked before registration|8|The row at 47 seconds broke the previously qualifying interval.|
|Timeout|104|No sufficiently long run of qualifying observations arrived before 60 seconds.|

Other cases admit a gap of exactly 3 seconds and stop for 1 ns more. Registration at 60 seconds fails even with an interval of exactly 30 seconds. Advancing the check clock without a new row cannot extend the qualifying span. Missing seals, reversed clocks, skipped cursors, duplicate registration and health failures all prevent acceptance.

|Artificial material|SHA-256|
|---|---|
|Interval rule|`fe33818716d58221a033841f84a4e2fdd89fdd4c951cbe838f1840a45a52f921`|
|Boundary tests|`d8e6365ec80273d43c34ff7aea8372f2b0da7d8cc7eef1c8c3001b31e7a36a32`|
|Local test record|`c3f1f66d7d756ae168fdbeb786b49afe2779104f6b18d20426bc1f3294042567`|

## Failure records

Keep the original collection exception, exit digest, final identity check and outer summary separate. Attempt each check independently in `finally` so a later error cannot replace the first. If the end check is missing, report that gap alongside facts already verified and fail the series. A new study requires a distinct name, schedule, source lock, directory and staged approvals. Its population must exclude the first session, monitor history and scores from `force01`.
