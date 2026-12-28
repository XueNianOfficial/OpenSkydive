# Relay · What proves an initial admission timeout?

[简体中文](SESSION_WAIT_INITIAL.md) · English · [Schedule](SESSION_WAIT_PROTOCOL.en.md) · [Readings and guards](SESSION_WAIT_RECEIVER.en.md) · [Interruption and artificial results](SESSION_WAIT_CLOSURE.en.md)

**Static analysis.** The [review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145004113) raised two separate questions. First, a complete stream of board readings cannot show whether the check loop kept advancing. Second, before initial joint admission, a transient health violation has different consequences from one still visible at the next check. All examples here are artificial. No device or historical monitor record was accessed. These examples are outside the 61 artificial results for the first revision.

## Timeout, missing checks and shutdown

The [original loop](../openskydive/visit_study/admission.py) takes a CPU baseline, then reads a monotonic clock before each sleep. It breaks if `now + 1 s > 180 s` and continues on equality. It then sleeps, reads cumulative CPU counters, computes the adjacent difference, records the check under the lock and evaluates joint eligibility. At most 180 checks can run. The last loop test, timeout decision, stop request, reader exit and monitor closure are distinct events.

In the [first receiver revision](https://github.com/XueNianOfficial/OpenSkydive/blob/8f08d1b9fa11c1726b7ac21bb8629e2bbd0d54a1/openskydive/session_wait/accounting.py), `_prefix` uses the stop time or count. Suppose board readings continue every second. CPU eligibility still fails at second 30. No further check runs, and the receiver stops at second 180. There is no qualifying check and no intent. The counts, order, digests and stopping condition can all agree. Even truthful records cannot establish that checks continued as scheduled. These conditions alone cannot certify an initial timeout or prove that the entire series remained unlaunched.

Preserve a separate initial CPU anchor and, for each loop entry, its time, ordinal, visible cursor, decision to sleep, next CPU anchor and corresponding check number. Record the terminal decision separately for joint qualification, loop exhaustion, insufficient time before sleep and check failure. Review as follows:

|Question|Independent check|
|---|---|
|Was a check missed?|Match each continuation to one CPU difference and one cold check. The next loop entry must follow or coincide with that check. Each measured interval must equal the difference between adjacent CPU anchors.|
|Why stop?|At exactly second 179 there is time for one last sleep. Just 1 ns later the remaining time is insufficient. Exhaustion requires exactly 180 checks. Stop at the first joint qualification.|
|What if execution stalls?|Report maximum gaps between successive entries, samples and checks. Flag gaps over 3 seconds in checking and withhold proof of continuity. A process pause cannot count as scheduled observations. This additional limit concerns evidence of continuity only.|
|Does this change the original finding?|Keep the original exit, rule and first error. Missing or contradictory new evidence leaves verification unresolved. Time spent stopping and closing does not extend a qualifying interval.|

## Which events are fatal?

|Observation|Before initial joint admission|After joint admission|
|---|---|---|
|Utilization above 15% or free memory below 20,480 MiB, still healthy|Reset the board interval. Check the latest 15 CPU intervals independently.|Retain the reading during a child. Recheck the historical interval before the first launch. In later handoffs, reset before qualification and stop on a subsequent violation.|
|Free memory below 12,288 MiB or temperature at least 85°C|The row breaks the board interval. A healthy last row at the next check permits continuation. An unhealthy last row at the check makes that check fatal.|Inspect every row. Preserve the first fatal row even if the next one is healthy. Further handoff is forbidden.|
|Gap over 3 seconds between rows|Break the interval and exclude the first row after the gap. A check fails if the last row is older than 3 seconds.|Preserve the first observable gap or stale check and stop immediately.|
|Invalid format, clock conflict, sampler or reader failure|Stop and retain the last supportable prefix.|Same.|

Keep the row or guard number and detection time separately for the first anomaly and first fatal event. Report total rows received, rows visible at decision time, registration attempt, actual append, authorization, process creation and resume separately. A write crossing a deadline cannot authorize a launch. Missing process evidence supports neither an assumption that the process ran nor a claim that it had no effects.
