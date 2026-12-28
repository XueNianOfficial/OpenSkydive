# Relay · Can a wait be verified if a row is missing?

[简体中文](SESSION_WAIT_RECEIVER.md) · English · [Schedule](SESSION_WAIT_PROTOCOL.en.md) · [Sequential decision and independent review](SESSION_WAIT.en.md)

**First `wait01` receiver: 61/61 artificial checks passed.** A transcript and a copy of it cannot expose a row omitted and renumbered in both. If the missing row was a violation after first qualification, the record could falsely support a launch. Preserve separate streams for board readings and guards before interpreting eligibility. An independent supervisor must retain the opening and closing digests for comparison with the decision history.

**Known limitation:** An [initial admission timeout](SESSION_WAIT_INITIAL.en.md) still lacks evidence for individual loop entries and the stop decision. A period of continued readings without any new cold checks can still produce `cold_limit`. This does not establish scheduled checking through timeout or prove that no session started.

## Three points of verification

|Stage|Record|Review|
|---|---|---|
|Opening|Study, SHA-256 of the [schedule](SESSION_WAIT_PLAN.json), manifest digest, monitoring origin and outer deadline for registration.|Reject a previous study, a different schedule or a changed origin. Event times are integer nanoseconds relative to monitor start.|
|Receiver shutdown|First and last timestamps, count, byte length and digest per stream; stop request, closure, reason and state of the sampler and reader thread.|Check that the sampler was alive at the stop request and reaped, and that the reader joined without error. Rows drained during shutdown retain their times and cannot influence an earlier guard.|
|Series seal|Receiver closing record, separate intent list, verified session receipt digests and timing bounds, and the original decisions for each wait.|Derive eligibility from raw numbers and match every event by time and ordinal. Require agreement on duration, first qualification, intent, later sessions and the first terminal condition.|

In the [original records](../openskydive/session_wait/streams.py), samples and guards each start at ordinal 1. Each item occupies a canonical JSON line with sorted keys, no extra whitespace and a final LF. Keep the readings as floats and timestamps and ordinals as integers. A short write, receiver error, omission, duplicate ordinal, reversal, duplicate key, ambiguous type, nonfinite number or incomplete final line precludes an intact record. Changing a reading changes the checked bytes even if the Boolean flags remain identical.

All three digests must come from a separate source before review. They can expose later changes to bytes **already recorded by the receiver**. Loss before initial numbering or simultaneous changes to the originals and every trusted digest remain outside this guarantee. Receipt times cannot identify the driver sampling instant or attribute device load.

## Where a wait starts

[Series accounting](../openskydive/session_wait/accounting.py) locates the earliest initial check satisfying both CPU and board conditions. Verify the last 15 CPU intervals and 30 continuous seconds of board eligibility, then check the board again before the initial registration. For each completed session, check the order of intent, creation, resume, exit, drain, closure, chaining and exit check. A tied row precedes the registration check. No new row may enter during the append. Report time from registration to creation and resume separately, along with the count of new rows visible by resume.

Save the previous duration and verdict at the exit check and again at the first guard. Distinguish an empty suffix, a single point spanning 0, and a missing probe. A fatal row before the first guard leaves the probe absent. Only rows strictly after the exit check count toward the new interval. Inspect every later row after reaching 30 seconds. The 60-second limit and the outer deadline are exclusive. A write that finishes too late still consumes its intent and forbids starting the next session.

|Terminal condition|Supported conclusion|
|---|---|
|`cold_limit`|No recorded check shows initial joint qualification. Continued checking through timeout remains unproven.|
|`first_stop`|The first recheck or registration was refused. Retain any written intent.|
|`handoff_stop`|The first terminal decision ends the wait. Include its elapsed time in the total.|
|`child_incomplete`|A registration passed but the next complete session is missing. Registration alone cannot establish whether it started.|
|`finish`|The inputs include 24 session summaries, 23 accepted handoffs and the final check. Actual supervision, events, models and scores need separate verification.|

This layer has no entry point for device access, system clocks, process creation or page interaction. Supplied session timestamps require separate verification against the real process tree and receipt chain. Only complete supervision can support an unlaunched suffix. Report the full interval, handoff waits and remaining time separately. Their difference cannot estimate model speed.

## Artificial results

Under [separate coordination](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8144598527), [25 receiver cases](../tests/test_session_wait_streams.py) and [36 accounting cases](../tests/test_session_wait_accounting.py) use only artificial bytes, readings, timestamps and process records in memory. Decisions were written by hand, independently of the sequential rule. Earlier boundary tests are kept separate.

The [approved run](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145004113) used one isolated CPython 3.12.13 process and the standard library. It ran once on 2026-12-28, completed the receipt at 09:17:20.731059 host UTC and exited 0. An independent byte check of the receipt and source manifest passed at 09:17:28.407411 before [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145482821). Planned, started and successful names matched in order. Failures, errors, skips, expected failures and unexpected successes were all 0.

|Category|Planned|Started|Passed|Examples of faults covered|
|---|---:|---:|---:|---|
|Receiver|25|25|25|Deletion followed by renumbering, truncation, short writes, changed numbers with unchanged flags.|
|Accounting|36|36|36|Inconsistent visible cursor, late registration, launch after a failed handoff, omitted interruption.|

There was no device access, historical data, host monitoring, model loading or browser. All session and process states were supplied artificially. Passing establishes the expected decisions on those cases. The counterexample with ongoing readings after checks stop was outside this manifest.

|Input|Identifier|
|---|---|
|Program revision|`8f08d1b9fa11c1726b7ac21bb8629e2bbd0d54a1`|
|Schedule file|`ae045d8830db8e11b9e3a4ab3859f7cf37391f9a7ed578ef8870c52b7b7ad78c`|
|Receiver|`593344229b225d7961781feeddd1e40420d3881954d235d4ad157aa339f9c84a`|
|Accounting|`41a3c051e00ce0ac660957b823748a837d3effb6eb33f6f115dca27da9da46ca`|
|8 sources and case manifest|`65e648a2ed81ea1447ba6d48eeaa77eb9ccdf33714cf55ad9b6d9e5079c8005f`|
|Case order|`2b518b890b4e8b7570e0b66a0d1bee7c2f6dd72b5f2f088afe0a68924ae8fc1c`|
|Local artificial result|`407dba56e9fd8ceb56deabc658e3badd6295ef8d8447de1d1a7e1d7319be8608`|
