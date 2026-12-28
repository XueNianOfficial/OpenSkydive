# Relay · `wait01` from receiving a reading to releasing a launch

[简体中文](SESSION_WAIT_CONTROL.md) · English · [Schedule](SESSION_WAIT_PROTOCOL.en.md) · [Receiver](SESSION_WAIT_RECEIVER.en.md) · [Initial admission](SESSION_WAIT_INITIAL.en.md) · [Scope of supervision](SESSION_WAIT_CLOSURE.en.md)

**`control01` passed 90/90 artificial cases in one run. The receipt was independently verified.** This stage connects the original readings, loop, guards, intents and handoff to the launcher. The caller supplies clocks, sinks, external checks and a session function. Artificial inputs cover only these interfaces. They establish no device observations, process tree findings or paired effects.

## When a row becomes visible

The [pipe reader](../openskydive/session_wait/pump.py) accepts a sampler already owned by the caller. Each line must be complete and contain board utilization, used memory, free memory, temperature and power, in order. Invalid numbers, out-of-range values, truncation and extra columns are rejected. Malformed input stays in private local diagnostics.

In the [receiver](../openskydive/session_wait/control.py), rows, loop entries, guards and intents share a lock. Take the monotonic time and serial under the lock and append the original values before deciding. Guards record the full prefix visible at their timestamps. A row may arrive first and a subsequent guard may have the same timestamp. A row arriving after an equal-time guard violates the specified order and halts the series. The hardware observation time and waiting time in the pipe outside the lock remain unknown.

Read cumulative CPU outside the lock. Record each pre-sleep time, visible row count and decision to continue. The final check and terminal decision share a lock acquisition. Their timestamps may differ, but their visible row counts must match. When sleep is refused, compare the final loop entry with the decision instead. Freeze the prefix and review it outside the lock. Once a check grants joint admission, all subsequent rows are subject to the health rule, including arrivals during review. The original criteria remain 30 seconds of continuous board eligibility and 15 qualifying CPU intervals at the end.

## From registration to launch

|Operation|When it takes effect|What survives failure|
|---|---|---|
|External checks|The [handoff loop](../openskydive/session_wait/transfer.py) checks the prior receipt and revision outside the lock, then rechecks under the lock.|A fatal row arriving first ends the wait. A late guard cannot append a second decision.|
|Registration check|Under the lock, check current readings, health, observed resets, time remaining, sampler and external faults.|Reasons and cursor. No fabricated completion time for an unwritten intent.|
|Intent append|Append position, prior receipt, cursor and check time. On return, observe completion time and separately record the complete intent.|A late append still consumes the position. A short write preserves the available bytes and invalidates the record.|
|Release to launcher|Allow one release for an accepted registration. Record release time, visible row count, sampler status and available budget separately.|Loss of health, monitoring or budget after registration causes a recorded refusal. No ticket or directory is allowed.|
|Actual creation|The launcher separately attests issuance, directory creation, start of the creation call, suspended return, Job membership and resumption.|Release alone cannot establish process creation or task completion.|

For subsequent handoffs, count only rows after the previous exit check. If a violation arrives during external validation after the first qualifying prefix, that row immediately ends the wait. A later validation failure retains its own time, position and cursor without changing the terminal cause. Loss of identity, a seal or supervision still precludes a claim that later positions never launched. A valid check followed by an append ending at second 60 or the outer cutoff retains the intent and forbids launch. Active sessions no longer need to remain idle after registration. Report intervals to creation and resumption and the intervening readings separately.

Each exit check freezes the board, guard and operation digests under the lock along with the verified session and its admission history. The first position carries the initial loop; each later position carries its own handoff. External storage follows the historical probe and precedes the next registration. The final write precedes the finish check. If both the probe and the write fail, retain both faults. A damaged or missing suffix permits review only of the surviving prefix. Never fill in a terminal decision.

## Independent review

The [record review](../openskydive/session_wait/operations.py) starts from 8 separately retained fingerprints: opening, capture, receiver closure, initial loop, session evidence, operation journal, original board stream and original guard stream. Reconstruct objects from canonical bytes and reject extra fields, duplicate keys, ambiguous numbers and trailing data. Recompute initial admission and handoffs, then check every write, release, chain append, final CPU reading, stop and closure in order. Each directory must correspond to a release. Each ticket must be issued at or after release and strictly before the outer registration limit. For a linked session, issuance must also precede or coincide with the start of the creation call. Without a complete receipt the latest verifiable endpoint is the request to stop reception.

|Example|Established facts|Evidence still needed|
|---|---|---|
|An intent finishes writing too late|Position consumed, no release.|Outer integrity and directory review.|
|Released but directory creation failed|Release recorded, no complete session.|The position remains unknown. A claim that later sessions never launched still requires complete supervision.|
|Rows remain in the pipe after stop|Drain rows count toward the receiver total and retain their timestamps.|They cannot supply missing observations before stop.|
|Sampler exits early or receiver fails to join|Shutdown failed.|This cannot establish full supervision or an unlaunched suffix.|

Only the owned sampler receives a normal stop request. On Windows, require a live sampler before the request, a successful stop request, exit code 1, end of stream, confirmed receiver exit, a closed pipe and no errors throughout. Interrupted thread startup or unknown thread state precludes closing a potentially active pipe or accepting a seal. An expected exit code cannot rule out a simultaneous natural exit with the same code.

Control records can check facts only after reception and numbering. Loss before numbering, or simultaneous replacement of every trusted digest and the original streams, cannot be recovered this way. Job supervision, task verification, model replay, real timing and the comparison of both arms remain separate stages.

## Artificial checks and results

All clocks, host readings, sessions and processes are artificial. One thread supplies events in the specified order to in-memory byte streams. A manual pipe and a thread double exercise shutdown. Real thread scheduling, operating system buffering and file durability remain untested.

|Module|Passed/planned|Examples|
|---|---:|---|
|[Order and handoff](../tests/test_session_wait_control.py)|43/43|All 24 sessions, 23 waits, overruns around registration, digests frozen at exit, eligibility lost during external checks and attribution of late errors.|
|[Independent review](../tests/test_session_wait_operations.py)|31/31|Contradictions in cursors, times, intent, release or partial directories after recomputing outer digests. Missing and duplicate releases also use renumbered journals.|
|[Pipe and shutdown](../tests/test_session_wait_pump.py)|16/16|Format, truncation, normal drain, premature exit, failed stop, unconfirmed receiver exit and multiple shutdown failures.|

Manifest of 14 files `b480a805261ced34547b58fbde08c413807ea43d28566cae053faa78211c2b61`; 90 ordered names `c5b6ffdda4e4a18182ea72523a791567e28979542e258427602c258662c6d7c2`.

### What the artificial traces established

|Event|Expected facts confirmed by the assertions|
|---|---|
|Complete path|The first eligible reading arrived 1 second after each exit. The required span was reached 30 seconds later, followed immediately by registration. The 23 waits totaled 713 seconds. The old suffix failed at every exit and passed at every probe. The fixture specified this arrival order.|
|New row after the initial decision|The decision saw 31 rows. Row 32 lost health during review outside the lock. Later readings recovered, but the first release was still refused. Changing the decision cursor to 32 and recomputing digests still failed the check for equal visibility under the lock.|
|Late registration|A registration at second 59 finished writing exactly at second 60. The intent remained recorded without a second release. A ticket issued 1 ns after the creation call for a linked session was also rejected.|
|Late validation failure|After qualification, an unhealthy row arrived during the external identity check. The row ended the wait, the identity error was retained separately, and there was no intent for the next position.|
|Multiple shutdown faults|Waiting for the sampler failed, the drain found a torn row, and capture failed. All 3 errors survived with the wait error first. Without a confirmed receiver exit the pipe stayed open.|

### Single execution record

2026-12-28 UTC: [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8148115134), [approval and preceding exits](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8148387930), [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8148487237), [release](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8148502844). Tested commit `779ed96c56aaeeca5c2457072dcf9089ff3799d6`. The host finished writing the receipt at 11:18:41.843701. Independent read-only review passed at 11:18:47.651361. Both processes exited 0. Started and passed names matched the plan in order, with 0 failures, errors, skips, expected failures, unexpected successes or blocked operations. Receipt file SHA-256 `fb3171a53be696d232c3e550ecab5873e95b1dcfb4672b33b9678c967c89f3e2`.

This run was authorized to overlap training and made no performance measurements. The previous 70/72 failure and separate 2/2 follow-up retain their original verdicts. No earlier cases were rerun.
