# Relay · `wait01` from receiving a reading to releasing a launch

[简体中文](SESSION_WAIT_CONTROL.md) · English · [Schedule](SESSION_WAIT_PROTOCOL.en.md) · [Receiver](SESSION_WAIT_RECEIVER.en.md) · [Initial admission](SESSION_WAIT_INITIAL.en.md) · [Scope of supervision](SESSION_WAIT_CLOSURE.en.md)

**Integration design, awaiting execution.** This stage connects the original readings, loop, guards, intents and handoff to the launcher. The caller supplies clocks, sinks, external checks and a session function. Artificial inputs cover only these interfaces. They establish no device observations, process tree findings or paired effects.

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

## Scope of the artificial check

These counts are planned. All clocks, host readings, sessions and processes are artificial. One thread supplies events in the specified order to in-memory byte streams. A manual pipe and a thread double exercise shutdown. Real thread scheduling, operating system buffering and file durability remain untested.

|Module|Planned|Examples|
|---|---:|---|
|[Order and handoff](../tests/test_session_wait_control.py)|43|All 24 sessions, 23 waits, overruns around registration, digests frozen at exit, eligibility lost during external checks and attribution of late errors.|
|[Independent review](../tests/test_session_wait_operations.py)|31|Contradictions in cursors, times, intent, release or partial directories after recomputing outer digests. Missing and duplicate releases also use renumbered journals.|
|[Pipe and shutdown](../tests/test_session_wait_pump.py)|16|Format, truncation, normal drain, premature exit, failed stop, unconfirmed receiver exit and multiple shutdown failures.|

Manifest of 14 files `b480a805261ced34547b58fbde08c413807ea43d28566cae053faa78211c2b61`; 90 ordered names `c5b6ffdda4e4a18182ea72523a791567e28979542e258427602c258662c6d7c2`.
