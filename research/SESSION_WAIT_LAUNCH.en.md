# Relay · `wait01` launch evidence and interrupted sessions

[简体中文](SESSION_WAIT_LAUNCH.md) · English · [Plan](SESSION_WAIT_PROTOCOL.en.md) · [Control](SESSION_WAIT_CONTROL.en.md) · [Session supervision](SESSION_WAIT_CLOSURE.en.md)

**`launch01` passed 114/114 artificial checks.** This stage examines how a release to the launcher can be tied to a creation record and which claims survive an interruption. The fixtures use artificial clocks, bookings, process states and directories. There are no new live observations.

## From request to ticket

The [assignment check](../openskydive/session_wait/assignments.py) reads the public [new schedule](SESSION_WAIT_PLAN.json) and [fixed commands](CHECK_FORWARD_PLAN.json), checking file bytes and canonical contents separately. It expands all 480 positions in session order and independently in request order, then compares each field. Full keys include study, pair, arm and request. Pairing drops the arm. Execution order can differ between arms; fixed conditions must match. No observations, tickets or results from the previous study enter the calculation.

The [booking check](../openskydive/session_wait/authorization.py) requires externally authenticated digests. It checks the study, sources, interpreter, schedule, single-use scope, fixture and preflight references, order of request through confirmation, opening, cutoff and remaining budget. It has no network access. A well-formed artificial record can also meet these conditions. The independent host must still authenticate permission, actual predecessor exits, both clocks, conflicts and unused status.

The [release review](../openskydive/session_wait/dispatch_proof.py) reads from opening through the current handoff. It checks canonical bytes, consecutive numbers, the joint admission marker, and the order of each claim, write completion, release and chain append. A valid last release cannot erase an earlier refusal. The monotonic issuance time must be at or after release and strictly before the outer registration limit. Subtract 45 seconds from the UTC ticket deadline to recover the issuance time. Check it against the previous append and the current receipt start. Child files without a valid ticket preclude a complete supervision claim.

The operation journal can rule out some impossible releases. Initial joint admission requires at least 15 consecutive eligible CPU intervals. At least 11 new readings must follow the previous chain append: with gaps of at most 3 seconds, that is the minimum needed to span 30 seconds. The first reading must arrive strictly after the previous exit guard. Consequently, registration exactly 30 seconds after the preceding append is always too early. Even if these necessary conditions hold, the original readings and guards must still be checked. Counts and elapsed time cannot by themselves authorize a launch.

## Process observations on both clocks

The [session supervision algorithm](../openskydive/session_wait/session_job.py) uses only the supplied interface. It has no direct program execution, system clock or load access.

|Stage|Requirement|Evidence on failure|
|---|---|---|
|Before creation|Check the ticket, directory, write completion and UTC start. Recheck health and remaining budget after opening the required resources.|Record the start of creation only immediately before the actual call.|
|Suspension and ownership|Record creation return, assignment, initial accounting and resume separately. Only the root may be present initially, with zero cumulative CPU.|An unassigned suspended root and an assigned tree have separate cleanup paths.|
|Fixed interval|Bind the clock anchor to the session, process identities and interpreter. Read accounting at T0 and T0 plus 10 seconds. Check both ends of each reading and whether the root is alive.|Keep T0 fixed and retain deviations. Errors beyond ±5 ms fail the cost endpoint criterion.|
|Exit|After the root exits, read accounting until the active count falls naturally to zero. The final zero reading must be strictly before 40 seconds from issuance. Closure and chain append must be strictly before 45 seconds. Check both UTC and monotonic budgets.|Retain the observed status, readings and any forced cleanup. Reject a Boolean zero or a decrease in cumulative CPU or exited process count. A closed handle cannot establish natural exit.|
|Multiple failures|Attempt each handle closure separately.|Preserve the primary error and subsequent cleanup and closure errors. No retries.|

## What an interrupted run can establish

The [receipt chain](../openskydive/session_wait/links.py) first appends the predecessor and the canonical receipt digest. After the write returns, it reads monotonic time and UTC, then appends a link marker carrying both readings. They describe the observation following the first write. The marker itself finishes later. A short write, a missing record or a reversed clock invalidates the chain. Independent review separately checks file digests including the final newline.

The receipt supplies UTC observations at issuance, after natural zero, after closing handles and at the end. Compare them with the separate append marker: `issuance ≤ zero ≤ close ≤ end ≤ append < ticket deadline`. Zero must also be strictly earlier than 5 seconds before the deadline. A UTC overrun fails even when monotonic time remains. Check the clocks separately without deriving either from the other.

[Exit checkpoints](../openskydive/session_wait/prefix.py) freeze prefixes of 3 original streams at the exit guard: board readings, guards and operations. Persistence follows the historical probe. Review incrementally hashes the prefixes at their actual cursors and line counts, recovers the initial loop and each subsequent handoff, and compares the chain, tickets, session directories and process accounting. If a further reading exists, it must be demonstrably later than the last verified exit guard.

Only a consecutive closed prefix can be verified. The first ticket's UTC issuance must be at or after the independently checked manifest start. Compare subsequent issuances with the previous receipt append. Do not complete an interrupted wait or supply a missing stop decision. Even 24 checkpoints cannot establish series success, an unlaunched tail, task correctness, absence of side effects or a C/F effect. Full conclusions require independent supervision, monitor shutdown, input and task verification.

## Single artificial run

Following the [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8149199119), [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8149219951) and [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8149349137), the receipt was written at 2026-12-28 11:53:50.449075 UTC. Independent read-only verification passed at 11:53:56.843343 UTC. Both processes exited 0 and the [slot was released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8149365752). The ordered planned, started and passed names matched exactly. Errors, failures, skips, expected failures, unexpected successes and blocked operations were all 0.

|Scope|Passed/planned|Questions|
|---|---:|---|
|[Assignments and booking](../tests/test_session_wait_agenda.py)|26/26|Expansion, mixing different studies, clock and identity boundaries.|
|[Process double](../tests/test_session_wait_job.py)|38/38|Creation, resume, an endpoint where only the root has ever been seen, natural zero, active descendants and multiple cleanup errors.|
|[Release and prefix](../tests/test_session_wait_prefix.py)|50/50|Release evidence, receipt chain on both clocks, directory digests, truncation and contradictions after recomputing digests.|

- After simulated root exit, active counts were `1, 1, 0`. Only the last reading established zero. In another case the root exited 0 but overdue descendants needed forced cleanup and the session failed.
- UTC zero at exactly 40 seconds or closure at exactly 45 seconds failed even with monotonic time left. A CPU endpoint 5 ms late qualified; another 1 ns made it fail while preserving the observation.
- The 24 simulated sessions had 23 waits of 31 seconds each, totalling 713 seconds. The recovered sessions and waits matched the full record. A truncated next checkpoint or append marker preserved the previous closed position without establishing the next one or overall success.

|Identity|Value|
|---|---|
|Tested commit|`b0585dd46e2edcbfe1c57ef1df1ab95887e39657`|
|35 inputs with ordered names|`0d7bc67f21e3f556d41f195a8a54bfc587641fb61d0c3016d0baa28dc5172d45`|
|114 ordered names|`a944492621d742a99c9512f3becd1e80e0a56408aefd0f93c3793e1566f766cb`|
|Local receipt|`df9cc6e9d1ba7ef37ee1cf2eeb7e4611985a0d3a54f4f68974edcc44a8bf2f94`|

These cases are separate from the control fixtures. They do not check thread scheduling, Windows processes, file durability, browsers, models or hardware load. The artificial records only test whether the code accepts or rejects the supplied inputs as specified.
