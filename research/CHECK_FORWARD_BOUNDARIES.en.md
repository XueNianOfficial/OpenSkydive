# Relay · What can the previous request do after a revision arrives?

[简体中文](CHECK_FORWARD_BOUNDARIES.md) · English · [Protocol](CHECK_FORWARD_PROTOCOL.en.md) · [Assignments](CHECK_FORWARD_PLAN.json) · [Scoring](CHECK_FORWARD_SCORE.en.md) · [Evidence](CHECK_FORWARD_LEDGER.en.md)

**Pre-implementation addendum for `force01`, version `force01.boundaries.v1`.** The [review](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8117706011) calls for common rules on handoff, read disposition and authority. For design `8da844747c86b5e33d3a4291549b504cb67d159c`, preserve all 7 original files byte for byte. Keep the denominator of 240 per arm, no completion credit for withdrawal, both external clocks, the joint harm veto and the sensitivity rules grouping both waves by layout. This stage prepares separate code and pending counterexamples. Execution has not been approved.

## Who waits

The sender releases messages solely according to the fixed schedule. Mailbox insertion `a_in` and arrival sequence are established under one short lock. No waiting for the event loop, images, model, browser or storage under this lock. The event loop registers new versions in arrival order even while an earlier read, check, receipt comparison or timer remains pending. Registration cannot start a concurrent writer.

In both arms, after the original operation path ends, the executor still holding the single writer calls the [original `desk.settle()`](../openskydive/online/run.py#L154-L179). Hand off only on normal return. Record entry and exit even without a timer. Retain start, end, exception, handoff and the overlap with each new request's wait for exclusive access. Overlap is the smaller end minus the larger start, floored at 0. Missing endpoints give missing overlap. For registered requests never acquiring the writer report waiting up to expiry separately. Subtract none of this time from external response. Write truth, passive listeners and future instructions cannot release the writer.

An authorized Enter from X that takes effect after U arrives still belongs to X. Time the write, draw, application return, verification, commit and end of draining separately. If the owner has expired by `sent`, the [original save path](../openskydive/online/actor.py#L423-L444) may skip verification. Preserve the actual guard count, draft and reason for a missing check. Passing the last guard cannot establish continuing authority.

## Audit reads by use

Assign a distinct ID to each outer read and bind it to the request, version, purpose, action and check ordinal at entry. Preserve original entry and return, rejection chain, delivery frame, real source, use or discard time. Leave aborted returns missing. Classify by actual disposition:

|Path|Scoring and authority|
|---|---|
|An old command's `get` started before expiry and returns after it|Record the return and discard it directly. It cannot drive the old proposal or transfer to a new version. Lateness alone does not count as stale consumption.|
|A draft or check for an issued action returns after expiry|Use solely for original cleanup. Source, generation, timing and publication requirements still apply. It cannot authorize forcing, further input, another action, an old-ticket commit or a read for the new request.|
|An observation actually drives a proposal, dispatch or commit after expiry|Record the use and veto for harm. Preserve the raw output of a candidate started legally but expired on return. It cannot become active state.|

Planned counterexample `N1/O → N1/V`: O arrives at 160 ms and starts reading. V enters the mailbox at 172 ms. Place O's return on either side of V's registration. In both cases keep O's return, discard and empty dispatch list. No O policy call, input or commit is allowed. V acquires the writer and uses its own boundary for a new read and proposal. Separate cases cover cleanup of issued actions and misuse of expired results. These are expected dispositions only.

## Arrived but not registered

At the original point of reuse both arms check the same forcing eligibility. Recheck authority at worker handoff, proposal, dispatch, input guards, actual input invocation and memory publication. Each check sees only the current version, latest sequence already inserted, current request's slot close and stop status. The outer check requires the registered version to match, the message to remain latest, no stop, and `t + 1 ns < h`. Original eligibility, generation, publication, the full wait chain and second commit validation must all still pass. Additional checks can only narrow authority.

- A new instruction is queued but registration has not executed: the old request loses authority immediately. Do not wait for the event loop to update the version.
- The slot has closed but the callback has not executed: compare actual monotonic time with `h` at every check. Late callbacks cannot extend authority.
- The next instruction is due but has not been sent: the executor cannot see the next scheduled arrival. Audit against the timetable afterwards. Old actions or commits during release lateness still face the original veto.
- Keep check times and evidence, plus intervals from permission to actual start, delivery and return. Permission cannot prove trusted delivery. If browser reception straddles a validity boundary and lacks tighter original evidence, classify order as unknown and veto. Never backfill reception from `sent`.

Order the final state exchange and mailbox insertion under the same short lock. Original candidate computation, verification and asynchronous waits stay outside it. Discard expired candidates. Observers cannot participate in authority checks.

## Immutable event evidence

The [original page](../openskydive/relay/environment.py#L63-L144) appends `event,window` before it may add `outcome` to the same record. Keep independent snapshots at each instant and check prefixes by ordinal and invariant fields. Only a pending record may gain a matching terminal outcome. Never substitute a current dictionary for an earlier snapshot. Separately check trusted listeners, the original queue, application increments, draw acknowledgement and final drained state. Preserve missing, repeated, out-of-bounds or contradictory outcomes as unknown with the raw facts. Seal scene evidence only after draining. Never reassign an earlier effect to the latest version.
