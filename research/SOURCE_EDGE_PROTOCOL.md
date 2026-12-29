# Source-edge proposal handling: frozen CPU shadow protocol

Base: public main `970cb2646b5db50689b1e883fd9a8be01f08d599`.
This protocol is frozen before implementing/running the new synthetic
subscriber/queue controls. The preceding pulse05/06 history analysis was
exploratory: it is not a held-out performance experiment. No model, CUDA,
browser, native desktop, input, or learned policy is used or authorized.
The production capture/Reader/subscriber/dispatch defaults stay unchanged.

## Scope and decision contract

An optional offline shadow is fed the **actual already-computed** subscriber
wake/route, after the original read and decision have been recorded. The
primary comparison is fake downstream *handling* of all eligible nonmissing
routes versus source-edge handling. It does not save the underlying
screenshot, Reader call, read, or original proposal construction. The raw
publication, reading, subscription/decision, and terminal ledgers are never
replaced, pruned, or relabeled. No shadow disposition is an action proposal
authorization or a freshness bypass.

Each work scope is explicitly opened by the caller with a request epoch,
visual generation, goal, and a new local scope serial. Epoch and generation
are nondecreasing independently; the goal may change or recur. A new scope
clears the bounded source/signature state; source identity cannot be reused
across scopes or sessions for deduplication. A mismatching stale scope,
malformed identity/evidence, non-increasing delivered sequence, or
regressing source is recorded as an anomaly rather than silently dropped
from the raw ledger or admitted to fake work. Once the stream is closed,
late raw offers are recorded as after-close and cannot start work.

Inside one scope, use the original source sequence, not the delivered
capture ID, as the active key. New sources are retained even if their
coordinates match the previous route. The first eligible nonmissing
decision for a source is retained even if its delivery is cached. A
repeat is suppressible only with an identical route signature
(kind, exact xy, exact finite score) under the same source/scope. A
different signature for the same source is a conflict, retained, and
taints that source: subsequent nonmissing routes on that source are all
retained even if they repeat. Missing decisions are preserved raw and
counted separately (not fake work); a changed missing/nonmissing
signature taints the source. This conservative signature is slightly
stricter than the preceding exploratory route-only filter.

Report one disposition per raw offer, separate raw all / raw nonmissing /
eligible / filtered / suppressed / missing / anomaly counts, retain full
original evidence, and compare identity of first strict results offline
only. Never substitute first retained for first raw or hide wrong raw
proposals. No oracle, window index, capture future, or score label is an
input to the primary shadow. No wall-clock speed or safety claims from
the CPU fixtures.

## Fixed controls

1. **Public historical replay.** Use exact public pulse05/06 hashes
   dbde203691edf781a5c071cda6732376fc9b65190ba8c21f6aa5071b0bf971b0
   and 11eb744d2320d807dd7876fb4f56e813451ce72a157ea1507c17d36644805784
   and reports pinned by their studies. All 120 role-C requests / 960
   windows stay in denominators, in original order. Explicit scope per
   request (epoch 1, generation 0, goal A); do not inspect future windows
   in filtering. Compare all, historical noncached, historical route-change,
   preceding exploratory source/route, and new conservative shadow.
   Report first strict identity/delay, raw/filtered wrong and absent, first
   cached, conflicts/anomalies, no-activity tail, and counts. Previous 815
   strict / 312 timely and raw-first errors must remain independently
   reconstructable; if a new filter loses any first strict, report it and
   reject the historical preservation claim. Reused old archives are
   post hoc, not independent trial evidence.
2. **Actual CPU asynchronous subscriber.** Use the existing public
   BrowserLatest -> Passive -> ScheduledEyes -> SubscribedEyes (role C)
   and actual publication/localize methods with generated RGB and a fake
   Reader returning real Relay View/Prediction objects. A research-only
   subclass calls the original localize first and then offers the finished
   raw wake to the shadow. Wait for each actual raw wake before pushing
   the next script frame, separating existing Event notification
   coalescing from source-edge handling. Initial frame 1 exists before
   subscribe. Push identical frames 2,3,4; changed frame 5; identical
   6,7; changed frame 8 (same route as 5 but different source);
   identical frame 9. Expected eight actual post-subscription raw
   decisions, source-edge indices 2,5,8 (3 kept, 5 suppressed), first
   delivery cached; distinct source 8 retained despite unchanged route.
   Preserve all nine source publications and all underlying readings.
   Two bounded fake sinks (ALL and EDGE), capacity 16 including active,
   block their first handler at a shared gate until all offers are
   recorded; expected peak pending 8 vs 3, no overflow. Release the
   gate and require 8 vs 3 completed fake handles before orderly close.
   Work counts only, no real input or throughput/latency estimate.
3. **Actual closing control.** On a separate scripted session consume
   one cached wake, then gate the fake Reader for a changed source.
   Stop/close while it is in flight. After release the producer records
   its completed-but-unpublished terminal result, retains the old
   latest, and no new shadow proposal is invented. The shadow's raw
   count and underlying publication/terminal receipts are checked.
4. **Pure CPU contract controls (fixed).** First same-source repeats,
   same-source route or score conflict with later repeats, a missing-to-
   nonmissing change, new source same route, independently advancing
   epoch/generation and goal including recurrence, stale old scope,
   source/delivery regression, malformed coordinates/nonfinite score,
   first cache under new scope, close and post-close offer. Validate
   one disposition per raw event, no write/authorization to production.
   The fake sink separately tests full-capacity overflow (capacity 2)
   and closing with active+queued work: active work drains, queued work
   is explicitly abandoned, no new handle starts after close, including
   owner cancellation while waiting for drain. No hidden retries or
   replacement evidence; raw counts remain unchanged.

All tests and source files are independent of the default runtime and will
live only in this research branch. Results are reported with raw and
filtered denominators, exact test counts, known limitations and branch SHA.