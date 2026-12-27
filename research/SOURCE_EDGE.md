# Source-edge work accounting (CPU shadow)

[Pre-implementation protocol](SOURCE_EDGE_PROTOCOL.md) frozen at
`c48a5b7` on main `970cb26`. This is a research-only receiver
experiment. It does not intercept or rewrite the production subscriber,
capture, Reader, publication, or dispatch pathways.

## Exploratory historical replay (not a new model evaluation)

Both public pulse05/06 archives and published reports are hash-pinned.
120 role-C requests / 960 moving windows are all retained; filtering
precedes any offline window/pixel scoring. The new conservative
source/generation/goal scope rule uses exact route and score signatures,
not correctness labels or future frames. It handles completed proposals
downstream; the original proposal work already occurred.

| Shadow handling policy | Whole-stream nonmissing | Cached kept | Window candidates | Any strict / <30 ms | First strict identity changes | First retained wrong |
|---|---:|---:|---:|---:|---:|---:|
| All (original raw) | 15196 | 13667 | 2959 | 815 / 312 | 0 | 822 |
| Noncached | 1529 | 0 | 1340 | 815 / 312 | 0 | 227 |
| Route change | 1080 | 120 | 937 | 762 / 312 | 53 | 40 |
| Source-edge (new) | 1649 | 120 | 1340 | 815 / 312 | 0 | 227 |

The new rule omits 13,547 downstream duplicate handles in the two fixed
archives, with zero signature conflicts or anomalies. It retains all
120 first cached source proposals, unlike noncached. Route-change loses 53
strict identities, even though all 312 original under-30-ms strict cases
remain. Source-edge does **not** improve Reader accuracy: even the first
retained candidate is wrong in 227/960 windows (17 absent). Raw original
first wrong stays 822/960, and all 899 raw wrong window proposals remain
evidence; the filtered list contains 228 wrong candidates. No candidate
can authorize input. The 120 static-tail checks are descriptive, not
new independent trials. See aggregate JSON for every baseline.

## Fixed real async CPU fixtures

The production BrowserLatest, Passive, publication-aware ScheduledEyes and
SubscribedEyes (role C) run with synthetic in-memory RGB plus a fake
Reader that returns real Relay View structures. The research-only test
subclass invokes the original localize first, then observes the already
recorded wake. Eight post-subscription raw decisions on sources
[1,1,1,5,5,5,8,8] preserve all 9 capture-reading/publication receipts.
The shadow keeps delivery IDs [2,5,8], including an initial cached
delivery and a distinct new source with identical route. The existing
notification Event coalesces none in this controlled step-by-step arm.

Both fake handling lanes are held by the same gate: ALL has peak pending
8 and completes 8; EDGE has peak 3 and completes 3; no overflow.
This is a deterministic work-count control, not host latency, throughput,
GPU, or screenshot saving. The closing control drains an in-flight Reader
into its actual terminal_unpublished receipt; latest stays previous,
and the shadow has no extra synthetic proposal. Independent scope,
signature conflict taint, missing, malformed, stale, source/delivery
regression, queue overflow, explicit abandonment and repeated close
cancellation controls preserve raw records and do not start after close.

Reproduce (CPU only):
`python -B -m openskydive.transient.source_edge_study --verify`
and
`python -B -m pytest -q tests/test_source_edge_shadow.py tests/test_source_edge_history.py`.

No real model, browser, GUI, desktop, GPU, capture or input was run.
Before any opt-in live handling integration, an independently frozen
experiment must distinguish cost of constructing the raw decision from
cost of downstream handle; this shadow is not evidence of either actual
latency improvement or motor safety.
## Independent review: local scope ownership

Two reviewers independently reproduced a shadow-only routing defect in
`a01daac`: different instances that opened numerically equal scope fields
(serial, epoch, generation, goal) compared equal. An accidentally routed
old-instance cached event could then mark the new instance's source seen
and suppress its genuine first cached event. Two deterministic controls
(first direct proposal, then the wake adapter) fail on the old revision.

Each shadow now owns a distinct opaque process-local scope token, preserved
when receipts are copied and when the adapter binds an already captured
origin. Live shadow owners themselves cannot be copied. Cross-instance
events remain raw anomalies and do not enter fake handling; the rightful
new instance still retains its first cached event. This is not request
or session authentication. The current pulse wake carries no epoch/owner
identity; any future adapter must capture the actual origin subscription
scope and cannot substitute a current scope for arbitrarily buffered old
wakes. No producer field, raw archived observation, or historical aggregate
changed; the pinned replay remains identical.