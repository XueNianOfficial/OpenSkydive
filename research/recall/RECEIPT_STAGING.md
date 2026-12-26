# Bounded receipt staging (opt-in CPU experiment)

The normal receipt consumer already prevents stale memory updates. Its eager path can
still run one CPU candidate per corrected save while earlier candidates are blocked.
This experiment tests *physical work*, not just committed state, in the actual
`VerifiedMemory.consume` interface. No change to the default path or Relay executor.

`VerifiedMemory(..., latest_only=True)` allows one live receipt candidate and the
newest waiting ticket per memory instance on a single event loop. A revision,
explicit command, or newer expected save invalidates an obsolete waiter. The
running thread cannot be killed; cancelling its awaiter does not release the slot.
A sufficient terminal receipt is checked on delivery, after waiting, and before
publishing. Duplicate deliveries cannot reopen the ticket. Only staged returns
can publish; a stale job or closing lane cannot mutate the current session.
After stopping receipt submissions, `await memory.close_staging()` fences future
receipt writes and waits for the live job. A hung candidate can still block a later
eligible one or drain; there is no hard thread timeout or fairness claim.

## Reproduce

```
python -m openskydive.recall.receipt_lane_probe
python -m pytest -q tests/test_recall_candidate_lane.py tests/test_verified_recall.py tests/test_recall_receipt_timing.py
```

The synthetic producer emits eight different targets and causally complete journals.
A barrier deliberately holds the first window of model work open; the eager arm has
eight executor workers so its worst-case overlap is observable. All inputs, staging
and change order are controlled. The bookmark query reads the final state from a
different (blank) observation; it uses a deterministic test model, not trained
weights. These are counter-based stress results, not estimates of production traffic.

| Config | Offered | Physical calls | Peak in flight | Writes | Obsolete | Final query correct |
|---|---:|---:|---:|---:|---:|---:|
| Eager baseline | 8 | 8 | 8 | 1 | 7 | 1/1 |
| Latest-only | 8 | 2 | 1 | 1 | 7 | 1/1 |

Both finished with zero live candidates. Focused tests include duplicate tickets,
cancellation of the caller vs physical worker completion, truncated-at-delivery
receipts, expiry/visual changes while queued, explicit commands, background
exceptions, and closure with queued and active work. Bounded staging may delay the
newest valid bookmark behind a slow previous worker; it does not guarantee a
wall-clock improvement, bound all caller-owned journals, or serialize other
sessions/explicit command inference. No live browser, desktop, GPU, or trained
Delta/Reader integration was exercised.

## Dependency counterexample and measured cost (second CPU round)

Do not infer that the opt-in mode preserves every valid save, or that it is a
drop-in equivalent to eager staging. The current contract allows a newer expected
action (even in the same request), a new request, or an explicit command to
invalidate an uncommitted older receipt. In a real caller a distinction is needed
between independent saves requiring publication and genuinely replaceable
intents.

The second deterministic experiment uses the same actual consumer, causally
complete public synthetic evidence, a four-worker CPU executor, and a functional
two-role bookmark test oracle. Initial work K and backup L are explicitly set;
there is no trained Delta, Reader, browser, GPU or desktop. Stale candidate A
is held in a thread. B has complete valid evidence, and while A stays blocked we
allow eager B to return and bounded B to reach its waiter. The next event is
identical logically across arms. It is not a statistical estimate of how often
this interleaving occurs.

| Next event | Eager B / work | Bounded B / work | Backup |
|---|---|---|---|
| C saves but terminal content comparison rejects, same request | committed / B | obsolete / K | L |
| C rejects, new request version | committed / B | obsolete / K | L |
| Explicit work query (before B publishes in bounded arm) | committed / B, query B | obsolete / K, query K | L |
| Explicit mark D as work | committed / D | obsolete / D | L |
| Await B, then fence staging | committed / B | committed / B | L |
| Immediately fence staging | n/a | obsolete / K | L |

For either rejected-C case, A is obsolete in both arms. Eager: 3 offered, 2
physical candidates completed, 1 published, 1 computed but not published, 0
obsolete skipped, 1 rejected without computation. Bounded: 3 offered, 1
physical completed, 0 published, 1 computed but not published, 1 obsolete
skipped, 1 rejected without computation. The explicit mark D preserves the same
final slots but differs in accumulated work events (KBD vs KD in the test
oracle). It cannot prove recurrent hidden-state equivalence.

Conversely, by directly awaiting the consumer before the next independent
action, three successive same-request saves all publish in both modes, and
the final blank-frame queries return the latest work C and retained backup L.
The correct integration boundary is **before the next action dispatch** (not
after its newer `expect` or journal boundary), and before any explicit query
requiring the saved bookmark. A genuine user correction or stop still must
invalidate immediately; don't hold it to flush old work. An immediate
`close_staging()` is an abort fence: it drains the physical worker, not the
last receipt's publication. To finish an independent valid write on clean
shutdown, await its consume result before fencing. The original sequential
`continuous.episode` already awaits before querying; no change to its behavior
or the default path is proposed. A general policy cannot both guarantee an
unpreemptible worker bound of one and guarantee the eager publication deadline
without a cooperative cancellation/model contract or serialized dependencies.

### Wait cost

The separate timing probe wraps the true `_candidate` to record its complete
physical interval and records successful consume return immediately after
publication. One common `perf_counter` measures B arrival (before task creation),
A's gate release, B physical start/end, and B return. The synthetic journal
is on a manually stepped clock solely for validating causality. The configured
extra sleep starts only after the controlled overlap is established; report the
actual elapsed release instead of the configured interval as the remaining wait.
One local CPU run, median milliseconds, n=3 per row:

| Arm | Extra hold config | A released since B arrived | B physical start | B physical end | B committed return |
|---|---:|---:|---:|---:|---:|
| Eager | 10 | 15.52 | 0.43 | 0.58 | 0.80 |
| Bounded | 10 | 15.32 | 15.92 | 16.01 | 16.15 |
| Eager | 50 | 61.20 | 0.34 | 0.49 | 0.73 |
| Bounded | 50 | 61.67 | 62.30 | 62.43 | 62.64 |
| Eager | 100 | 107.81 | 0.34 | 0.50 | 0.73 |
| Bounded | 100 | 108.61 | 109.25 | 109.37 | 109.57 |

All 9 eager B candidates started/returned before release; all 9 bounded B
candidates started after release. Every B committed in this timing arm (no
new invalidation). The latency is dominated by residual noncooperative time,
not candidate compute, and is not a production latency distribution. The
standalone JSON command retains per-trial times and separately partitions
actual publication, expired computed candidates, obsolete unstarted candidates,
and validation rejection without computation.

Reproduce:

~~~
python -m openskydive.recall.receipt_semantics_probe
python -m pytest -q tests/test_recall_receipt_semantics.py tests/test_recall_candidate_lane.py tests/test_verified_recall.py tests/test_recall_receipt_timing.py
~~~

The focused regression suite passed 67/67 on a local CPU, including nine new
dependency, closure and timing-order cases. Keep the bounded arm opt-in until
the online caller has explicit dependency ordering and measured acceptance
windows; neither the timing witness nor the exact test-role model validates
the trained recurrent state.
