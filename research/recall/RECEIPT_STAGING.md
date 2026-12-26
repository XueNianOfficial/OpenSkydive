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
