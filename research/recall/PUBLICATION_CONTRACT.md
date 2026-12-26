# Optional live receipt publication contract

A valid capture, completed encoding, terminal content match and current request
are necessary for a saved work bookmark. They do not alone prove that the
particular observation was published by a live producer before it was read.

A diagnostic synthetic probe on main `75c6ea2` supplied an otherwise valid
receipt to both eager and bounded `VerifiedMemory.consume`. The original
consumer committed the two legacy/consistent controls per arm, but also
committed all five explicit adversarial/mixed cases per arm: publication
after the read, publication before encoding completed, closing signal,
wrong signal generation, and missing terminal publication in an otherwise
annotated sequence. This is a gap in checking an optional evidence contract.
It is not evidence of an actual producer fault or an error in live model
results.

## Explicit consumer selection

The default `publication_schema=None` preserves existing callers and
published historical journals. No schema is selected by looking for optional
fields, and no producer, existing archive, default Relay route or latest-only
setting is modified by this experiment.

Two **existing, distinct** producer formats can be selected:

- `ONLINE_PUBLICATION` (`openskydive.online.v1`): the future online adapter
  must explicitly copy its existing archive format and enabled
  `publication=True`, `publication_lifecycle=True` manifest flags into live
  evidence. Its `readings` must have the inline `published_at`,
  `signal_generation` and `signal_closing` fields already used by the isolated
  online experiments. If that schema's authoritative `producer_end` is
  present, its real `closing_at` and `drained_at` are checked and the read
  and publication must both precede or equal closing. Its existing `latest`,
  `unpublished` and `generation` fields also constrain consumed readings
  and cached sources: a prior valid publication may be older than `latest`,
  but may not be newer or explicitly discarded. A partial or contradictory
  final record fails closed. Absence of this final lifecycle record during
  live operation does not imply any closing time.
- `PAIRED_PUBLICATION` (`openskydive.paired-publication.v2`): the evidence
  declares `publication_audit=True`, the exact `publication_schema`, and
  the existing `publications` records. A consumed reading must match exactly
  one published record by seq/source/generation, with the actual
  `fresh_generation` and `closing` fields. Terminal-unpublished is not a
  publication. A closing observation cannot be rescued by changing its status
  to published. `publication_audit_error` is unknown, not success. This
  format does not supply a reliable actual closing time; do not infer it
  from `terminal_at` or an observation's time.

Both forms require a consumed reading's publication to be at or after its
encoding completed and no later than the consumer read ended; the signal
generation, observation generation and read generation agree, and closing
is exactly false. A cached read additionally needs its original encoded
source to have been published before the cached read starts. A separate
unconsumed terminal-unpublished observation is not itself proof that an
earlier valid observation was never published. Full archive auditors still
own global order, complete disposition coverage and physical scoring.

For an adapter that has explicitly selected one of these contracts:

~~~
from openskydive.recall.verified import VerifiedMemory, ONLINE_PUBLICATION

# live_journal includes the existing format and manifest flags explicitly.
memory = VerifiedMemory(run, model, gate, clock, publication_schema=ONLINE_PUBLICATION)
~~~

`validate(..., publication_schema=...)` is also available for direct receipt
verification. An enabled schema missing its declarations or fields is rejected,
not silently downgraded. Do not mix formats or assume old flag-only archives
supply this evidence.

## Lifecycle and model boundary

Verify the declared contract along the entire draft/WAIT/terminal chain when
the delivery first enters the consumer, before any candidate is admitted from
the bounded lane, and again after physical computation before committing the
staged state. Compare immutable publication identities/times across checks in
addition to the existing score comparison. A missing initial field cannot
be repaired by waiting and redelivering the same ticket. Changed publication
proof, cancellation, or version invalidation blocks the pending write.

This protects the **memory publication gate**, not the dispatch or comparison
which already happened. The records are trusted local instrumentation, not
cryptographic proof of producer signals. The event loop must own their updates;
there is no atomicity guarantee against a foreign thread mutating the journal,
and no inference of an unrecorded event. Existing offline and online producer
audits are not replaced. No integration into the default Relay or the separate
online actor is implied.

Synthetic CPU regressions cover both schema declarations and normal writes,
contradictory/missing fields, terminal-unpublished and forged closing status,
cache source and intermediate WAIT, waiting and executing races, real
closing-edge arrival, cancellation/old write prevention and the unmodified
legacy default. The 70 new cases and 82 existing receipt/lifecycle verification
tests passed 152/152 on CPU at the initial checkpoint. No actual desktop,
trained model, video or GPU was used.

~~~
python -m pytest -q tests/test_recall_publication_contract.py tests/test_recall_candidate_lane.py tests/test_relay_receipt_boundary.py tests/test_recall_receipt_semantics.py tests/test_verified_recall.py tests/test_recall_receipt_timing.py
~~~


## Independent follow-up: final disposition and mixed schemas

The initial optional contract still ignored three final `producer_end` fields
and allowed the paired declaration alongside an explicit conflicting online
format. Cross-review confirmed the actual live experiment producer's
`latest` records its last published sequence and `unpublished` its discarded
sequences, rather than timing estimates.

Ten synthetic cases reproduced the hole on initial candidate `1a9c864`:
contradictory final latest/discarded/generation either present at delivery
or added during physical candidate computation (eight cases), a discarded
cache source, and conflicting format with a paired v2 declaration. Two controls
with a valid earlier read followed by a newer published or terminal-unpublished
reading still passed. The consumer now checks the known final summary's shape
and rejects inconsistent consumed identities without rerunning a full archive
audit. A correct earlier publication need not equal the final `latest`.
Explicit v2/online declarations cannot be mixed.

All twelve follow-up cases pass after the fix; the strict suite is 82/82
and the broader related CPU suite 319/319. These are synthetic consumer
contracts, not evidence of a real producer error. No runtime default,
producer, or historical archive changed.
