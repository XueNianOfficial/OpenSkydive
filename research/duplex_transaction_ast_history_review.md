# Independent history invariant review and narrow structural hardening

The original CPU implementation `929a485199827e7b83d35f75a038ee9b3c3a922b`
passed its original structural suite, but independent review found
three independently self-consistent prior-plan digests with complete
matching pending receipts whose *scope or provenance structure was
impossible*. These are synthetic compiler records, not natural
language data or real receipts. The independent review's extra valid
and malformed controls otherwise passed; the original result remains
history rather than a claim that the original implementation had
no defects.

## Red evidence before changing the compiler

All three minimal reviewer-specified synthetic reproductions were
added and executed against unchanged original code first. **3/3
expected-block tests failed**, returning proposed (still
commit_authorized=False). Each genuine same-patch counterpart
compiled correctly before the forged case.

1. A repeated group's first-round scope was changed to contain the
   second-round leaves instead of its own first-round leaves. The
   complete plan digest and per-leaf pending receipts were recomputed.
   Dropping the forged first-round scope erroneously removed round two.
2. After a legitimate newer-epoch replacement of one old leaf, an
   older second-round group scope was changed to contain a contiguous
   pair with a new-epoch leaf and an old first-round leaf. Recomputed
   digest/receipts again passed, allowing the wrong drop.
3. One same-epoch old retained occurrence's origin_source_sha256 was
   changed to a contradictory hash with recomputed digest/receipts.
   The next legitimate drop accepted and retained this inconsistent
   source provenance.

The prior records are assumed to come from an authoritative caller,
but structural validation must not silently accept these internally
contradictory records. A digest is integrity binding to supplied bytes,
not itself proof that a legal compiler or authenticated transport
produced them.

## Minimal fix and scope limits

Only the pure `_trusted_history` validation of an optional new module was
strengthened, with no change to the current AST/program grammar,
compile result/transport interface, allowed actions, resource bounds,
model or default path:

- Every scope member shares the scope reference's origin epoch and
  its ordered repeat-ID/round path has the scope reference's path as
  a prefix. Current active/contiguous membership validation remains.
  A retained old group cannot magically acquire newer epoch or other
  round leaves.
- For all active occurrences sharing an origin epoch, source digest
  must agree. Occurrences whose origin is the predecessor plan's
  current identity epoch must match that identity's exact source SHA.
- Because plan edit records record **only their own version's**
  edits, their source digest must match that version, and inserted
  occurrence references have that version's origin epoch. Such an
  inserted reference need not still be active after a later edit.
- Inherited constraints may refer to an older scope or be global
  without encoding a separate origin epoch. Do not falsely require
  them to have a newer source digest. A constraint that references a
  current-epoch scope, however, cannot have been authored before that
  scope existed; its source digest must equal that current version's.

Flat scope/occurrence metadata cannot prove arbitrary same-epoch,
same-round Seq ancestry, or reconstruct an omitted old origin's true
source from a digest. Real authentication, authoritative complete
compiler ledger, caller identity/epoch and actual pending/effect
receipts remain indispensable outside this shadow module. These
checks do not turn a compiled language proposal into semantic truth
or permission to execute.

## Green and legitimate cross-epoch controls

After the narrow validator change, all three reviewer red cases
returned clarify with no plan. Additional pure tests verify
genuine retained older scopes remain usable after a current-epoch
leaf replacement; a revoked exact old group remains unavailable.
They also check old-origin digest consistency after multiple
versions, current edit provenance and inserted ref epochs, and
current-scope constraint provenance with matching recomputed prior
digests/receipts. Legitimate new constraints referencing only
older retained scopes and inherited global exclusion with no
remaining original leaves continue to pass. A currently recorded
insertion removed by a later edit remains valid as history, not
required to stay active.

29 AST CPU tests (21 previous and eight additional), plus 131 existing
pure V3/prep/commit regression tests = **160/160 passed** (0.36 s pytest
time; not a native action or model latency measurement). Pure tests
use the shown independent review fixtures and manually expected
occurrence IDs; no language corpus or model invocation. The original
reviewer's separate recheck of this amended exact tip is still
required. Main checked remained
`5c06cd8570fce2c2caffc635313a1e23c53962e6`. No push/merge,
model/GPU, actual receipt, real action, new blind dataset or default
integration was performed. All outputs remain shadow-only and
commit_authorized=False.


## Second independent review — bounded tree-shape consistency

The first hardening exact `8bd36d1b5d2fefd7d94babdbe7a6015ca330756f`
was independently rechecked on its frozen Git blob. The first
reviewer reported 58/58 independent semantic/old-history structural
controls passing, including the original three repaired negatives.
The resource reviewer confirmed the core and additional old-history
controls but found further contradictory self-consistent old records.
These are finite consequences of the existing tree representation,
not additional assumptions about authentic external data.

Five opaque reviewer fixtures were reproduced **red on unchanged
8bd36d1** before this patch (five failed/29 deselected, each returned
proposed, still shadow-only):

- A single origin epoch/node ID's second repeat-round leaf changed
  app while the first round retained the original app.
- The same repeated leaf definition's second-round source Span was
  changed while its first-round Span remained unchanged.
- The same node ID's ancestor repeat-ID sequence was changed in one
  round, with conflicting scopes removed/reindexed and digests still
  self-consistent.
- Two new old-epoch contiguous scopes overlapped each other and
  existing tree groups without containment; dropping the forged
  crossing scope erroneously dropped leaves from multiple groups.
- The same repeated node ID represented an Open in one round but
  an injected container in another round, with valid-looking
  nested/equal membership sets.

The patch adds only finite structural consistency checks to the
trusted-history path. For each (origin epoch, node ID), repeated
leaf definition (app, Span, source digest, ordered ancestor-repeat
ID sequence) must be identical. All active scope references to that
node ID must share the ancestor-repeat ID sequence; round numbers may
vary or be absent after edits. A known leaf node ID may only index
an actual leaf occurrence with its own singleton membership, never
a container in another round. Active old scope member sets must be
laminar: intersecting sets are nested or equal. Equal membership
aliases belonging to different node IDs are legitimate. Existing
origin/round-prefix, exact active-contiguous scope, source-provenance,
pending receipt, epoch and digest checks remain.

After this patch the five originally red cases block with clarify/no
plan. Further test rejects a fabricated same container node ID with
different ancestor sequence despite equal membership. Positive
controls retain valid distinct-ID singleton wrapper aliases,
nested repeated groups with deleted-round gaps, and cross-epoch
insertion reusing an older node ID as a new origin followed by
disjoint retain and subsequent deletion. Prior inherited-constraint/
old-receipt legitimate controls stay green. 38 AST tests + existing
131 pure regressions = **169/169 passed** (0.38 seconds pytest time).
Independent reviewers of the new exact tip have not yet reported
their separate runs.

Tested optional compiler base remains 5c06cd8570fce2c2caffc635313a1e23c53962e6;
main checked before this second-review archive had advanced to
2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae. Intervening Reader CPU
scheduling/publication paths did not overlap this module or the
app vocabulary. No merge/rebase, runtime, model or action work.

These bounded checks cannot authenticate a self-signed history
digest or prove arbitrary plausible same-round Seq ancestry when
the true original tree is absent. Rather than continue broad
heuristic hardening for every conceivable forged record, future
integration must constrain prior history creation to an internal
trusted transaction ledger with canonical AST replay/verification
and authenticated caller/receipt boundary, or explicitly reject
unavailable/untrusted external history. This pure compiler has
no such external integration and never authorizes an action.
