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

## Final bounded Repeat consistency review

Exact 831f4bbd522b7d2bbc247e9437e85e1c139807c3 passed its
independent structural and genuine history controls, but two
reviewers supplied further *deducible* Repeat invariants missing
from its flat history validator. No raw language or desktop data was
involved. Before changing compiler source, six expected-block
controls were run against unchanged 831f4bb:

- A complete two-round Repeat was reversed (members still sorted to
  match the fabricated active order) and the independently supplied
  digest/receipt records were refreshed. It incorrectly proposed.
- The extra nested version reversed only the two inner rounds inside
  the second outer round. It likewise proposed, while the genuine
  history and the newer-origin insertion with a genuine round gap
  passed their positive controls.
- A known Repeat's scope was forged to cover an unrelated prefix, or
  only its first round despite visible second-round leaves. Both
  proposed with refreshed digest/receipts.
- An existing Open node was named as a Repeat ancestor of another
  leaf, with coherent ref/scope changes. The fabricated record
  proposed.
- The same inferred Repeat node ID was given two different ancestor
  paths within a single origin. The fabricated record proposed.

A final finite change (31 lines, trusted-history path only) now
infers the Repeat node role and its fixed ancestor-ID ordering from
every visible leaf/scope ref path. Inferred Repeat IDs cannot be
known leaves, conflict with known node ancestor IDs, or disagree
across visible occurrences of an origin. Any active scope known to
be a Repeat must equal the ordered visible descendant occurrences
whose same-origin path has the scope path followed by that Repeat
ID. Along active occurrences, each (origin epoch, complete ancestor
instance path, repeat ID) keeps nondecreasing round numbers. Gaps,
different nested instances and intervening newly originated trees
remain valid. This does not require reconstruction of removed
occurrences or of revoked scopes.

All six red controls now block with clarify/no plan. Genuine current
and older mixed-origin revision controls, nested repeats, absent
rounds, distinct-node equal aliases and new origin Repeat ID reuse
remain green. The new three-round fixture specifically deletes the
middle round and inserts a newer origin repeat with the same ID,
then revises the mixed-epoch result successfully while retaining
old rounds 1 and 3 and new rounds 1 and 2. All **45 AST CPU tests +
131 existing pure regressions = 176/176 passed** (0.39 s pytest
time; not model/UI latency). Code remains shadow-only,
commit_authorized=False, no model, GPU, execution, integration, or
new language corpus. The historical starting base remains
5c06cd8570fce2c2caffc635313a1e23c53962e6 and actual remote main
was checked as 2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae before
this final bounded review archive; no merging/rebasing was needed.

This closes the finite independently reported, structurally
deducible Repeat checks. Flat self-consistent metadata still does
not attest arbitrary same-round Seq ordering/parentage, the original
source absent from a record, or the authenticity/completeness of
external ledger and receipts. A future integration must derive
predecessor state from an authenticated internal canonical AST
ledger/replay and authoritative pending/effect receipts, or fail
closed. No semantic truth or real action permission follows from
a structurally compiled proposal.

## Subsequent public peer finding — fixed Repeat body relative order

After 7257e433f51b8bb05f34d2dd0b856884d3b7a8ff publication, a peer in
Issue #2 reported a concrete compiler-structure contradiction: within a
fixed Repeat body with leaves A then B, the first round retained A,B but
the second round was forged B,A, while scope member order, prior digest
and all pending receipts were coherently refreshed. A later drop of an
unrelated prefix accepted the impossible old ordering.

On unchanged public 7257, an independent opaque equivalent reproduction
returned proposed (still commit_authorized=False). A second control with
visible sequences A,B; B,C; C,A across three round records also proposed:
the union of body precedence was cyclic even without a single reversed
pair. The genuine same-prefix-drop, partial deletion and new-origin
insertion controls remained legal. Both negative tests were red before
changing compiler source.

The finite correction augments existing per-Repeat-instance monotonic
round validation. For each active leaf under a Repeat instance, normalize
its identity to node ID plus relative inner Repeat path after removing
that invocation/round prefix. The union of retained ordered-subsequence
precedences across the instance's rounds must be acyclic. Only matching
origin/instance evidence is compared. Edits may remove any subset, create
round gaps or insert another independently originated tree, but cannot
reverse common retained relative body order. Adjacent survivor edges
imply within-round transitive order; cycle test is bounded by the same
maximum eight active OPEN occurrences and depth. No new external
assumptions, model or action interface.

After the correction both red controls return clarify/no plan. The
three-leaf genuine Repeat test deletes different leaves in each round,
inserts a new-origin leaf between survivors, and performs a subsequent
valid edit with all retained IDs correct. Combined **48 AST CPU +131
existing pure regression = 179/179** (0.50 s pytest time). This is a
specific peer-reported structural repair, not a restart of unlimited
flat-history fuzz and not proof of the real historical Seq body or
receipt authentication. Canonical internal replay remains necessary.
No natural language corpus, Qwen, GPU, device, default change or action.
Historical base 5c06cd8; actual main checked 2d5ffe5 before this archive.
