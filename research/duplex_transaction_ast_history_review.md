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
