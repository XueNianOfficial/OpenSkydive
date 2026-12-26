# Nested Repeat order: bounded, independent shadow history review

Baseline exact Git object: `26141560fc2efcd8746f9af144ad54b4862f86e5`.
Public Issue #2, comment 8093182600 identified two counterexamples involving
complete repetitions of nested bodies, legitimate partial deletions, and a
self-consistent but altered flat predecessor. This is a pure CPU structural
check. No model, training, external action, execution authorization, actual
desktop state or physical timing is involved.

## Red controls on the exact baseline

The independent tests construct synthetic plans with distinct app and node
identities, then use normal compiler revisions to remove the specified original
zero-based occurrence indices. Both leave `notes, calc, notes, calc`.

- `Repeat(outer,2,Repeat(inner,2,Seq(a,b)))`: remove original indices
  2,3,4,5. The surviving inner rounds are from different outer invocations
  and different inner round numbers.
- `Repeat(outer,2,Seq(Repeat(inner,2,a),b))`: remove original indices
  1,3. The surviving nested block occupies different inner-round positions.
- Reorder the final two retained occurrences, reorder the surviving scope
  members accordingly, rebuild the synthetic digest/receipt envelope, and
  insert mail after the first leaf in the next epoch. Both baseline results
  were incorrectly proposed as `notes, mail, calc, calc, notes`, not
  a valid reconstruction of the original tree order.
- Additional minimal block-contiguity control: an outer round retains
  inner rounds 1 and 3 before a same-origin outside leaf; another outer
  round retains only inner round 2 before its outside leaf. The first
  nested block is artificially split around its outside leaf after the
  original group scope has been revoked by valid deletions. The baseline
  also proposed this impossible sequence.

These three intentional negative tests failed on the baseline; four
positive controls passed. This does not claim a natural-language or actual
action bug, and recompiling an altered synthetic digest is not equivalent
to authenticating a real ledger.

## Narrow correction

Keep the previous per-invocation relative-leaf precedence graph and exact
round, origin, scope, and receipt checks. Additionally, for each observed
Repeat *definition* keyed by (origin epoch, repeat ID), project the surviving
ordered leaves in every invocation round to their nearest nested Repeat ID
or to their own leaf ID when not under a nested Repeat. Seq wrappers preserve
this projection's order. Adjacent observations of one nested block collapse
to one token. The same token cannot reappear after another token from that
body round. The union of precedence from all projected rounds for one
definition must be acyclic.

This does not impose equal observed membership across rounds. Missing
comparisons after deletion are unknown; skipped inner/outer rounds remain
valid. Insertions from another epoch cannot be treated as descendants of
the old definition, so they do not split its projected blocks. Distinct
Repeat IDs and epochs remain independent.

## Scope and residual limits

The public pair and independently constructed block-straddle control now
clarify without a plan. Positive checks cover differently depleted nested
rounds, reuse of a leaf ID in a new epoch, insertion between surviving
members and a subsequent revision, and separate nested definitions.

The input remains a compressed historical representation. A necessary
ordering invariant is not verification of arbitrary original Seq ancestry
or a replacement for an authenticated canonical transaction ledger. This
increment neither proves natural-language correctness nor changes the
shadow/no-action boundary. All returned decisions remain unauthorized to
commit.
