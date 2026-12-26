# Bounded older-origin interval and minimum-repeat expansion review

Exact base `6ebf44ecbe295834310e16a107819efa040073b8`. Related public
technical discussion: Issue #2, comment 8093535445. This is CPU-only
shadow structural research, not language correctness, authentication,
deployment, actual action or model execution.

## Independent reproduction

**Older leaf inserted into newer Repeat.** In an opaque source, epoch 7
has Seq(a,b). Epoch 8 inserts Repeat(r,3,c) after a; epoch 9 legitimately
drops c2. The resulting sequence is a,c1,c3,b. A digest-consistent
altered flat predecessor with a,c1,b,c3 was accepted on the base, and
the epoch 10 insertion after a wrongly retained this interposition.
Enumeration of the 24 orders of the four survivors contains 12 with
c1 before c3, of which six place at least one epoch-7 leaf between c1
and c3. All six were wrongly proposed. We make no claim about the
historical validity of the other permutations and do not accept them
as evidence for a unique original tree.

**Expansion undercount after pruning.** A real 2 x 2 nested Repeat of a
single leaf loses its first three occurrences legitimately. Forging its
remaining ref to round indices (3,3) or (8,8) still proposed on the base,
although these observations imply at least 9 or 64 original OPENs.
A third independent negative has a nested leaf at (outer=3,inner=2)
and a direct sibling leaf in the same outer round. Their separate
minimum contributions, 6 and 3, imply at least 9 OPENs for that shared
Repeat definition. It also incorrectly proposed on the base.

## Narrow necessary tests, not an inferred complete tree

Each original Repeat *instance* was an initially contiguous range.
Deletion removes leaves without reordering them; a later insertion can
split such a range. A **strictly older origin** leaf cannot have been
introduced between surviving members of a newer Repeat instance,
whether or not its old group scope survived. No equal-origin ban is
valid: same-version local or external multiple edits can insert a
same-origin outside leaf after a member. Later-origin insertion is
also legitimate.

Each identifiable Repeat definition has a minimum round count of two,
increased to the greatest observed round number across invocations.
For each distinct surviving leaf definition, multiply these lower
bounds along its ancestor suffix. Sum the contributions only inside
each shared (origin epoch, Repeat ID) definition. Since the model
cannot expand one original AST root past eight OPENs, a greater lower
bound is impossible even after pruning. Different Repeat definitions
outside a proven shared ancestor are not summed globally; separate
edits can independently expand larger total sets after active removal.

## Verification and scope

The nine negative controls failed on the exact base (six older
origin interpositions, two product overflow, one shared-definition
sum overflow), then all return clarify with no plan. Legitimate old
siblings outside the inserted block, same-version local/external
multiple edits, later-origin insertion, skipped rounds, exact product
eight, and separately bounded Repeat definitions across same/different
origin epochs are retained. Existing AST and adjacent pure IR/prep/gate
regressions remain unchanged.

These are provable necessary conditions on the current flat
representation, not a proof of all past edit operations or original
Seq ancestry, a signature check, nor an authorization. The canonical
caller ledger/replay remains the proper higher-integrity boundary.
