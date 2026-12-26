# Pilot schema amendment before any model scoring — group repeat

The original frozen developer protocol
`f790703347ecba5504e1f3a6f34ac9c0ba260b7e` is retained unchanged in its
original branch. The independent evaluator's static prepare validation
of the already authored and independently adjudicated 48-source corpus
stopped with **zero model inference**: four EXPLICIT_GROUP_REPEAT
references describe contiguous repeated multi-target sub-blocks in
longer complete ordered plans. The original author-facing family brief
did not require the entire plan to be periodic, but the validator did.
No task score or individual-case quality result exists for that
attempt. Its original freeze and static blockage remain historical
evidence; the developer has not seen the raw requests, their individual
gold plans or independently injected candidates.

This is a narrowly scoped **protocol amendment before first score**,
not an unchanged preregistration, new independent corpus or post-result
adjustment. Do not remove, rewrite or reinterpret the original 48 raw
rows, labels, unique reference golds or history fields. If further
substantive schema discrepancies arise, stop and disclose them before
scoring.

New standalone amendment branch is based on actually checked main
`7465d9eb762ded3619840ab73addf3fed51fa25c` and selectively ports the
three own frozen commits from the original 944fa7d-based branch. Before
amendment, all seven affected project-file Git blobs matched the
original f790 exactly. The preflight model, model-resource hashes,
preflight diagnostics and scoring endpoint are unchanged.

Two and only two pure structural validator changes:

1. EXPLICIT_GROUP_REPEAT accepts any contiguous ordered block of length
   2..4 with at least two distinct app IDs, repeated immediately for
   at least two rounds somewhere in the same complete plan. Other
   explicitly authorized prefix/suffix steps are allowed. Whole-plan
   periodic repetition is still accepted. The existing complete 1..8
   OPEN bound, canonical vocabulary, repeated-target and distinct-app
   checks remain.
2. A group_count diagnostic tag now requires structural compatibility
   with changing exactly one such adjacent repeated multi-target
   block from r>=2 rounds to r-1 or r+1, keeping every surrounding
   prefix/suffix step and the complete 1..8 bound. The evaluator
   independently identifies the actual repeated block from the raw
   request and records its evidence; the pure validator checks only
   that the supplied gold/wrong tuples support such a change, not
   that the block is the intended one. Nonexplicit rows with no
   unique gold cannot carry group_count. The original generic
   multiplicity check remains unchanged and a one-target repeat
   difference is not group_count.

Pure structural dummy tests cover original periodic plans, prefix/suffix
repeat blocks of lengths 2/3/4, gaps/reversal/single-target/overlong
rejection, real +/- one full-group variants, generic single-target
multiplicity wrongly tagged as group_count, moved surroundings and
nonexplicit tags. The structural test fixture corrects its own group
tag to a real complete block change. All 16 pure tests passed; the
scorer import/AST check loaded no model or dataset.

The hypothesis/premise serialization, source identities, role/context
checks, candidate membership ordering and hash salts, list/pair schema,
hard-stratum quotas, strict tie treatment, offline candidate reordering,
raw E/N/C scoring, no-threshold engineering gates and one-pass marker
are unchanged. Thus raw canonical hash should remain exactly the old
one if the same raw corpus is provided. The independent evaluator must
review this amendment, verify that raw hash and zero-inference status,
independently ensure candidate group_count probes are faithful to the
actual block evidence, and freeze candidate/list/pair/payload hashes
again **before any score**; changed candidate constructions/tags can
legitimately change those digests. Keep the original failed prepare
freeze alongside the amended pre-score freeze. Do not call the amended
result an unchanged original preregistration. The developer must not
see the 48 source/gold/candidate content or score. No D/120, model
inference, real action, weight change or default integration was done
for this amendment.
