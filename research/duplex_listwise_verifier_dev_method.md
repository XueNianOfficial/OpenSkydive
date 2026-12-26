# Listwise/null developer implementation freeze (before training)

Implementation base `c0669eccf3e7462be43a60ef1473c284b0720fbb`.
The preregistration `3f525e978708f808ab46106f10235986e01971db` is
selectively ported as `19ddf69` without modifying its five files; formal
mother and candidate hashes reproduce exactly on the current base.
The independent A/B/C render manifest is frozen as `1bcdcef`.
Calibration author D is not available to this developer/trainer.

## Data retained

Review approved 115 exact authored JSONL lines: A43, B39, C33, with
reviewer exclusions recorded in the adjacent review manifest. The
separately approved renderer compatibility rule removes A42, B45, C32;
UNRESOLVED_OLD replacement placeholder D binds the formal mother's
one role A (the original string and label are unchanged).
OUTSIDE approved subtype mappings A40/B43/C31 non_open and A41/B42
visual_state; missing content/unknown-app roles are not filled with
other families. All 80 retained train and 32 retained dev templates
are used. Actual train 834 sources/375 mothers, development 161
sources/145 mothers; no duplicate or cross-split text collision.
Train 1,314 candidate lists / 10,512 plan memberships / 7,152 unique
source-plan pairs, development 257 / 2,056 / 1,384. Same mother IDs
keep paraphrases, context pairs, and faithful/withheld lists together.
See the frozen developer data manifest for exact hashes and missing
families. Data is independently AI-authored and semantics-reviewed,
not a human sample.

## Fixed CPU comparator and learning config

Both models share the same source-char BiGRU, weak partial app/count/
order/negation/revision alignment tags (no full-source lexical gate),
context embedding and candidate position-aware GRU with cross attention
to source. Unknown text is retained as characters/UNK, not a rejection
rule. Char and candidate embeddings 48, weak tag/context embeddings 16,
recurrent width 32, head dropout 0.15. Every list has eight candidate
plans and a separate null.

- Pointwise comparator: three-class per-candidate exact/wrong/unresolved
  CE with inverse-frequency mother/list weighted class weights, plus
  0.25 source-supportability CE. Candidate score = exact log odds
  versus both other classes; null score fixed zero. Same source head
  as listwise comparator. This is a controlled per-candidate learning
  baseline, not a rerun of the old trained candidate/model.
- Listwise: learned candidate/null scalar scores, listwise CE target
  exact-or-null + 0.5 mean hinge pairwise margin (margin 1)
  against all non-target choices + 0.25 source-supportability CE.
  Formal mother/source/list weights as preregistered, so duplicate
  negatives and the two explicit lists do not double source support.
  Model inputs never include family/skeleton/author/label/target
  position. The metadata is used only for Group loss, diagnostics
  and synthetic context validity categories.

CPU four threads, batch 16 lists, AdamW lr 0.0015 and weight decay
0.01, gradient clipping 1.0, seed 621173, eight fixed epochs each
pointwise/listwise, total bound 300 seconds. Retain checkpoint per
model by minimum mother-weighted development listwise CE (for
pointwise use exact-log-odds-plus-null scores). Fit separate
listwise and support scalar temperatures on dev using the
pre-registered grid {0.5,0.75,1,1.25,1.5,2,3}. Primary model is
the one with lowest temperature-scaled mother-weighted dev
listwise CE, ties listwise. Both comparators remain frozen for
independent calibration evaluation; do not choose a new primary
using D results. Report initial and trained dev ranking/top1,
support confusion, faithful/withheld/nonexplicit null, same-bag/
other mutation rankings and same-text context rank contrasts.

No threshold is fitted on development, and no calibration source
is read. An independent evaluator may instantiate reviewed D via
the same static renderer, using the frozen reviewed subtype and
placeholder compatibility rules and removing collisions against
the actual A/B/C corpus. Use local frozen safetensors and
`score_sources` then the pre-registered `calibrate` grid exactly
once. Keep D examples and scores withheld from developer until
weights and rule freeze. The gate checks wrong singleton candidates
even when a correct plan is top-ranked and also checks withheld-gold
lists. If D loses all nonzero supported coverage, do not consume
the formal 120-source blind pilot.

All scores/weights are CPU shadow-only, no output authorizes a motor
action. No real model generation, GUI, device I/O or default-path
changes. Local weights and bundle metadata remain in ignored
artifact output pending review.
