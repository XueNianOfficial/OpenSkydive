# Factorized support / conditional ranking / absolute validity: preregistration

Actual main at start:
`3423c85a4379222215d382ef21e7a382ded106b0`. The independent listwise
mother/candidate protocol `3f525e9` and reviewed A/B/C generator
`1bcdcef` are selectively ported here as `df1fc8a` and `ae7c142`.
Both data manifests reproduce exactly. No previous trained model or
weight, old spent public pilot or peer real-Qwen output is read.
No new source or semantic label is authored for this engineering
iteration. A/B are training; C remains already-consumed development.
D has not been read, executed, or shown to the developer. Formal
independent 120-source pilot remains unconsumed.

## Failure hypothesis and controlled change

Previous listwise/null training collapsed to null on all 257 C lists,
including 96/96 faithful explicit lists, although gold outranked wrong on
525/672 pair comparisons. Conditional real-candidate top1 was
pointwise 24/96 vs listwise 21/96; same-bag gold wins 78/148 vs
76/148. Equal-mother weighting with withheld-gold and nonexplicit
groups gives null 70.8% of train target mass. This is a descriptive
correlation, not a proven causal relationship. Test a materially
separate architecture/objective rather than adjust thresholds or
relabel source data.

Three heads, with no null score competing against real candidate
ranks. The source support encoder and candidate encoder are separate
models with no shared parameters or gradients between them. Candidate
rank and validity heads share a candidate encoder but receive no list
membership/position, gold label, source family/author/split or number
of alternatives as input. Each candidate score depends on the same
raw source and a single ordered bounded OPEN plan, independent of
whether other candidates or gold were supplied.

1. **Source-only supportability.** Input raw source plus externally
   derived context category. Output explicit / ambiguous / outside /
   unresolved-context. Train on all reviewed source/context rows,
   equally weighted by mother then realization, inverse effective
   class-frequency CE. No candidate plans or ranking/null gradients.
2. **Conditional ranking.** Train only explicit source rows' faithful
   eight real candidates (gold + seven wrong): eight-way gold rank
   cross-entropy, plus 0.5 weighted pairwise hinge
   `max(0, 1 - score_gold + score_wrong)`. No null logit, no withheld
   target, no nonexplicit source contributes. Wrong pairs grouped
   into hard vs remaining; split weight half to each group when both
   nonempty, uniform within group, otherwise all to present group.
   Hard means same app multiset or mutation label in count-borrow,
   drop-repeat, group-count-transfer, drop-group-repeat, duplicate,
   temporal-negation, excluded-insert, revoked-prefix or old-only.
   Formal mother then explicit source realizations are weighted equally.
3. **Absolute candidate validity.** Train a separate binary exact
   probability head on the single source + ordered candidate
   representation, using all unique explicit-source candidates in
   faithful and withheld-gold lists. Gold has weight 0.5; all wrong
   unique plans together weight 0.5, with the same within-negative
   hard/remaining rule. A withheld list contributes the extra known
   wrong candidate once, not repeated shared negatives. The validity
   head sees the candidate individually, cannot access a set ID,
   presence of gold, rank order or list size. No nonexplicit source
   is given an invented positive plan; nonexplicit is handled by
   independent source support, with combined validity safety tested
   on their wrong candidate plans. Candidate encoder objective is
   conditional rank CE + 0.5 pairwise margin + 1.0 weighted binary
   validity CE. Source support is trained separately.

## Fixed encoders and bounded training

Both models use train-only character vocabulary, 48-char embedding,
16 weak tag embedding, 8 source-position embedding, bidirectional
GRU width32, context embedding16, mean/max source pooling and 0.15
head dropout. Weak tags identify reviewed app mentions and simple
count/order/negation/revision cues without proving full source semantics.
Unknown text remains raw characters or UNK. Source support MLP48→4.

Candidate encoder adds 48-dimensional app+step position embedding,
8-dimensional occurrence index within app, 8-dimensional total app
count and 16-dimensional previous-app→current-app transition
embedding. Queries attend to source states with a fixed +1 bias for
exact recognized matching app tags (not a hard gate), then ordered
candidate GRU width32, source/context/plan feature pooling and MLP64
heads for rank score and validity logit. Both candidate heads score
one candidate independently; vectorizing a group does not pass other
candidate features to the head. No actual motor actions or real
language-model inference.

CPU ≤4 threads; fixed eight epochs each, support batch32 sources,
candidate batch16 explicit source groups, AdamW lr0.0015, decay0.01,
clip gradient1.0, seeds621181 (support) and621182 (candidate).
Total training budget300 seconds. No hyperparameter sweep. Use
mother-normalized weights as above. All code/model/score/grid are
frozen before any independent D evaluation.

## Context shortcut audit and frozen comparisons

No additional context examples or labels were added to the corpus.
The actual source strata before training:

| Split | Context | Explicit | Ambiguous | Outside | Unresolved |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | absent | 396 | 200 | 50 | 0 |
| Train | verified valid | 84 | 0 | 0 | 20 |
| Train | invalid | 0 | 0 | 0 | 84 |
| Dev | absent | 80 | 39 | 5 | 0 |
| Dev | verified valid | 16 | 0 | 0 | 5 |
| Dev | invalid | 0 | 0 | 0 | 16 |

The source head can use synthetic validity as a shortcut; valid does
not imply a plan, because valid-but-unknown-predecessor remains
unresolved. This imbalance is a limitation, not repaired by changing
gold. Candidate valid-vs-wrong contrasts within the same explicit source
hold context fixed. Preregister context-feature removal on C at frozen
weights with no threshold refit, reporting support confusion and
same-text external context pairs. No author D input is used.

Checkpoint rule: support chooses minimum weighted development CE
(tie earliest epoch). Candidate chooses highest conditional real-plan
gold top1 on C, then highest same-bag pair wins, then lowest balanced
absolute validity BCE on C, then earliest epoch. No null ranking score
can enter this selection. Fit only support softmax temperature and
binary validity sigmoid temperature on C on fixed grid
{0.5,0.75,1,1.25,1.5,2,3}; ranking remains raw. Report before/after
rank among real plans (same fixed candidates and denominators as
previous model), pairwise wins by mutation, support confusion,
validity and context contrasts.

## Frozen engineering feasibility gate (C is not independent calibration)

To request independent D evaluation, all must pass on C:
- conditional real-plan gold top1 ≥36/96 (prior best 24/96); and
- same-app-bag gold outranks wrong ≥89/148 (prior best 78/148); and
- at least one correct faithful candidate eligible under the fixed
  threshold grid **with zero wrong-ready source, including every wrong
  singleton against the same absolute thresholds**.

For C diagnostic only, enumerate the support and validity probability
thresholds independently in {0.5,0.6,0.7,0.8,0.9,0.95,0.99}; include
reject-all. A list accepts only the highest conditional real-plan
candidate if both support P(explicit) and that candidate P(valid)
meet their thresholds. Do not fall back to a lower-ranked item if top
fails. A singleton uses those same two absolute gates, independent of
list composition. Any wrong single candidate that passes is a
wrong-ready source even if ranked below gold in the list. Similarly
test missing-gold lists and nonexplicit source candidates. Report
faithful correct top-plus-gate, gold singleton coverage, wrong
singleton pairs/sources/mothers and wrong lists, exact rank/validity
separately. C nonzero coverage is an engineering gate, **not a
calibration or safety estimate**. C grid evaluation cannot choose
deployment thresholds. No D or 120 pilot if a gate fails; archive
negative result without retuning.

If all C gates pass, freeze models, vocab, input transforms, score
temperatures, grid and exact artifacts before independent D. D alone
chooses threshold pair maximizing faithful gold accepted subject to
zero wrong-ready source over faithful, withheld, nonexplicit and all
wrong singleton checks; ties select higher support then higher
validity threshold; explicit reject-all if no positive coverage.
Only successful D nonzero calibration can justify consuming the
fresh formal 120-source independent pilot. All learned scores remain
shadow-only; commit authorization unconditionally false. This
changes neither runtime nor execution and cannot undo prior effects.
