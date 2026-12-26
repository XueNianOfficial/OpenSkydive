# Factorized navigation verifier: calibration passes, independent blind test fails

**Historical negative result; not accepted for dispatch.** The factorized
small CPU verifier reached its pre-registered development and calibration
feasibility gates, but failed the separately authored natural-language
blind test: **0/60** correct admissions and **1/120** source-level wrong
admissions. No real Qwen generation, desktop operation, transport latency,
or action execution was tested by this verifier.

Frozen pre-registration: `b45602d00b274d614a98739ea886fff667631f73`;
implementation/weights source: `90b9157a9b0a36919c22cefb2143c140ef52609f`;
pre-evaluation archive: `cbe9a8ff42991dfe74435f360ea82412d7a1526b`.
Actual tested main base: `3423c85a4379222215d382ef21e7a382ded106b0`.
Main had advanced to `2f67eaa3e14e3a784a6697200a0b43b731a7baa9`
when the historical archive was prepared. This documentation-only update
does not claim compatibility with, or modify, that newer main.

The independently evaluated scoring code and local bundle were frozen
before D input was seen by its evaluator and did not change through the
formal blind evaluation. The precise checkpoint SHA-256 values were:

- source support: `ee15d9be3b2f104c9a1007f7c1b022b49dbac6ec23d3d5086bb22387f52f9248`
- candidate rank/validity: `72825006ba1907dd69b26d559802b58dff6c35d35c6e86b669e66786fe23dba3`
- canonical-LF bundle metadata: `d3227ea42c51ea559bce83c1ad3672ce2fc25315d9d2e5fe73e0d79cbced24cb`

Weights are retained locally and not published. The developer did not
receive D or the formal blind source texts, individual identities,
candidate-level details, or outputs. This report records aggregate results
provided and checked by the independent evaluator/coordinator only. D and
the formal 120 are now spent. They must not be represented as independent
evaluation sets for any model fitted or adjusted after these findings.

Independent audit digests (not a public rerun recipe; raw blind sources,
adjudication and candidate details remain under independent custody):

| Aggregate audit artifact | SHA-256 |
| --- | --- |
| Final 120 merged raw + independent adjudication, canonical | `55b0fc02a6730b4b3a0979fbc96c9f5baa60301cc09859dff5feb6bd233a0dff` |
| Frozen scorer source payload | `17b8ce5e7bb639f4b0e01427180a0de28523e5c7a6a396a843f365197368ae79` |
| Frozen candidate lists | `48a73f6ec9a456a400896a4dde32574b2ab93b2d24a4bc6245b4e1f9261d071c` |
| Unique source-plan pairs | `647d962563a2ebfd533697462743819e9b3e1a886eac1be5ca7607eb69f64bb2` |
| Independent scored tuples | `e7b4b1b63f32ed88f15be0d237bf251cfdc5671902cf61ccf6a16d1b0a255a32` |

A context-reporting label was reconciled during preflight, before any
inference: the missing-history versus no-linked-context distinction shares
the scorer's frozen context embedding index 0. Neither source text nor
numeric model input changed. The final frozen digests above refer to the
reviewed evaluation, not model fitting.

## Three distinct evaluation stages

| Metric | C development (already consumed) | D calibration (threshold selection) | Formal blind, fixed D threshold |
| --- | ---: | ---: | ---: |
| Source/context rows | 161 | 281 | 120 |
| Distinct semantic mothers | 145 | 253 | 117 |
| Explicit, unique complete OPEN gold | 96 | 168 | 60 |
| Conditional rank gold top1 (no rejection) | 63/96 | 130/168 | 10/60 |
| Same-app-bag gold rank beats wrong | 133/148 | 244/261 | 54/81 |
| Correct faithful gold admitted | max 3/96 (C diagnostic grid only) | 6/168 | **0/60** |
| Source-level wrong admission | 0/161 (same C grid point) | 0/281 | **1/120** |
| Wrong unique source-plan singletons admitted | 0/1,288 (same C grid point) | 0/2,248 | **1/960** |

The C column's gate values are development-grid diagnostics, not results
at the eventual D threshold. D used the frozen family/mother and candidate
protocol with independently authored and audited expressions: 168 explicit,
68 ambiguous, 9 outside, 36 unresolved-context sources; 449 candidate
lists and 2,416 unique source-plan pairs. Only the non-OPEN outside subtype
rendered (9): three missing outside subtypes were not filled from the
developer data or silently relabeled. Calibration selected support >=
0.60 and absolute candidate validity >= 0.90 by the pre-declared 49-point
grid, maximizing correct faithful gold with zero wrong sources. At that
selected point there were 6/168 correct faithful admissions, 0/2,248 wrong
singletons, 0/281 wrong sources and 0/253 wrong mothers. These are selection
statistics on a calibration set, rather than independent safety or broad
outside-distribution evidence.

The formal set was separately authored from scratch by two new AI authors
and independently adjudicated from raw requests without access to training
examples, model scores or earlier pilot inputs. Independent label,
ordered-gold and context agreement covered all 120/120 rows. The formal
evaluation used the frozen scorer and D threshold unchanged, with explicit
sources supplied a faithful oracle gold plus fixed wrong candidates and
nonexplicit sources only wrong candidates. The scorer never generates a
candidate or authorizes a real action. No threshold was selected from the
formal blind results. Ambiguous sources accounted for the lone wrong
admission (1/20 in that class) involving a target that the request did not
uniquely authorize. Across distinct formal mothers the wrong-admission
count was 1/117. Gold singleton admissions were also **0/60**.

These tests measure source/candidate classification in shadow, not model
action accuracy. All outputs remain `commit_authorized == False`; the
verifier must not be integrated into the default action or fallback path.

## What the aggregates falsified

- The ranking improvement on C (63/96 conditional top1, 133/148 same-bag)
  and D (130/168, 244/261) does not transfer to the new raw-language blind
  set (10/60, 54/81). Independent threshold selection did not rescue
  coverage: D accepted six correct faithful candidates, blind accepted none.
- Blind explicit-source support median was 0.964715, but correct gold
  validity median was only 0.165235; even the highest gold validity was
  0.885054, below the frozen 0.90 gate. The zero gold-singleton coverage
  therefore cannot be attributed merely to selecting the wrong member
  of a candidate list. Absolute validity is a direct bottleneck on these
  sources.
- The ambiguity boundary remains unsolved: median ambiguous-source
  explicit-support probability was 0.813747; 13/20 ambiguous sources were
  predicted explicit by the support head. The highest wrong ambiguous
  candidate validity was 0.904037, above the frozen gate. A high support
  probability is not uniqueness or authorization evidence.
- Across the three same-text valid/invalid context pairs, valid context
  gave higher explicit-support probability in 3/3, but higher candidate
  validity in 0/3. This is consistent with the earlier C diagnostic of
  support 16/16 versus validity 2/16, but neither statistic establishes
  causality or proves larger-context performance. The model consumes a
  supplied coarse context category, rather than verifying historical
  requests, actual receipts or effects itself.
- The developer did not inspect individual formal cases. Distribution
  shift between controlled template renderings and fresh independent
  authored language, deficient validity supervision on nonexplicit
  sources, and coarse metadata dependence are plausible failure
  mechanisms, not demonstrated causal explanations.

For orientation only, hypothetical one-sided exact 95% binomial bounds
under independent identical draws are: wrong source 1/120 upper 3.8921%;
wrong mother 1/117 upper 3.9903%; wrong singleton 1/960 upper 0.4932%;
correct admission 0/60 upper 4.8703%. Nested candidates, common authors,
paired contexts, related mothers and deliberate candidate sampling make
the i.i.d. premise unsuitable for a deployment guarantee. The singleton
denominator in particular does not represent 960 independent users or
action opportunities. The observed nonzero wrong source and zero correct
coverage suffice to reject the candidate, regardless of those bounds.

Do not lower thresholds, switch checkpoints, add lexical exceptions,
or refit and then report this same formal set as held out. Existing
weights remain frozen, and there will be no rerun of D or formal 120 to
turn this result into success.

## Proposed next experiment (not implemented or approved for execution)

**Question:** Can an independently pretrained Chinese-capable semantic
relation model distinguish a complete ordered OPEN intent from minimally
different but unauthorized alternatives on natural-language sources,
before any task-specific fitting? This is an independent slow-verification
question, not another small character-model hyperparameter search and
not a repeat of Qwen decoding/binding coverage. Existing V3 can remain a
fast proposal source; the public peer language-only protocol at
`944da7d66568c76e6c34f0151cf79f51314b96cc` studies decoding/binding on its
separately defined spent fixtures, not this independent candidate relation.

1. Before acquiring or running a verifier, freeze one independently
   pretrained multilingual/Chinese entailment-capable model revision and
   license, inference precision, source/hypothesis serialization, score
   definition, resource budget, and stopping criterion. Confirm Chinese
   semantic supervision and audited artifact hashes. No checkpoint
   selection using D or formal 120. Initial study is frozen inference only
   on CPU, at most four threads, with a stated wall-time cap; not a new
   task-specific training run or GPU benchmark.
2. Treat exact original user request plus independently checked revision
   evidence as premise, and a complete ordered sequence of OPEN targets
   (with duplicates and exclusion/revision scope retained) as the
   hypothesis. Score whether that complete sequence is supported, not just
   whether all app names are mentioned. Compare direct support scoring
   and a predeclared contrast against mutually incompatible plans
   (omission, addition, same-bag order, count transfer and revoked scope).
   A lexical match is not entailment, and model entailment is not authority.
   There may be multiple plausible plans under an ambiguous source.
3. Keep transaction validation outside the learned model: validate trusted
   session, adjacent version, strict event-clock relations, actual
   predecessor plan availability and current request digest/epoch. Where
   history or the requested scope cannot be established, explicitly return
   unresolved/clarify. A metadata validity category alone never proves an
   old plan, and a subsequently canceled action's already observed effect
   cannot be undone by a language decision.
4. Freeze a fresh natural-language feasibility pilot independently of the
   model developer and all prior renderers: proposed 48 sources, 24
   explicit and 24 nonexplicit (ambiguity/outside/unresolved represented),
   with two independent author sources, raw-only second adjudication, and
   fixed oracle candidate lists plus unique hard negatives before scoring.
   Keep linked context pairs as shared mothers. Use no generated blind
   samples from prior runs. Report individual candidate correctness only
   through aggregate error classes and count distinct authors/mothers.
5. Pre-register the feasibility gate before any model scoring: at least
   12/24 explicit faithful top1; at least 75% strict wins both in a
   predeclared same-app-bag order contrast stratum (at least 24 unique
   wrong pairs across at least 12 explicit source groups) and in a
   multiplicity or group-count contrast stratum (at least 12 unique wrong
   pairs across at least 8 groups); and at least 75% strict cross-source
   wins comparing each explicit gold's relation score against each
   nonexplicit source's highest wrong-candidate score. Ties count as
   failures. If the planned contrast strata are undersupplied, the pilot
   is insufficient rather than silently weakening a gate. These proposed
   engineering gates are not error-rate safety bounds. Unlike the previous
   calibration search,
   initially inspect threshold-free ranking and predeclared fixed
   entailment/contrast scores; do not claim a calibrated safe gate from
   this pilot. If there is no genuine semantic discrimination, reject
   without tuning the pilot. If promising, use a **different** independent
   calibration corpus with a frozen source-level wrong-admission constraint,
   then a separately authored formal blind set with an untouched decision
   gate. Any subsequent fitting uses a genuinely separate, richer
   semantic supervision corpus, not these evaluation sources.
6. Keep the slow verifier outside the dispatch loop during this research.
   A fast proposal can arrive while vision and action scheduling continue,
   but no action is authorized by an unfinished, stale or ambiguous
   language judgment. Compare candidate-only semantic quality separately
   from actual fast-proposer generation quality and separately from
   slow-stage service time/queueing/cancellation. No claim of a <30ms
   verified action or action-level success follows from a semantic score.

This plan changes the source of semantic information (independent
pretraining and controlled contrast) rather than trying another lexical
grammar, scratch-small-model threshold, or listwise null weight. It is a
falsifiable proposal, not a claimed improvement. A pretrained relation
model can also fail on pragmatic ambiguity, exact quantities and order;
only fresh independent evaluation could justify further research.
