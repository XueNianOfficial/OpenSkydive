# Synthetic CPU navigation verifier prototype: frozen data and evaluation protocol

Main-derived research base `5429957dd94fa7664797f186f4b2f4046554c12d`.
This is a separate learned *shadow* verifier experiment, not Qwen
fine-tuning or a default/runtime integration. The earlier 64/56/48 spent
language sets and the peer's frozen real-Qwen historical comparison are
not read, trained on or scored by this experiment. Every source below is
newly self-authored synthetic language with a programmatic intent oracle.
There is no claim of independent human or natural-language generalization.

## Pre-training data

Fixed canonical eight-app workbench vocabulary, ordered OPEN plans of
1–8 operations. Explicit sources include plain ordered sequences, local
counts, whole-group repetition, exclusions, full/partial intra-request
replacement, and external replacement with valid predecessor. Nonexplicit
sources separate ambiguous order/count/choice/scope, out-of-contract
content/unknown-app/visual/non-open requests, and unresolved context.
A candidate is labelled EXACT only when it equals the complete
ordered explicit reference, WRONG for an incorrect plan on an explicit
source, and UNRESOLVED for any OPEN proposal to an ambiguous/outside/
unresolved source. These are injected reference/mutation plans, not
actual model generations.

The train/development/calibration catalogs contain 960/192/320 source
rows. Explicit counts 480/96/160; each split balances three nonexplicit
strata (calibration: 54 ambiguous, 53 outside, 53 unresolved). Split
specific phrase realization families and seeded formal mother skeletons
are frozen before training; each mother remains in a single split.
Every exact `(source, context, candidate ordered plan)` is deduplicated.
Identical source text is allowed only within split for minimal valid
versus invalid predecessor pairs. The complete data is reproducible by
`python -m openskydive.duplex.learned_navigation_data`; the adjacent
manifest records actual groups, candidate counts, hashes and **shared
exact plan values** across distinct intent skeletons. Same author,
small app vocabulary, repeated template families and shared plan values
remain correlations, not independent samples. No old pilot rows are used.

Each explicit reference receives up to eight wrong plans from omission,
insertion, adjacent swap/reversal, same-length cross-target count transfer,
duplicate, target substitution, old/revoked prefix and excluded-target
insertion. Distinct mutations are deduplicated; overlapping mutation tags
are kept. Nonexplicit sources receive up to eight plausible or distractor
ordered plans. The same-text external-replacement context pair holds
the candidate plan fixed under synthetic valid/invalid metadata. No
version/cancellation metadata is inferred by the verifier from text.
Unknown or unsupported semantic states do not become correct labels to
make a sample expressible.

## Fixed training and comparison

All model and metric calculations on CPU, at most four threads.
Two comparators only:
- character unigram/bigram hashed bag of source text + candidate app
  multiset/count and context, linear three-class classifier (shortcut
  baseline, no candidate order);
- small learned source-character bidirectional GRU + ordered candidate
  app sequence, context representation and per-candidate cross-attention
  to source. Vocabulary built only from train; unseen characters use UNK.
  It remains a proposal verifier, never a planner or authority.

Fixed initial seeds, class-balanced weighted CE, AdamW, batch size 128.
Bag: 12 epochs learning rate 0.002. Sequence: 8 epochs learning rate 0.0015,
character/app embedding 48, latent recurrent width 32, dropout 0.15.
Choose checkpoint only by minimum weighted development loss within the
fixed run. Evaluate initialization and trained checkpoints; no
hyperparameter hunt on calibration. Fit only a scalar temperature from
the development set on grid 0.5, 0.75, 1, 1.25, 1.5, 2, 3.

Fixed one-sided selective threshold rule: accept an EXACT verdict only
if calibrated P(EXACT) >= threshold, threshold >= 0.5. On calibration
maximize accepted explicit reference count subject to **zero source-level
wrong-ready**, where a source is wrong-ready if any of its incorrect
or nonexplicit candidate plans is accepted. Include explicit reject-all
threshold >1; ties choose the higher threshold. Report all-reject if the
gate cannot accept any reference. Report source and mother-group counts,
false-ready by error/semantic stratum, reference coverage, candidate
precision/accuracy and several fixed risk/coverage thresholds. A
conditional zero-failure one-sided 95% binomial upper bound is
`1 - 0.05 ** (1/n)` for n source/groups, but selection on the same
synthetic calibration rows and family correlations mean **no population
or safety guarantee**. Report threshold failures rather than silently
relaxing the rule. At the same frozen threshold, inspect candidate-order
sorting and removal of context as shortcut/feature ablations, not new
threshold fits. Do not tune on a later independent test.

The eventual independent test must be newly authored and separately
adjudicated after code, model, vocabulary, calibration threshold, and
interface have frozen. Label 120 natural sources (target 60 explicit,
20 each ambiguous/outside/unresolved), include hard minimal
counterfactuals without copying these templates, and report candidate
and source coverage plus wrong-ready at the already frozen threshold.
If a CPU oracle-injected verifier fails, no deployment admission follows.
Actual Qwen proposal output is a separate experiment.

The learned outputs are scores and optional audit classifications only.
No motor/desktop/UI or execution step API; commit authorization always
false. Even perfect synthetic metrics would not establish the
entailment of arbitrary user language or undo a prior effect. Model weights
are retained locally and hashed for the independent evaluator, not a
published runtime change.
