# Learned navigation verifier: synthetic CPU calibration failure

**Historical evidence, not current-main compatibility.** This run used
main base `5429957dd94fa7664797f186f4b2f4046554c12d`, pre-training
data/protocol commit `0555b6bc6af81ff34adaf481f0e0b5130ef64162`, and
frozen training implementation `7ca48a56fea8e07cfadae078808934d6cead4fe6`.
At this report main had advanced to
`a50cacc2826986706cf2676ab206ecb02828f65c`; no compatibility with that
newer main was tested. This documentation records the historical run
without altering training code, threshold, model, or any default/runtime
entry point.

## Pre-registered run

The new self-authored synthetic corpus (not the old 64/56/48 pilots) used
960 train, 192 development, 320 calibration source/context rows; 892,
179, 298 unique semantic mother groups respectively, with 68, 13, 22
same-text valid/invalid context pairs kept in-group. There were 7,566 /
1,515 / 2,534 ordered reference/mutated candidates, including 812 / 164 /
272 same-app-bag wrong candidates. Realization families and source text
are disjoint across splits, but author, small vocabulary, related sources,
and shared exact plan values correlate observations. This is a synthetic
stress experiment, not independent human language evaluation.

CPU only, four threads, 30.642 seconds measured training/evaluation/save
interval. Both fixed models trained from random initialization: hashed
character/candidate-bag linear baseline and character BiGRU with ordered
candidate cross-attention. The former cannot separate same-bag plan
permutations. No Qwen, GPU, browser, native desktop, actual action,
inference/dispatch timing, or independent test set was run. The 120-source
future independent test remains **unconsumed** because the pre-registered
calibration gate yielded no positive coverage.

## Training and changed candidate classification

Raw argmax is a diagnostic, not the calibrated shadow decision.

| Model / split | Candidate argmax accuracy, initial → trained | Exact refs classified exact, initial → trained | Any wrong-ready source, initial → trained |
| --- | ---: | ---: | ---: |
| Bag / development | 34.06% → 56.11% | 30/96 → 9/96 | 93/192 → 20/192 |
| Sequence / development | 45.94% → 59.14% | 6/96 → 16/96 | 20/192 → 24/192 |
| Bag / calibration | 33.35% → 52.41% | 53/160 → 9/160 | 143/320 → 20/320 |
| Sequence / calibration | 46.21% → 54.62% | 12/160 → 21/160 | 32/320 → 46/320 |

Bag best weighted development CE was 1.04193 at epoch 3, despite continued
train improvement to 0.56031 by epoch 12 (development CE 1.16322).
Sequence best weighted development CE was 1.89528 at epoch 1; by epoch 8
train CE fell to 0.32184 but development CE worsened to 3.55846. This is
substantial overfitting to synthetic realization families. At the
trained argmax the sequence has more exact references than the bag
baseline, but also far more wrong-ready sources and no safe coverage
gain. Overall candidate accuracy is not a valid substitute for selective
semantic authorization.

## Calibration gate: zero useful coverage

The pre-registered temperatures selected on development were 0.5 (bag)
and 3.0 (sequence). On calibration every tested probability threshold
>=0.5 yielded zero accepted candidates, including zero exact references.
The fixed rule chose the higher explicit reject-all threshold
`1.000001` for both, rather than lowering thresholds or tuning the
gate after seeing this failure.

| Frozen selective threshold | Exact refs admitted | Wrong-ready sources | Wrong-ready groups |
| --- | ---: | ---: | ---: |
| Bag 1.000001 | 0/160 | 0/320 | 0/298 |
| Sequence 1.000001 | 0/160 | 0/320 | 0/298 |

Zero wrong-ready here is **vacuous**: nothing was accepted, so it does
not establish safety or useful language generalization. The conditional
descriptive one-sided 95% binomial zero-failure upper bounds are
0.9318% (320 sources) and 1.0002% (298 mother groups), respectively.
The threshold was chosen on these same related synthetic rows, so neither
number is a population confidence guarantee. The route remains shadow-only,
`commit_authorized == False`, and a later real deployment gate is not
authorized.

## Error and shortcut diagnostics

Pre-calibration trained argmax:

| Diagnostic | Bag | Sequence |
| --- | ---: | ---: |
| Wrong candidate plans | 46/2,374 | 111/2,374 |
| Wrong-ready explicit sources | 19/160 | 37/160 |
| Wrong-ready ambiguous sources | 1/54 | 8/54 |
| Wrong-ready unresolved-context sources | 0/53 | 1/53 |
| Wrong-ready outside sources | 0/53 | 0/53 |
| Accepted same-bag wrong candidates | 17/272 | 36/272 |

Sequence mutation-level accepted counts (overlap between mutations is
possible): deletion 22/153, swap 20/153, reversal 21/153, substitution
17/160, excluded-target insertion 2/23, old revoked prefix 1/46.
Sorting the learned sequence candidate order (same fixed model)
changed raw argmax from 21 gold / 111 wrong candidates to 23 / 115,
with same-bag wrong admissions rising 36→42. This indicates that the
trained order-sensitive architecture did not yield strong enough order
discrimination.

On the 22 identical-source/context counterfactual pairs, both trained
models ranked valid context higher on 22/22; however joint raw-argmax
valid acceptance plus invalid abstention was only bag 5/22 and sequence
7/22. Erasing the context feature gave 0/22 joint successes for both.
Strict floating-point rank comparisons in identical ablated inputs
can differ slightly across batching; they are not evidence of context
information where the feature is absent. This controlled rank result
does not prove that the network grounds natural revisions correctly.

## Weight, protocol and reproducibility inventory

The weights are **local-only**, ignored by Git, and not in this report.
Both were loaded from verified CPU safetensors and a developer control
correctly received an audit abstention at the frozen threshold; no
retraining was performed. The adjacent canonical-LF JSON files are the
actual full training report (including all epoch logs / curve / ablations)
and the bundle metadata (vocabulary, selected model thresholds, exact
weight digests, data hashes), with line endings normalized but JSON
content otherwise unchanged.

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Local bag.safetensors (3,120 parameters) | 12,632 | `0ceb59a5b930d6e38ba924eec8ecb5288e2f483927bf2ad6666638970d7d43e3` |
| Local sequence.safetensors (56,995 parameters) | 229,772 | `707efda32ce7c928bef7385c18aad2320132cecad44011d29ef7c2cf7578519a` |
| Published protocol Git blob | 6,006 | `2458f5eb5019ba4cfce4f7837ea303ca9c9904724bf3eeb6c806c192896fa81c` |
| Published data manifest Git blob | 3,209 | `cea8008a1f62c30211fb22f504c7995586dc5e8821ae22545bc47c1a4fb331ea` |
| Canonical-LF result JSON | 116,877 | `25a7e0565cf671484c7f181944fb4b99f61f17d4061445484021e2b59264b6f1` |
| Canonical-LF bundle metadata JSON | 3,906 | `12ff6dead0b2dabcfbb5a5df54d7a0f71febc42107206009005f900e31af7000` |

Raw local Windows result SHA is
`db367553fc590cf0653f1ea2104a44003073b6aa2f4e16182f9598deb98b6a56`
(121,508 bytes) and bundle metadata SHA is
`543b00950756553edb1d3e6ac2fea8b19a181fa5d9d67fc9490645c5c24559a4`
(4,130 bytes); differences from canonical JSON digests are CRLF→LF
normalization only. The synthetic source generator is deterministic with
the pre-registered seeds and exact data-manifest hashes; no raw external
or private user source records were used.

Reproduce in a fresh checkout of the frozen implementation with a clean
ignored output directory. The trainer refuses to overwrite existing
outputs; this is a reproducibility prescription, not a second evaluation.

```console
python -m openskydive.duplex.learned_navigation_data
python -m pytest tests/test_duplex_learned_navigation_data.py tests/test_duplex_learned_navigation_verifier.py
python -m tools.train_duplex_learned_navigation_verifier
```

## Next falsifiable design (not implemented here)

The observed failure is not cured by changing the numeric threshold. A
new independently sourced corpus with varied natural expressions is
needed, grouped by authors and intent families. Compare a per-source
**entailment ranking** objective (exact candidate versus same-bag/count
and negation/revision counterfactuals, with an explicit null/abstain
alternative) to the independent per-candidate classifier. Pairwise
margin or listwise losses can penalize a wrong order/count ranked ahead
of the correct plan, rather than allowing overall class accuracy to
dominate. Separate source-supportability and candidate-compatibility
heads and partial token-alignment features may help; do not reintroduce a
whole-sentence lexical gate. Calibrate on a fresh split with source-level
wrong-ready/coverage, and only proceed to a new independent blind
evaluation if calibration has nonzero supported coverage under its
pre-registered gate. Preserve deterministic app typing, source/epoch
integrity and verified transaction context; learned scores never grant
real action authority or undo a previous effect.
