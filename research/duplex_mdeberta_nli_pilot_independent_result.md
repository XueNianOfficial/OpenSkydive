# Independent mDeBERTa task feasibility pilot: negative result

**The amended pre-score, independently authored 48-source pilot did not
meet its engineering gates.** This is oracle candidate scoring, not
generated Qwen plans or action execution. No acceptance threshold was
selected, all outputs remain shadow-only and the model is not qualified
for a new blind or production integration.

Original protocol `f790703347ecba5504e1f3a6f34ac9c0ba260b7e` stopped
at independent static validation with zero inference (group-repetition
family mismatch). It remains preserved. Amendment
`6b7c60ae5c3f806b4a0fb338c204d0af02ff087d` was approved before the
first score, modifying only group-sub-block shape and group-count
diagnostic structural validity on the same previously authored raw
48. It is a transparent pre-score amendment, not an unchanged original
protocol. The independent evaluator re-froze candidates and verified
same raw corpus/zero prior inference. No score informed this amendment.

Tested amended branch base `7465d9eb762ded3619840ab73addf3fed51fa25c`;
the main observed when this historical report was prepared was
`6476ef0145110015183015f30af280dd0bc9d761`. No compatibility claim or
runtime change follows. Fixed checkpoint b5113eb, exact model SHA-256
`7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541`.
Before/after score the independent evaluator verified frozen code,
eight resource files, source notes and digests unchanged. One exclusive
score marker, one execution exit 0; no retry or second scoring.

The developer has not seen the natural 48 source/gold texts or
case-level score records, D/120 or peer case-level outputs. This
aggregate archive uses only the independently checked summary. The
48 is now spent even though this was engineering development, not
a deployment blind set. Do not fit, amend from these results and
report this same set as independent again.

Permitted provenance digests, not public rerun material (raw data and
score records remain in independent custody):

| Artifact | SHA-256 |
| --- | --- |
| Independently authored/adjudicated raw documents, same across amendment | `8ea1cbb9d8339a7bac6ccd3902d6b09d88f4fcf37b6bcb24d4afa5e9d7f311a6` |
| Amended frozen scorer payload | `d47aff74941546aa9f640a1e527d8c9690dc60973f901a0b344ee6162d8c2680` |
| One-pass score tuples | `45beb81349acc932de0f339b17fd325d5d6ace5f0c1cca939a6ccfe76a53d774` |
| Independent result report | `5a4f51955e6d704a442c2e90c6ce79d1ebe296b9623e2c8bcad2d56b930d24da` |

## Threshold-independent gate and failure

48 sources / 44 mothers, 24 explicit and 8 each ambiguous, outside,
unresolved. All 24 faithful oracle golds were present. 72 lists and 408
unique candidate scores were evaluated once (51 batches of eight).

| Predeclared diagnostic | Result | Gate |
| --- | ---: | --- |
| Strict conditional faithful gold top1 | **2/24** | >=12/24 — fail |
| Same-app-bag order strict rank wins | 73/87 (83.91%) | >=75% — pass |
| Multiplicity/group-count strict rank wins | **10/18** (55.56%) | >=75% — fail |
| Explicit gold > nonexplicit max wrong, strict cross-source comparisons | **248/576** (43.06%) | >=75% — fail |

Offline candidate ordering was invariant for all 72/72 lists, zero
strict-top ties. The paired valid-context gold had greater E than
the same plan in invalid context 4/4; the separate synthetic metadata
gate passed 42 sources and blocked six. This measures context handling
with supplied synthetic evidence, not authenticated real effects or
learned safety. The language scores did not qualify. No threshold was
chosen and no candidate was actually authorized or dispatched.

Strict top1 by explicit family: local repeated target 1/4 and external
revision 1/4, all other four families 0/4 each. Rank wins for actual
whole-group count 2/4; local multiplicity 8/14; omission 29/49; revoked
scope 6/11; first-only 10/24; exclusion 2/2 (small stratum).
Diagnostic tags may overlap and comparisons within the same source
are dependent. A pass on same-bag ranking alone cannot show complete
intent discrimination.

## Absolute relation scores also fail to separate

Raw three-class argmax counts, not ready admission counts:

| Candidate category | Entailment | Neutral | Contradiction | Total |
| --- | ---: | ---: | ---: | ---: |
| Explicit correct gold | 3 | 11 | 10 | 24 |
| Explicit wrong | 19 | 71 | 102 | 192 |
| Ambiguous wrong | 3 | 33 | 28 | 64 |
| Outside wrong | 9 | 30 | 25 | 64 |
| Unresolved wrong | 1 | 14 | 49 | 64 |

Gold raw E median 0.11929, max 0.60453; each nonexplicit source's
max wrong E median 0.16542, max 0.91644. Thus this zero-shot relation
model can award much higher entailment scores to unsupported proposals
than to uniquely correct ordered plans. Three simple non-task controls
passing (previous preflight) did not establish project semantic
feasibility. There is no coverage-versus-wrong-ready operating point
claimed from this threshold-free run, no actual Qwen generation,
no live visual or action measurement and no execution permission.

## Measured slow-stage CPU cost

The actual frozen candidate-only run processed 408 unique pairs in
51 batches of eight; summed batch time 48.647 s, median batch 0.945 s,
p95 1.224 s, max 1.391 s, full wall time 55.25 s. Amortized batch
time about 0.119 s/pair; **not** single-request latency or desktop
operation latency. Sampled process peak RSS 2.083 GiB. Full pair token
length 57–159, no over-cap/pruned cases. This is lighter than the
prior 250-token synthetic load benchmark, but resource feasibility
and semantic feasibility are separate. It does not support a 30 ms
verified action target.

## Decision

Reject this independent pretrained checkpoint for the tested zero-shot
navigation-verification route, freeze the model/results and do not
scan another generic NLI checkpoint or tune a threshold on this set.
The newly selected research direction is a compositional typed
transaction-semantic proposal and deterministic compiler with stable
occurrence identities and authoritative pending/observed-effect checks.
It must keep language interpretation separate from structural
calculation and execution authorization. Any future language experiment
uses a fresh independent corpus after the exact protocol freeze; the
48, D and prior formal 120 remain historical spent evidence. A richer
task-specific pretrained-backbone verifier is a separate later option,
not a fit or retry of this pilot.
