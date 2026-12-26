# Factorized support/rank/validity: C development feasibility passes

**Development only, not independent calibration or real Qwen accuracy.**
Implementation/weights source commit
`90b9157a9b0a36919c22cefb2143c140ef52609f`, new protocol
`b45602d00b274d614a98739ea886fff667631f73`, actual tested main
`3423c85a4379222215d382ef21e7a382ded106b0`. Prior formal mother and
A/B/C rendering commits were selectively ported unchanged as
`df1fc8a` and `ae7c142`; mother, candidate and actual source hashes
match the previously frozen manifests. By this report, main had
advanced to `fef701b3ac2bc579fb91bc328ca61ac1eb603153`; no
new-main compatibility or runtime benefit is asserted.

The independently authored A/B synthetic training corpus and previously
consumed C developer corpus are exactly the same as the previous
listwise experiment. No D file, official 120-source blind set, old
spent 64/48, or peer model output was accessed. Train 834 source/context
rows (375 mothers, 480 explicit); development 161 (145 mothers, 96
explicit). CPU four threads, fixed eight epochs per independent model,
12.295 seconds measured complete training/evaluation/save interval.
No real Qwen, GPU, desktop, motor or latency benchmark. There is no
execution authority.

## Controlled structural change

Previously, global null competed with candidate scores and dominated
all C lists, even faithful gold lists. Here supportability has its own
source-only encoder/weights/CE. Candidate encoder sees only explicit
training sources: eight real candidates for conditional rank CE +
hard-negative margin, and independently scored unique single
candidates for balanced binary absolute validity (gold versus wrong).
Withheld-gold negatives contribute only as individual validity examples,
not a global null winner. Ordered candidate features include relative
position, occurrence index, repeat count, adjacent transition and weak
source app alignment; no identity of gold, candidate set size or other
candidate features enter the head. A validity score does not authorize
an action. The inference gate remains two absolute probabilities plus
highest conditional rank, and must reject incorrect single proposals
as well as multi-candidate wrong lists. Context category is not a
substitute for meaning.

## C developer results, before → after

| Metric | Initial → trained |
| --- | ---: |
| Source support classification correct | 5/161 → 138/161 |
| Conditional gold top1, no null | 6/96 → **63/96** |
| Candidate rank: gold wins pairwise | 308/672 → **630/672** |
| Same-app-bag gold beats wrong | 73/148 → **133/148** |
| Absolute validity gold > wrong unique candidates | 400/768 → **722/768** |

The old pointwise/listwise conditional real-plan top1 on this same C
candidate set was 24/96 and 21/96; same-bag pair wins 78/148 and
76/148. New count borrowing 26/27, adjacent swap 93/96, repeated
group transfer 9/9, repeat deletion 24/27; old-only still 11/25,
excluded insertion 7/9 and reverse order 74/87. The comparison uses
the same C data/candidate denominators and is known development,
not an independent natural-language test. These are conditional
oracle-injected candidate scores, not generated plans or successful
actions.

The support classifier's C confusion (actual rows, predicted columns
explicit/ambiguous/outside/unresolved) is
`[[80,0,0,16],[5,34,0,0],[0,0,5,0],[2,0,0,19]]`. There remain 16
explicit rows judged unresolved and some false explicit support.
Removing context at frozen weights (no retraining or threshold refit)
changes support accuracy 138→132/161, conditional top1 63→62/96,
same-bag 133→131/148. In the 16 valid-invalid same-text pairs,
support probability valid>invalid is 16/16 with context and 0/16
without; absolute validity valid>invalid only 2/16 with context.
This confirms that the independent support/context gate still matters:
candidate validity is learned only on explicit sources and is not
an authority to accept an invalid predecessor.

## Pre-registered C feasibility gate — passed, but narrow

- Conditional gold top1 >=36/96: **63/96**, pass.
- Same-bag gold rank wins >=89/148: **133/148**, pass.
- At least one correct faithful candidate under fixed combined grid
  with **zero wrong singletons/source**: 6 feasible grid combinations,
  maximum 3/96 correct, zero of 1,288 unique wrong source-plan pairs
  admitted (161 C sources, 145 mothers), pass.

This last gate indicates very limited safe-looking development
coverage, not a calibrated decision. None of those 6 C combinations
is selected as actual threshold. All remain in the raw development
report. Zero under a searched grid on related C sources is not an
independent error bound. The frozen candidate and grid are eligible
for the independent D evaluator's **one-time** calibration only.
Official 120 blind test stays unconsumed unless D shows qualifying
nonzero coverage. No model retraining or threshold adjustment after
these C metrics.

Source support checkpoint epoch6; weight temperature0.75 (fit only C).
Candidate checkpoint epoch7 by predeclared lexicographic conditional
rank, same-bag wins, balanced validity BCE; validity temperature3.0
(fit only C). Rank is raw. Weak tags/attention are features, not
natural-language entailment gates. All outputs still shadow-only,
`commit_authorized == False`, with no runtime/driver integration.

## Frozen weights, hashes and independent scoring entry

Weights are local-only ignored safetensors. Loaded frozen weights
were used through the actual public `score_sources` interface to
reproduce all C ranking and combined grid aggregates exactly,
without reselection or threshold fitting.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| Source support (42,532 parameters) | 171,496 | `ee15d9be3b2f104c9a1007f7c1b022b49dbac6ec23d3d5086bb22387f52f9248` |
| Candidate rank/validity (85,378 parameters) | 344,120 | `72825006ba1907dd69b26d559802b58dff6c35d35c6e86b669e66786fe23dba3` |
| Canonical-LF bundle metadata | 4,905 | `d3227ea42c51ea559bce83c1ad3672ce2fc25315d9d2e5fe73e0d79cbced24cb` |
| Canonical-LF developer report | 38,598 | `746c4d1fc8e1caa7bf2d236161e87b8d61ed9cd5a31b936c02d4dd6f54bcb335` |

Raw Windows bundle 5,194 bytes SHA
`9fb027db10cc0ba7b629f27891b0b654fcaf0f0f04fc62bce59fb22c03490056`;
raw report 39,970 bytes SHA
`64b5ec91a3192e361bfc9864672b3b2190cf3202b1c831039b002ffbc7d62e63`.
Adjacent JSON copies normalize CRLF→LF only. No model weights are
included in this commit.

Independent D scorer (coordinator/evaluator only): reviewed D file
and review manifest are supplied by the coordinator, never looked up
by the developer. The existing `load_reviewed` →
`instantiate("calibration", {"D": templates}, prior_texts=...)`
renderer uses the same formal mother/candidate hashes and uniform
slot/OUTSIDE compatibility rules; incompatible template families
or text collisions are dropped, not filled or relabeled. For checking
exact prior source collisions without reading the A/B/C text, use
the adjacent sorted 895 exact UTF-8 source hashes as a membership
object (its `__contains__(text)` hashes the unchanged source string).
The evaluator can then invoke the frozen `score_sources(local_bundle,
D_sources)` once and `grid(rows, select=True)`. The latter is the
pre-registered support/validity grid, zero wrong source/singleton
constraint, maximal correct faithful coverage and higher-support-
then-validity tie-break, explicit reject-all if none. The ordinary
developer trainer has no D access and never selects a threshold.
Retain D render/data hashes and actual counts, but do not expose D
examples or scores to the candidate developer before the evaluation.
