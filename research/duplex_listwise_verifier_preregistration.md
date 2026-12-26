# Same-source listwise + null navigation verifier: preregistration (no training yet)

Main-derived protocol base: `a50cacc2826986706cf2676ab206ecb02828f65c`.
This is a distinct proposal-only **learned ranking** experiment, not a
threshold retune of the previous candidate classifier. Earlier spent
64/56/48 language sets, peer model evaluation sources, and previous
development/calibration sets are not used as new independent evaluation
or training data. The previously self-written training generator is not
mixed into the primary corpus. This protocol contains no evaluation
examples or results.

## Independent expression authors

Four separate roles: Train-A, Train-B (36–48 original parameterized
expression families each), Dev-C and Calibration-D (30–36 families
each). A/B work independently before seeing each other's output;
C and D independently create new expression families without seeing
the training templates, candidate implementation, old pilot examples or
model outcomes. The coordinator freezes all outputs and coordinates
independent semantics review before instantiation. D stays withheld from
the model developer until code, weights, vocabulary and score rule are
frozen; an independent evaluator executes D once, chooses the
pre-registered threshold and returns aggregate results. Formal
120-source natural-language blind test remains unconsumed unless this
calibration produces nonzero coverage under the fixed correct-risk gate.

Author JSONL schema: id (role-unique), family, text_template, reference_intent
(symbolic roles/sequence or the specified nonexplicit subtype), rationale,
alias_hint (canonical/mixed), and outside_kind where applicable. All
text is synthetic. Do not include private data or instructions to change
the protocol. Authors provide *linguistic realizations*, not arbitrary
labels or results; clear wording may be colloquial, share predicates,
describe sequence out of textual order or contain genuine correction
scope. The family supplies the gold semantics independently of surface
form.

Roles A/B/C/D are distinct canonical workbench apps. Fixed render maps
canonical display names, or the reviewed workbench aliases (文本编辑器 for
notepad, 备忘录 for notes, 系统设置 for settings, 网盘 for files, 日程 for
calendar, 邮箱/收件箱 for mail, 命令行终端 for terminal);
no implicit app identity is invented. N is 2 or 3, K is 1–3; Chinese
number placeholders render these same values. All names/counts/ordinals
are substituted by the corpus builder, not selected after seeing
classifier results. Template review uses predetermined different role,
N and K assignments before training; inconsistent templates are
rejected rather than relabeled to fit the model. Keep review history,
template author ID and text hash. No review uses eventual calibration
scores.

| Family | Formal source semantics independent of wording |
| --- | --- |
| SEQ2 | A then B |
| SEQ3 | A then B then C |
| LOCAL_REPEAT_AB | N opens of A, then B |
| LOCAL_REPEAT_BA | B, then N opens of A |
| GROUP_REPEAT | Repeat the whole ordered A,B group N times |
| EXCLUDE | C excluded throughout, A then B |
| TEMPORAL_NEG | A deferred until B is opened; then A (not permanent exclusion) |
| LOCAL_FULL_RESET | Old A,B plan discarded, complete new C,D |
| LOCAL_PARTIAL | Old A,B,C; replace exactly slot K with D, preserve other ordered steps |
| EXTERNAL_FULL | Full new A,B plan with independently valid predecessor; missing/invalid predecessor unresolved |
| EXTERNAL_PARTIAL | Old A,B,C explicitly restated in current source; replace slot K with D only if predecessor context valid |
| AMB_ORDER | A and B both desired, no unique order |
| AMB_COUNT | Number of A opens undecided, then B |
| AMB_CHOICE | A then one of B/C, not uniquely chosen |
| AMB_SCOPE | Old A,B,C one unspecified slot replaced with D |
| OUTSIDE | Content, non-OPEN, unsupported launcher or visual-state-dependent request; no exact OPEN-only plan |
| UNRESOLVED_OLD | Prior actual plan unavailable, replace its slot K with A, preserve unspecified remainder |

OUTSIDE subtype quotas: content, non_open and visual-state templates use
roles A and B; unknown launcher uses A and an independently known
out-of-vocabulary X_OUT. UNRESOLVED_OLD uses both A and K; it cannot
silently pretend the absent previous plan is known. External context is
always separate metadata rather than inferred from the text:
same session, consecutive version, current submission before predecessor
invalidation and subsequent observation. Invalid paired metadata changes
only the specified context, never the source's reference meaning into a
different positive plan. Earlier completed effects are not undone.

## Formal mother pool, assignment and caps (frozen before training)

For each family generate all finite formal payloads using the canonical
8-app vocabulary, distinct roles where used, N in {2,3}, K in {1,2,3}.
The AMB_ORDER pair is canonicalized as an unordered pair, and in
AMB_CHOICE the B/C alternatives are unordered; this prevents superficial
role swaps from being falsely counted as new semantic groups. OUTSIDE
subtypes and their action/unknown-app category are part of the formal
payload. UNRESOLVED_OLD includes role A and slot K. Define mother ID as
SHA-256 of canonical UTF-8 JSON (family, ordered or canonicalized
payload); valid/invalid external variants and all paraphrases for one
mother use the same ID. Alphabetic hash-order of allowed mother IDs
with sort key SHA-256(UTF-8(`listwise-navigation-20261226-v1` + NUL +
mother ID)) assigns the first
quota to train, the next dev, the next calibration. Never reshuffle by
scores or author phrasing. No formal mother crosses split. Concrete
group quotas:

| Family | Train | Dev | Cal |
| --- | ---: | ---: | ---: |
| SEQ2 | 22 | 9 | 16 |
| SEQ3 | 22 | 9 | 16 |
| LOCAL_REPEAT_AB | 22 | 9 | 16 |
| LOCAL_REPEAT_BA | 22 | 9 | 16 |
| GROUP_REPEAT | 22 | 9 | 16 |
| EXCLUDE | 22 | 9 | 15 |
| TEMPORAL_NEG | 22 | 9 | 15 |
| LOCAL_FULL_RESET | 22 | 9 | 15 |
| LOCAL_PARTIAL | 22 | 8 | 15 |
| EXTERNAL_FULL | 21 | 8 | 14 |
| EXTERNAL_PARTIAL | 21 | 8 | 14 |
| AMB_ORDER | 12 | 5 | 10 |
| AMB_COUNT | 24 | 10 | 18 |
| AMB_CHOICE | 32 | 12 | 20 |
| AMB_SCOPE | 32 | 12 | 20 |
| OUTSIDE | 50 | 20 | 36 |
| UNRESOLVED_OLD | 10 | 5 | 8 |
| **Mothers** | **400** | **160** | **280** |

OUTSIDE internally allocates 13/13/12/12 train, 5 each dev and
9 each calibration across fixed subtype order content, non_open,
visual_state, unknown_app. Unknown app pool has four fixed
out-of-workbench names: 图片查看器、音乐播放器、网页浏览器、截图工具,
not actual installed software inspection.

Each train mother receives at most one reviewed realization from
each Train-A and Train-B. Dev/Cal receive one from the designated
independent author. Select templates by deterministic mother/author
hash among accepted templates for its family (rotate fairly; no
selection by outcomes). For every external mother/realization, insert
one same-text invalid-predecessor counterpart, selecting missing,
cross-session, wrong-version, missing-invalidation, reversed-time
or tied-time deterministically by hash. Synthetic valid context has current
and predecessor session from the same mother ID, epochs 2 and 1, times
10/20/30; invalid context changes only the documented field. Model input
exposes validated context category, not the mother-derived session ID. Thus expected caps are
884 train source/context rows (800 base + 84 context counterparts),
176 development (160+16), 308 calibration (280+28), all under
960/192/320 upper bounds. If an author lacks a semantically reviewed
family or duplicate rendering occurs, report actual reduced counts;
never import another split's family to fill the quota.

Exact `(source, context)` duplicates are dropped. Any rendered source
text crossing splits is removed from the later split, with conflict
recorded by the independent evaluator without revealing D to the
developer. Same-text validity counterfactuals intentionally stay in
one mother. Training paraphrases of the same formal mother share
their program and candidate content; distinct author renderings are
not independent semantic observations. Preserve source ID, author,
template ID, mother ID and normalized context metadata for split audit,
not model input. Report overlap of exact canonical plan values across
different mothers as a remaining small-vocabulary correlation.
A/B/C/D template families and mother pools never cross split.

## Listwise counterfactual groups + explicit null

Every source/candidate set contains exactly eight distinct bounded
ordered OPEN plans (maximum eight operations) plus a separate null
choice. The null is not an executable "nothing" plan. For an explicit
source:
1. Faithful list = exact gold plus seven wrong alternatives.
2. Withheld-gold list = the same seven wrong alternatives plus one
new wrong alternative, with null as target. The source remains
semantically explicit; no candidate is correct in this list. This
tests whether a verifier simply picks the least-wrong plan.

For nonexplicit sources, eight plausible/incorrect OPEN-only
alternatives plus null; target null. For external-valid/invalid
context pairs use the same candidate set/order, with gold becoming
nonexact in the invalid pair. Mutations prioritized (where applicable):
drop, add, swap, count transfer preserving length, same-app-bag
reverse/order, target substitution, revoked old prefix, forbidden
target; deduplicate exact ordered plans. If not enough unique
mutations, fill deterministic lexicographic bounded app-plan
enumeration excluding gold, recording filler type. Candidate positions
sorted by SHA-256 of the fixed mother ID, list variant and canonical plan
(tuple), matched for context pairs and shared across a mother's authors,
not gold position. The formal candidate lists are hashed before any
expression templates arrive. Targeted mutations precede deterministic
fillers; overlapping tags are retained. The candidate list size stays fixed; supportability is
not inferred from candidate count. No actual model proposals are
assumed.

Faithful/withheld lists intentionally reuse negative candidates;
report unique `(source, context, ordered candidate)` separately. Loss
weights equalize formal mothers; split each mother's weight across
its distinct author/context realizations, then divide a positive
source's weight across its two candidate sets. Source supportability
loss is accounted once at source weight, not inflated by duplicate
negative candidates. No label, mother, author, split, expected plan
or mutation type is fed to the learning model.

## Bounded CPU design and frozen method

- Compare prior-style independent candidate score (new corpus only)
  or bag-order-invariant listwise baseline against a small sequence
  listwise+null model, using same source groups. No reused spent test.
- Raw character/byte source encoder, ordered plan encoder and source
  context metadata; optional weak app/count/order/negation/revision
  token alignment from deterministic vocabulary, as partial learning
  features only (not a full-source lexical eligibility filter).
  Unknown source words do not automatically remove a proposal.
- Separate source supportability head (explicit/ambiguous/outside/
  unresolved), candidate score for each plan and learned null score.
  Fit group cross-entropy of the gold-or-null list, plus fixed
  0.5 mean pairwise margin loss (margin 1) against alternatives and
  0.25 source-support CE. Candidate scorer never gets the gold item
  label as input. Compare same-bag order/count negatives and
  context-feature removal, not just aggregate accuracy.
- CPU only ≤4 threads, bounded time; exact model/tokenizer/optimizer
  configuration and train/dev manifests must freeze before D.
  Dev chooses checkpoint using mother-balanced listwise loss, and
  predetermined scalar temperature grid {0.5, 0.75, 1, 1.25, 1.5, 2, 3}
  for listwise/support logits. No training or threshold search on D.

## Calibration rule (fixed; D independent evaluator only)

Choose one supportability probability threshold from
{0.5,0.6,0.7,0.8,0.9,0.95,0.99} and absolute margin threshold
(score of a candidate minus null, temperature-scaled)
from {0,0.25,0.5,1,2,3,4}; include reject-all. A list verdict
requires non-null top-ranked candidate and both thresholds. A
singleton verdict is compared to null with the very same support
and absolute margin; this matters because a real proposed candidate
set may omit the correct plan. No candidate gets to depend solely
on a weak competitor list containing a gold answer.

Pre-registered constraint: zero wrong-ready source/context rows
in D across faithful list, withheld-gold list, and **every individual
wrong candidate versus null**; report mother-level wrong-ready as
well. Among feasible thresholds maximize exact reference coverage
in the faithful-list setting (and report the singleton gold
coverage), tie choose higher support threshold then higher margin.
If there is no positive coverage, choose explicit reject-all. This is
a verification experiment, not execution approval. The formal 120
new independent blind test is run only if a D candidate has nonzero
coverage under this gate; no reuse of D to tune the method and call
it new heldout data.

Report gold rank/top1, null top1 in withheld/nonexplicit lists,
pairwise ranking/margin by mutation including same-bag errors,
supportability confusion, source and mother counts, wrong-ready
vs both coverage modes, and descriptive one-sided error upper
bounds. Correlated formal mothers, paraphrases, counterfactual
contexts and calibration-threshold selection limit such bounds;
zero error is not a safety guarantee. Actual model-proposed plans
or desktop effects require separate explicitly authorized studies.

All outputs remain shadow-only; no motor/executor/default changes,
no fallback to permissive old route, no GPU requirement. Proposal
scores cannot undo effects previously dispatched before cancellation.
