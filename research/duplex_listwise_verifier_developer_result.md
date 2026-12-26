# Independently authored listwise/null verifier: development null collapse

This is a frozen **development** result, not independent calibration,
blind test or real Qwen accuracy. Implementation base was
`c0669eccf3e7462be43a60ef1473c284b0720fbb`; preregistration
`3f525e978708f808ab46106f10235986e01971db` was ported unchanged as
`19ddf69a5fbbdd432eb46d5860267b74a36e9d79`, with identical mother
and candidate hashes. Data/rendering commit
`1bcdcefb15f111a7b5590eae8564593634bc0b59`; frozen training/score
implementation `99d322c47e1e7a86b2a64ac42cf004847c432db5`.
No training code, weights or evaluation rule was changed based on the
outcome. The initial developer results were checked while main was still
`c0669ec`; at report commit main had advanced to
`3423c85a4379222215d382ef21e7a382ded106b0`. No compatibility claim
is made for the newer main.

## Data and actual bounded CPU run

Of 123 independently created A/B/C AI-author expressions, 115 were
semantics-reviewed and retained; three further incompatible renderer
templates were excluded under the predeclared, manually reviewed
compatibility rules. All remaining 80 train and 32 dev templates were
used. The adjacent raw author JSONL hashes, review map, formal mother
manifest and actual developer data manifest preserve the exact generation
path. No calibration-D expression file, old spent 64/56/48 samples,
or peer Qwen results were read or scored.

Train 834 source/context rows, 375 distinct formal mothers, 84 same-text
invalid-context counterparts, 1,314 lists (10,512 plan memberships,
7,152 unique source-plan pairs). Dev C 161 source/context rows, 145
mothers, 16 invalid-context counterparts, 257 lists (2,056 memberships,
1,384 unique source-plan pairs). Missing outside-family realizations
were reduced rather than padded with other families. No exact text
collision between train/dev. Authorship diversity is improved over the
self-written synthetic prototype, but these still share formal intent
and repeated template-family structure; this is not human population
evidence.

Both fixed models trained eight epochs on four CPU threads. The measured
training/evaluation/save interval was 53.745 seconds. They share the
character/token-tag and ordered candidate cross-attention encoder, with
different objectives: prior-style per-candidate exact/wrong/unresolved
classifier plus the support head; listwise exact-or-null CE, margin and
support head. The developer checkpoint rule selected epoch 3 for both.
Score temperatures were fitted only on C. No real Qwen inference,
GPU, browser, GUI, action or execution latency was measured.

## Development ranking, before → after

The dev ranking counts are controlled injected lists, not actual
model-proposed plans or deployed decisions.

| Comparator | Faithful gold top1 / 96 | Withheld-gold null top1 / 96 | Nonexplicit null top1 / 65 | Gold outranks wrong / 672 | Same-bag gold outranks wrong / 148 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointwise before | 0 | 96 | 65 | 310 | 81 |
| Pointwise after | 21 | 19 | 52 | 488 | 78 |
| Listwise before | 8 | 0 | 0 | 337 | 82 |
| Listwise after | **0** | **96** | **65** | 525 | 76 |

The pre-registered model-selection rule is minimum temperature-scaled
mother-weighted listwise CE on development. Pointwise 1.279738,
listwise 0.937155, so **listwise remains the frozen primary**. Do not
retroactively switch to pointwise because its raw faithful top1 is higher.
Both comparators and their scores are retained.

The trained listwise model ranks gold over wrong more often within real
candidates (525/672), but same-app-bag pair discrimination remains close
to chance (76/148 vs pointwise 78/148). Frozen C re-score through the actual
bundle loader confirms the severe failure:

| Faithful lists | Pointwise | Listwise |
| --- | ---: | ---: |
| Gold top1 | 21 | 0 |
| Wrong non-null top1 | 58 | 0 |
| Null top1 | 17 | **96** |
| Gold-minus-null margin >=0 | 48 | **0** |
| Gold-minus-null margin min/median/max | -5.620 / -0.011 / +0.854 | -3.618 / -1.620 / -0.861 |

The primary therefore selected null on **all 257 development lists**.
Its source support head identified 96/96 explicit sources as explicit,
so this is not simply a source-support classifier refusing those
requests. That support head also incorrectly classified all five
outside sources as explicit, and only 26/39 ambiguous and 14/21
unresolved as their exact subtype. Better class separation and reliable
candidate validity are both required.

Additional ranking diagnostics (categories can overlap): listwise vs
pointwise gold wins were deletion 74/96 vs58/96, swap 50/96 vs54/96,
reverse 43/87 vs47/87, count borrowing 16/27 vs11/27, repeat omission
20/27 vs12/27, group count transfer 5/9 vs3/9, old prefix 24/25 vs17/25,
old-only 13/25 vs14/25. In the 16 same-text context pairs, listwise
valid candidate margin exceeded invalid in 16/16, pointwise 14/16;
both versions had correct context-aware top1 on 0/16 listwise vs
5/16 pointwise. Relative ranking improvement cannot compensate for
a global null winner or prove external transaction effects.

**Calibration D was not consumed.** No threshold selection or model
tuning was run on D. The 120-source future blind set is likewise
unconsumed. The frozen grid remains unchanged. C is development,
not independent selective calibration. No claim of zero wrong-ready
safety follows from choosing null unconditionally.

## A plausible failure mechanism (not a causal ablation)

Mother normalization correctly shares each explicit source's weight across
faithful and withheld-gold lists, and keeps valid/invalid context pairs
in the same mother. Under this design, training gold-target weighted mass
is 109.5/375 (29.2%); null-target 265.5/375 (70.8%). In C the corresponding
mass is 44/145 (30.34%) gold versus 101/145 (69.66%) null. These are
actual generated-data weights. The coupled listwise CE and pairwise
margin may reward a globally high null whenever hard-negative ranking
is weak, particularly given the larger null-target mass; improvement in
the aggregate dev objective despite faithful gold top1 collapse is a
warning. This observation suggests a mechanism but does not establish
causality—no altered training or weighting ablation was run.

A genuinely new decomposition should test three distinct questions:
1. Is the source itself a supported explicit task? Train that head to
   distinguish explicit, ambiguous, outside and unresolved, independently
   of which candidates happen to be generated.
2. On explicit sources **conditioned on a real candidate set**, rank the
   exact plan above hard negatives, *without* a global null competitor.
   Balance mother and mutation types, especially same-bag order/count,
   negative restrictions and old-plan revival. Report gold rank among
   eight actual candidates separately from acceptance.
3. Does a particular candidate (or any candidate in a set) actually
   satisfy the source? Use a separately learned/validated absolute
   entailment/validity head, including gold-withheld lists where every
   candidate is wrong. Reject if candidate validity or support is weak;
   don't let winner position, list size or external identity signal
   presence of gold. The final calibration must require per-source zero
   wrong-ready even for singleton wrong candidates; relative rank alone
   cannot be authorization.

Pre-register the changed objective, independent evaluation boundaries
and thresholds before developing it, and keep D/120 untouched until
a candidate meets the declared development feasibility gate. No
actual action authority is delegated to any of these scores.

## Frozen weights, report and evaluator interface

The weights are local-only safetensors, ignored by Git. Both were
loaded and verified by the real `score_sources` interface on C; all
scored lists retained `commit_authorized == False`. No model weight is
embedded in the report or committed.

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| Pointwise weight (77,560 parameters) | 312,816 | `96cdab8421b6d40ab6d236d53d72531abda50892656eb5fdef88108c7c170cd2` |
| Listwise weight (77,430 parameters) | 312,296 | `a43e1b888743c169f4eb3f7c99996182934f152e583f3c5ee01a3dc88c9ee011` |
| Canonical-LF bundle metadata | 4,939 | `383a40369e478c453e023b84b4ba3a5bbe819790b3448505d4337d7cf99355ac` |
| Canonical-LF developer report | 17,239 | `f4682023f90592835f385c20279deaa1582a31e66f98efbd7401a218200a774e` |

Raw local Windows bundle hash
`91cb702836c4ce8740fc8e17700d20392284f90dd256c8680fe793153ada9849`
(5,228 bytes), report hash
`b7e0ef2511a7847a534c71998094cf1a226a1266fa0a408902fcde1f935fce3c`
(17,943 bytes), with canonical JSON copies differing only in CRLF→LF.
Vocab264 chars incl PAD/UNK. Pointwise temperatures list/support 1.25/1.5,
listwise 1.25/2.0. Code, vocabulary, these weights, model selection and
calibration grid remain fixed; no D result has been used to choose
anything. Exact source-data SHA-256: `ca41644ba516b899e4ebc3956b3cce4713ddbe672e13770a65026b79244ee43f` (train),
`9ceb53dcbf211df2dffa5bbc33a896db4e919099cc50a92e12fe87136973b011` (development). The group counts and generator state are preserved in the adjacent frozen developer manifest. All data and scoring code have reproducible local hashes. No blind evaluation has been run.
