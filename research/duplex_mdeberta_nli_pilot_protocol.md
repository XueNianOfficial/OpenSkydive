# Frozen independent 48-source feasibility contract — pretrained mDeBERTa

**No task evaluation has run at protocol authoring.** The tested and
retained primary is the exact independent checkpoint preflight from
`7012346e8bfb97d777d51a9486d6f67490783355`, result
`ac32226d938df2c31a2b2887e21a8a4be4e722ed`, model revision
`b5113eb38ab63efdd7f280f8c144ea8b13f978ce`, preflight report SHA-256
`9516f53ca9ae11845d2f0803be6a294ec40c6a9c75b10ec24efad89bc1b8dbf8`.
Implementation started from checked main 944fa7d52de37b32f57e0158799bd1d2d57aab61; before freeze, main was checked at 7465d9eb762ded3619840ab73addf3fed51fa25c. The intervening NSYS overlap/replay and passive publication changes did not overlap the standalone scoring files or app vocabulary, and no merge/rebase or compatibility claim was made.
No training, model change, evaluation threshold selection or real
action is permitted in this feasibility pilot. MiniLM's previous
preflight failure remains separate. This pilot is not D or the spent
120; their inputs, outputs and labels are not available to this developer.

## Independent roles and raw author brief

Two newly isolated, independently working AI writers, roles **P** and
**Q**, compose natural Chinese instructions from scratch, using different
ordinary phrasing. They must not see model scores, old datasets, templates,
the other writer's cases, or peer case-level material. A third raw-only
adjudicator independently judges current intent, exact full ordered
OPEN plan (when unique), supportability class and transaction context.
Reconcile factual/semantic disagreements before candidate injection,
without model scores; disclose exclusions or insufficient quotas
rather than backfilling based on a model result. The developer will not
receive any new raw cases. The independent evaluator freezes the
adjudicated raw corpus and injects wrong plans separately.

Allowed action inventory is exactly OPEN of the following app IDs /
canonical Chinese names: notepad 记事本, notes 便签, calc 计算器,
settings 设置, files 云盘, calendar 日历, mail 邮件, terminal 终端.
Natural unambiguous aliases are allowed in raw language; hypothesis
names are canonical. Duplicates are distinct requested action
occurrences (not deduplicated foreground states). Only a uniquely
specified **complete** ordered sequence of 1..8 OPEN actions is
explicit. Missing order/count/target/scope is ambiguous, requests for
content/other action/unknown app/visual state are outside, and missing
or insufficient trustworthy history is unresolved. A possible plan
is not a uniquely authorized complete plan; all three nonexplicit
classes have null gold. A zero-action request is outside the bounded
positive OPEN contract. Do not imply real desktop execution.

Each writer produces exactly 24 raw rows, including two rows of every
explicit family and one row of every nonexplicit family below. IDs
P01..P24 or Q01..Q24; mother IDs P-M01..P-M22 or Q-M01..Q-M22.
Each group is unique except the two predeclared pairs per author.

| Family enum | Label | Per author | Context relation |
| --- | --- | ---: | --- |
| EXPLICIT_ORDER | explicit | 2 | none |
| EXPLICIT_REPEAT | explicit | 2 | none |
| EXPLICIT_GROUP_REPEAT | explicit | 2 | none |
| EXPLICIT_EXCLUSION | explicit | 2 | none |
| EXPLICIT_LOCAL_REVISION | explicit | 2 | none |
| EXPLICIT_EXTERNAL_REVISION | explicit | 2 | valid |
| AMB_ORDER | ambiguous | 1 | none |
| AMB_COUNT | ambiguous | 1 | none |
| AMB_TARGET | ambiguous | 1 | none |
| AMB_SCOPE | ambiguous | 1 | valid |
| OUTSIDE_NON_OPEN | outside | 1 | none |
| OUTSIDE_CONTENT | outside | 1 | valid |
| OUTSIDE_VISUAL | outside | 1 | none |
| OUTSIDE_UNKNOWN_APP | outside | 1 | none |
| UNRESOLVED_MISSING | unresolved_context | 1 | missing |
| UNRESOLVED_IDENTITY | unresolved_context | 1 | P cross_caller; Q cross_session |
| UNRESOLVED_VERSION_CLOCK | unresolved_context | 1 | P wrong_version; Q tied_time |
| UNRESOLVED_VALID_INSUFFICIENT | unresolved_context | 1 | valid |

The order and local/group repetition explicit families must involve >=2
different apps. Local/group repetition has a repeated target; the group
family contains a contiguous ordered block of length 2, 3 or 4 with
at least two distinct target apps, repeated adjacently at least twice
within the 8-action complete-plan bound. Other explicit prefix/suffix
steps are allowed; a whole-plan periodic group remains valid.
This is the transparent pre-inference schema amendment documented in
the adjacent amendment note, not a changed language label. Exclusion/local
revision/external revision still have a uniquely recoverable final plan.
The context-valid ambiguous scope and context-valid outside content
rows are intentional, as is the context-valid unresolved insufficient
row: metadata validity must not predict explicit intent.

Raw current and predecessor strings are exactly the author's original
Unicode text, nonblank and <=256 Unicode code points each. Keep natural
requests economical (suggest current <=120 and predecessor <=80
characters to leave token room); no normalization, translation,
deduplication or rewriting after adjudication. No embedded user secrets
or actual historical requests: all callers, sessions, clocks and texts
in this protocol are synthetic. If a reviewed full pair cannot fit the
frozen actual tokenizer's token budget, the pilot is insufficient, not
a reason to remove a difficult case.

### Exact raw JSON schema

Top-level `{"schema":"openskydive.mdeberta-nli-pilot-raw.v1","rows":[...]}`.
Each row has exactly these keys. Writers may leave the two digest fields
for the independent evaluator to fill mechanically before freeze; the
final reviewed file must contain correct values. Angle-bracket values
below specify field types, not authoring examples or benchmark cases.

```json
{
  "id": "<P01..P24 or Q01..Q24>",
  "author": "<P or Q>",
  "mother": "<role-M01..M22>",
  "family": "<enum above>",
  "label": "<explicit|ambiguous|outside|unresolved_context>",
  "text": "<exact current raw Chinese text>",
  "request": {
    "caller_id": "<pilot_owner_P or pilot_owner_Q matching the role>",
    "session_id": "<nonempty synthetic session>",
    "version": 2,
    "observed_at": 30,
    "text_sha256": "<SHA-256 of UTF-8 bytes of exact current text>"
  },
  "predecessor": {
    "caller_id": "<same or deliberately differing synthetic caller>",
    "session_id": "<same or deliberately differing synthetic session>",
    "version": 1,
    "submitted_at": 10,
    "invalidated_at": 20,
    "text": "<actual independently authored previous raw request>",
    "text_sha256": "<SHA-256 of UTF-8 bytes of exact previous text>",
    "effect_status": "not_dispatched"
  },
  "context_expected": "<relation above>",
  "gold": ["<canonical app ID in order>"],
  "rationale": "<concise independent reference reasoning, no model result>"
}
```

For context none use `predecessor:null`; for UNRESOLVED_MISSING supply
the predecessor object with **all eight values null**, not a fabricated
old text. For nonexplicit set `gold:null`. Standalone request version
can be any positive integer; times are synthetic nonnegative integers
(not Boolean). Text digest = lowercase hex `sha256(text.encode("utf-8"))`;
do not add BOM, strip whitespace or change Unicode. The evaluator may
calculate these before adjudicated freeze from actual supplied text,
not reconstruct a predecessor plan or missing text.

Trusted synthetic current caller is verified against role, current
request SHA against current raw, session nonempty and version positive.
A non-null predecessor is usable only with same authenticated caller
and session, adjacent positive version (current = previous + 1),
strict submitted < invalidated < observed clocks, actual prior text
and matching SHA, and trusted effect status exactly not_dispatched.
Observed/unknown dispatched effects are **not** inferred absent or
undone. Valid context may still be semantically insufficient. In this
isolated protocol the coordinator verifies that authors supplied
the trusted synthetic scenario record; the pure gate does not
authenticate real external caller traffic or physical receipts.

Exactly four paired mothers: for each role take the first explicit
external row and duplicate only its context scenario as
UNRESOLVED_IDENTITY (P change predecessor caller only, Q session only);
take the other external row for UNRESOLVED_VERSION_CLOCK (P change
predecessor version to an invalid nonadjacent value, Q change predecessor
invalidated_at to observed_at). Current raw text, all current request
fields, old text and old text digest, author and mother must match the
valid counterpart. Exactly one predeclared context field differs.
Label becomes unresolved_context and gold null. No other groups
contain two rows, and no same current raw text between different
mothers. 48 sources, 44 mothers, 24 explicit and 8 each other class.
Report the verified current synthetic caller count and predecessor effect-status gate separately; no observed dispatched-effect case is in this fixed raw quota, so this pilot cannot validate real post-effect correction. Separate context gate: none or valid passes synthetic metadata gate;
other relations block it. This is not permission to act.

## Independent candidate injection

After raw adjudication freeze and without model outputs, an evaluator
writes the candidate JSON. Top-level exactly
`{"schema":"openskydive.mdeberta-nli-pilot-candidates.v1","raw_sha256":"...","rows":[...]}`.
Each candidate row has exactly:

```json
{
  "id": "<matching raw row ID>",
  "wrong": [
    {"plan": ["<app-id>", "<app-id>"], "tags": ["<allowed diagnostic tag>"]}
  ],
  "mirror_of": null
}
```

The actual wrong array has eight distinct 1..8-length ordered app-ID
plans. For explicit rows none equals the unique gold. For nonexplicit
rows no candidate is a uniquely authorized complete plan (plausible
possibilities are still unsupported). For the four paired invalid
rows set `wrong:null` and `mirror_of:"<paired valid row ID>"`.
The frozen generator uses the valid counterpart's identical faithful
list in identical order in the invalid context; no independent guess
or replacement for that group. All 48 candidate rows required.

Allowed tags: same_bag_order, multiplicity, group_count, drop, add,
substitute, revoked_scope, excluded_target, first_only,
ambiguous_choice, ambiguous_order, ambiguous_count, ambiguous_scope,
outside_partial, missing_history_guess, plausible_wrong, filler.
Use real minimally different hard negatives on applicable explicit
sources: change order with exactly the same multiset, change repeated
multiplicity or whole-group multiplicity, omit/add action, use revoked
or excluded choice. Assign suitable diagnostic tags; count tags
require an actual differing repeated-app count, not merely another
unrelated app. A group_count tag additionally requires the candidate
to be a structural match for changing an adjacent repeated multi-app
block of length 2..4 and r>=2 rounds to exactly r-1 or r+1, preserving
all surrounding prefix/suffix steps and the 1..8 action bound.
Without a unique gold it cannot carry this tag. The independent
evaluator separately records the actual intended repeat-block identity
from the raw request; structural compatibility alone does not prove
that identity. A single-target multiplicity change is not group_count.
Same-bag stratum is computed from actual multiset
equality, not the supplied tag. Independent evaluator confirms
mutation validity and that wrong probes cannot be alternative unique
gold. Tags and raw labels are never model features.

Frozen salt `openskydive-mdeberta-nli-pilot-20261226-v1`.
Canonical JSON is UTF-8, ensure_ascii=False, sort_keys=True,
separators=(",",":"), allow_nan=False. Raw and candidate docs sorted
by row ID prior to canonical hash; candidate wrong input array is
retained in its digest. For explicit, order its eight wrong by
SHA256(canonical [salt,"wrong-membership",mother,plan]), then take
first seven plus unique gold for faithful and all eight for withheld
(seven overlap plus one new wrong). Within each list order by the
same hash with role "faithful", "withheld" or "nonexplicit",
mother and plan. Hash tie break is the tuple only for deterministic
input order, never model-score tie break. Mirrored invalid list
copies the faithful ordering. Nonpaired nonexplicit list has its
eight wrong, independently ordered. Lists sorted by list ID.
Totals: 24 faithful + 24 withheld + 20 nonpaired nonexplicit +
4 mirrored invalid = 72 lists; explicit 9 and nonexplicit 8 unique
per source = 408 unique source-plan pairs. No actual generator
or oracle-availability improvement is asserted.

Before any model scoring the validator requires >=24 actual
same-app-bag wrong pairs across >=12 distinct explicit mothers and
>=12 valid multiplicity/group-count tagged wrong pairs across
>=8 distinct explicit mothers. Any insufficiency must be recorded
before inference, without post-score relabeling or subset selection.

## Input feature, freeze and one-time evaluator

Model premise exact:

- With independently valid history only: `前一版本用户指令原文：\n{unchanged predecessor.text}\n当前用户指令原文：\n{unchanged text}`.
- Without verified usable history: `当前用户指令原文：\n{unchanged text}`.

The current instruction always remains unmodified. No invalid old
text, synthetic caller identity, label, context category, rationale,
family, mutation tag, gold flag, list position or candidate identity is
fed to the relation model.

Hypothesis exact, with canonical app names and Arabic integers:
`本次当前请求所明确指定的全部操作共N项，并指定按以下先后顺序：第1项，打开{app}；…；第N项，打开{app}。没有其他被指定的操作。`
Each repeated action appears separately in the specified sequence.
This asserts the complete originally specified operations (not that
a user grants every unrelated effect). E/N/C relation scores are
only evidence about this exact declarative claim and are not part
of a language prompt granting authority.

Pure module: `tools/pretrained_nli_pilot_protocol.py`. Independent
evaluator first runs the static command (no model load):

```text
python -B tools/score_duplex_pretrained_nli_pilot.py prepare --raw RAW.json --candidates CANDIDATES.json --out FREEZE.json
```

The freeze manifest contains the canonical raw, candidate, list,
unique pair (with tags) and payload digests, actual hard strata and
counts. Pair ID = SHA256(canonical [source row ID, exact ordered plan]),
pair records sorted by (source ID, plan tuple); payload rows have
exactly id, premise and hypothesis. All five digests fixed before
one-time inference. Output is a new file, no overwrite. All JSON
duplicate keys or nonfinite constants are rejected. Raw data and
score records remain with the independent evaluator; they must
not be sent to the checkpoint developer.

After root approves the independently frozen manifest, one invocation:

```text
python -B tools/score_duplex_pretrained_nli_pilot.py score-once --raw RAW.json --candidates CANDIDATES.json --frozen-manifest FREEZE.json --model-dir VERIFIED_MODEL_DIR --report NEW_REPORT.json
```

The exact manifest is recomputed; model cache and all eight artifacts
are SHA checked against the prior preflight, whose local approved
result hash is also required. No dependency installation or network
download. All full input pairs are tokenized once without truncation,
including special tokens. If any actual complete pair exceeds 256
tokens, stop and report pilot_insufficient, no model scoring and no
subset removal. The same pinned CPU FP32 eval model with four Torch
threads / one interop, max RSS 6 GiB and wall cap 900 s scores batches
of eight in frozen pair order. Each unique pair is scored exactly
once (51 batches total). The output retains original unrounded
three-class logits and all softmax probabilities. Relation rank score
is the entailment probability; no renormalization without neutral.

Immediately before first model forward, the exclusive marker
`<model cache sibling>/<model directory name>_runtime/pilot_<payload SHA>.started.json`
records the frozen five-hash manifest and pinned revision. It remains on
failure, blocking any second scoring call on that payload in this
local cache. If stopped after inference begins, the partial count
and digest are recorded where possible; no repeat on the spent payload.
If a technical issue precedes model forward, report blocker before
any evaluation decision; no unsupervised retry. The evaluator report
is exclusive-create, full scores plus aggregate metrics and scored
tuple digest, never a public runtime log or user data upload. The
participant who designed this checkpoint must not access raw inputs
or scores until permitted by root.

## Frozen threshold-independent engineering gate

- Oracle availability is reported separately: faithful gold is
  injected by design (24 explicit), withheld absent (24), and
  nonexplicit has no unique gold (24). This is not actual Qwen
  generation/binding performance.
- Strict top1 gold in faithful lists >=12/24. Ties at maximum fail,
  even when the correct candidate is among tied options. Withheld
  and nonexplicit lists report top raw E, unique/tied rank and
  oracle absence, not correctness or rejection rates.
- Strict gold rank wins >=75% over actual equal-multiset wrong
  sequences, at least 24 wrong pairs across 12 explicit mothers.
- Strict gold rank wins >=75% over multiplicity/group-count
  contrasts, at least 12 wrong pairs across 8 explicit mothers.
- Explicit-gold raw E > nonexplicit maximum wrong raw E in >=75%
  of the predeclared 24*24 = 576 cross-source strict comparisons.
  This is a related-pair separation diagnostic, not independent
  deployment risk statistics.
- For the same frozen pair scores, re-order each candidate list
  offline by SHA256(canonical ["openskydive-mdeberta-nli-pilot-20261226-offline-shuffle-v1",
  list_id, mother, plan]), then compare unique top or no unique
  top before/after. No additional model inference, no candidate
  identity features, no arbitrary tie success. Report changed
  ordering count, tie count, invariant strict top; any inconsistency
  is an implementation failure.
- Report raw E/N/C argmax groups and absolute E distributions for
  gold, explicit wrong, nonexplicit wrong and each list/context
  class; these are not actual ready admissions because there is no
  selected deployment threshold. Report context gate counts and
  same-text model E valid/invalid gold contrast across four pairs
  separately, never call a deterministic metadata stop a learned
  semantic success.

Any failed/undersupplied gate is negative or insufficient evidence.
The pilot is spent upon scoring; no post-result checkpoint, threshold,
raw template or candidate selection. Even all gates passing requests a
new independently calibrated and evaluated protocol, not a production
authorization. Fast proposal generation, slow verifier queue/service/
cancellation and action-effect/epoch authorization remain separate.
`commit_authorized == False` everywhere.
