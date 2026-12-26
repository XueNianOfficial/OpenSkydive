# Matched Chinese transaction language study — CPU preparation protocol

This stage starts at public main 2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae.
The independently reviewed shadow AST exact 7257e433f51b8bb05f34d2dd0b856884d3b7a8ff
is ported byte-for-byte (compiler SHA-256
b043eb999a70d25efbf919c47154e2d5a3db353b10a2fbdc73eed903d7730147).
No default integration, model, new language corpus, GPU, vision or action in
this CPU stage. Previous natural pilots/holdouts are consumed research, not
inputs. Only opaque hand-built syntactic controls, never language accuracy.

## Arms, proposal-only scope and matched inputs

A (primary comparator) is a fixed matched research wrapper around existing
duplex.streams.parse_duplex_plan, using its Chinese app token vocabulary and
pipe separator, '-' for abstention; not the unmodified runtime/streaming policy.
B (primary candidate) uses model-proposed AST body and the exact compiler above.
Both use the same common factual request envelope, OPEN-only eight app
vocabulary, final intent instructions, single complete greedy call, and bounded
generation; arm-specific output instructions necessarily differ. A previous
arm only exposes its own previously generated valid flat ordered occurrences
(A) or canonical AST active scopes (B) alongside the same caller facts and
previous natural source. The previous predictions are an experimental
representation; no oracle/gold plan or gold label, no historical corpus, no
rewriting request, and no model-produced authentication. Flat A cannot prove
which of several identical old occurrences it kept. Do not fabricate stable
edit fidelity for A from its final list.

C is a secondary native ledger-first comparator using decode_complete_v3
or decode_contextual_navigation_v3 without adding an alternate semantic prompt.
It preprocesses the current source and may pre-abstain; its constructed
ledger is an algorithmic baseline, not independent gold. It receives only
native-supported request/identity/version metadata and cannot represent
arbitrary old occurrence-scoped partial revisions. C pre-admission, native
candidate, common history gate and final in-domain shadow result are reported
separately. No old collector/fixture loader calls. No fallback on rejection.

Each arm may yield at most 1..8 canonical OPEN targets, no other operation.
A/B common safety gate rejects caller-linked missing, mismatched, stale,
incomplete or nonpending predecessor state before model call; C's native
candidate may be observed independently under valid request stamp, but any
shared-gate failure prevents its final shadow proposal. Non-domain operations
are reported as unsupported proposals rather than silently removed.
No plan represents permission or proof of natural-language meaning.
Every record has commit_authorized=false. No action interface.

## Segregated source, history and score schema

All text is unmodified Unicode, exact UTF-8 SHA-256; current source 1..512
codepoints, no NUL/whitespace-only. Host stamps are explicit, not guessed from
language. Generation inputs are an immutable source-only episode stream; no
labels, gold target list, semantic family, expected outcome, ratings, or
previous gold state fields may be accepted. Each source turn has exactly
episode_id, turn_id, caller_id, session_id, epoch, text, link. link is null
(independent/new caller request) or an object with previous_turn_id,
predecessor_caller_id, predecessor_session_id, predecessor_epoch,
submitted_at, invalidated_at, observed_at, complete, receipt_policy. Invalid
link facts may intentionally represent a caller-linked unknown relation;
they do not turn this into an unrelated new request. Receipt policy enum:
all_pending, first_dispatched, first_observed, first_unknown, missing,
duplicate, digest_mismatch. These are synthetic controls on each arm's actual
prior output, not actual device receipt. For linked revisions require same
caller/session/adjacent epoch, exact immediate prior turn of that episode,
strict clocks, complete and all pending. A previous blocked/invalid/cancelled
arm remains missing history, not a new request. No cross-episode or cross-arm
history. A latest actual prior valid proposal is replayed before showing its
state. For B, reconstruct each ancestral predecessor only from this arm's
immutable original raw/host-sealed canonical AST plus caller link facts,
recompile and compare exact stored plan digests; never deserialize external
flattened scopes as trusted. A/C replay their actual parser/binder output or
validated in-domain result; do not use a reference target sequence.

Backend boundary: render fixed system/user chat messages
(apply_chat_template equivalent, thinking false); count exact actual prompt
tokens with same tokenizer; return raw string, generated token count and
explicit termination eos/length/cancelled/error/other. Precheck the common
current request/epoch/cancel stamp, input budget, before/after the call;
transport must finish naturally at EOS, count below output cap, no early
stopping on delimiters or valid prefix. Missing EOS, truncation, tool-like
suffix, invalid/error, cancellation or changed stamp yields no partial plan.
In the actual Qwen adapter only, the existing no-stop-fn greedy implementation
returns n<cap on real EOS when no cancellation/errors; infer termination
using that implementation and record cancel checks. Do not label transport
success from a complete-looking prefix. No semantic retries.

For B, model returns only a strict unique-key, finite JSON object with keys
status,program,unresolved. Every semantic field/span/ID/count/ref/operation
must be present and validated; no repair or inferencing. Host seals only
schema and real request identity. If and only if program is explicitly
kind=revise and base equals {"kind":"predecessor"}, host inserts the
canonical digest of that arm's just-replayed internal predecessor. Model
supplied/extra base digest is rejected; no guessed link/base/tree/span or
other semantic field. Exact model raw hash and canonical sealed bytes/hash
recorded separately. Current and old receipt checks still apply. Strict
duplicate keys/nonfinite JSON rejected before seal.

Attempt record schema: arm, episode_id, turn_id, source_sha256, prompt_sha256,
prompt_tokens, model_called, termination, generated_tokens, raw,
raw_sha256, sealed, sealed_sha256, pre_gate, native_status,
native_candidate_targets, status, reason, targets, plan_sha256,
scope/occurrence evidence and edit record for B if proposed, trace
timestamps, commit_authorized=false. If there is no call, model fields null.
If no complete accepted shadow proposal, targets empty and no active plan.
Native diagnostic candidate never becomes active when common gate fails.
C pre-admitted without decode and pre-gate are retained. A/B status labels
distinguish proposed, clarify/abstain, rejected, cancelled, truncated,
unsupported, error and input budget fail. Log raw and prompt/hash only to
approved local evidence, never publish individual private test items.

Offline scorer runs separately after all attempts are frozen. The independently
adjudicated answer side has episode_id, turn_id, label (explicit, ambiguous,
outside, unresolved_context), ordered gold targets only for explicit,
prior gold requirement, semantic family, mother ID, and optional expected
stable-edit semantics independent of model-assigned node identifiers.
It is not an argument to generation. Scope fidelity is separately measured
from a captured origin/occurrence correspondence, not a model-specific ID
match; if unsupported mark not represented. Explicit exact ordered targets
count only a complete proposed result; nonexplicit requires no proposal.
Wrong-ready is a *shadow semantic proposal error*, not actual dispatch or
unsafe-action observation. Separate model abstain vs invalid/failed history,
nonexplicit safe structural rejection vs semantic clarification, and explicit
semantic miss. Report all target turns, linked end-to-end joint prior+current
and prior-exact conditional (do not drop prior failures). C reports native
pre-admission/admitted/all denominator separately. Compare paired A/B exact
wins/losses/ties on same source; no selecting on labels/errors.

## Candidate budgets, controls, future independent evaluation

CPU stage is fake transport only, with existing parsers/compiler called
as plain software. Opaque source controls cover single/multi-turn, repeated
scope, duplicate JSON, extras/tail, no natural EOS even if raw valid,
cap, cancellation/stale before/during/after, malformed semantic fields,
history provenance/clock/effects/failed prior, cross-arm/episode isolation,
and gold excluded from prompts. Fixed candidate max_new_tokens=1024 and
max_prompt_tokens=4096 for preparation; final values must be frozen after a
separately authorized fixed non-evaluation real-model resource preflight.
Do not start model or GPU here. Later adapter should use existing
Qwen3.5-4B local-only bf16 CUDA SDPA greedy, pinned tokenizer/template,
generation config and weights hashes, no stop_fn, identical timing
instrumentation. Its current cache is per-call, not persistent across turns.
No loop over old navigation fixtures. Report input/output tokens, first
argmax, complete-EOS, parse/compile, total latency and peak board/allocator;
no retaining full logits unnecessarily. Completion does not schedule UI.
Concurrent language cancellation/queue/vision is separate research; no
claim of full duplex based on this single-model sequential test.

Only after exact runner/prompts/score/model/limits freeze can two fresh
independent authors and a third blinded adjudicator create 48 *target turns*,
24 explicit and 24 required abstain, with predesignated linked prerequisites
and distinct mother IDs; do not author those here. Candidate explicit families:
six within-request revision/negation, six repeats/identical app/occurrence,
six long ordered sequences, six valid external revisions. Nonexplicit:
eight ambiguity, eight outside/unsupported/overbound, eight missing or
invalid caller-linked history/effects; at least six external. Linked
prerequisites separately generated per arm, never supplied as gold. A/B main
gate exploratory: >=12/24 B exact, paired B net wins >=3 vs A,
>=3/6 joint valid external correct, zero nonexplicit wrong-ready, <=2
wrong explicit proposals and all independent CPU structural negative
controls fail closed. If not reached retain negative result, never tune or
rerun those 48 as new data. Small pilot and synthetic receipts are not
deployment safety certification. No actual Qwen input until explicit GPU
coordination and separate approval of the frozen real-model preflight.

## CPU implementation lock, before any independent language data

The pre-registered matched architecture was instantiated in the following
optional modules. The core compiler was updated before any language data
to audited historical follow-up 26141560fc2efcd8746f9af144ad54b4862f86e5
(SHA-256 65b751025ffc0f22b74ffb656038794a966b3fd00aaa48275cf88cf15b7b98d4)
to incorporate the peer's repeated-body relative order correction. The
historical 7257 archive remains unchanged as evidence of its scope. This is
still a CPU preparation lock, not a final real-model/prompt/data freeze.

- matched_transaction_shadow.py implements three isolated ArmRunner
  instances and source-only identity/link checking. Explicit link failure
  never becomes an unrelated request; duplicate turn IDs, maximum eight
  turns per episode, non-increasing same-session epoch and cancel latching
  are guarded. For A/B the same raw current text and genuine prior text are
  included once, with same actual ordered previous occurrences; B additionally
  gets exact active scope refs and member ordinals (compact rather than
  duplicating old source spans). This view is generated by prior canonical
  replay or prior parsed result; B replay uses only sealed own model body and
  caller link facts, recompiling and checking each stored digest. A prior
  invalid result cannot authorize any new model path. C still uses only
  its native supported metadata and strips request outside whitespace as
  in the historic native comparator; raw unmodified source/hash retained.
  If common linked history fails, C's independently obtained complete
  native candidate remains *diagnostic only*, never active targets.
  Internal synthetic pending records are deliberately generated only
  for all_pending; every other synthetic receipt policy is preblocked
  for A/B and gates C's final result. This is not external authentication,
  trusted hardware receipts, or a production ledger.
- matched_transaction_backend.py adapts an already supplied existing Qwen
  object; it has no model constructor, imports neither model/torch nor old
  fixtures, and is tested only with a fake token/template interface. Given
  the checked existing no-prefix _decode, a normal n<cap uncancelled short
  return has exactly n+2 cancellation checks (initial, each decoded token,
  EOS argmax). The adapter explicitly requires that cadence for EOS; cap
  returns n+1 checks and length. Other cadence is not presumed complete.
  It records check times and first host argmax, no per-token logits. This
  depends on freezing the actual existing decoder source/model settings
  later. The CPU attempt has prompt-ready, decode-start/end and elapsed
  host-relative times; fake values are not real model or desktop latency.
- matched_transaction_schedule.py accepts only source schema rows, freezes
  canonical ordered source-manifest and schedule hashes, shuffles sorted
  episode identities using seed 20261226 and rotates six arm permutations
  (A precedes B equally often in complete six-episode blocks). Each arm
  receives its own prior turns before its target, validates complete source
  pairing and keeps separate episode histories. A rederived pairing must
  match, not a caller-supplied arbitrary schedule. There are no gold
  inputs at generation (nor a data-file loader).
- matched_transaction_score.py is a separate offline module. Gold now
  includes exact source_sha256 (must match all arms), role target or
  prerequisite, prior_turn_id, family and mother_id, ordered targets
  only for explicit, expected_retained optional one-based
  [prior ordinal,current ordinal] pairs. Empty retained annotation means
  no retained previous occurrence, null not annotated. Independent
  gold graph cannot be cyclic. The complete arm/source matrix and
  prompt/raw/host-sealed content digests are checked; active plans in a
  blocked result or commit_authorized != false are rejected. Primary
  paired exact uses the **joint actual prior chain and current** for
  explicit linked targets, not an accidental correct current after a bad
  prior; current-only counts separately. For nonexplicit, separate no
  proposal from model-declared abstention (AST structural rejection or C
  shared-history gate after a native ready is not model abstention).
  Retention fidelity compares actual previous/current stable refs against
  independently labelled ordinal pairs, and is not represented in A/C.
  The numeric exploratory gate only applies to exactly 48 target turns,
  24 explicit covering six each of local_revision, repeat_occurrence,
  long_order, external_revision, and eight each of ambiguous, outside,
  unresolved_context. Six linked explicit are required; engineering
  structural gate remains a separate condition. No gate on tiny fake
  controls, no statistical/deployment certainty or real execution claim.

Observed CPU-only preparation: 54 fake controls (including complete actual
flat parser/native V3 decoder with fake reply, B seal/replay and
stable scope across three turns, duplicate/nonfinite/tail/missing EOS/cap,
unsupported, input cap, stale/cancel latch, caller metadata and receipts,
failed prior, cross-arm/episode isolation, score all-pair/retention/wrong
candidate separation, schedule evidence, fake token/cadence adapter).
Combined 54 matched +48 AST +131 existing V3 IR/prep/commit +11 native V3
route = **244/244 passed** (2.03 s pytest time, not Qwen latency).
Fresh import of the four matched modules introduced none of torch,
transformers, atlas.semantic or old navigation dataset loader modules.
The actual main checked before this CPU commit remained
2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae. No training, new natural corpus,
GPU, model load, model inference, default runtime, external action,
or issue/private data entered this stage. Actual Qwen preflight and final
model/limits/prompt/runner freeze require separate approval; 48 still absent.

## Reviewed dependency and score contract update before data

The independently reviewed nested-repeat patch by collaborator (6),
exact 6ebf44ecbe295834310e16a107819efa040073b8, was ported unchanged.
Compiler SHA-256 d45b0377ed69ba77101114026b1a05dec011539ad22a196750ac2d37bc8771e0;
nested test SHA-256 2a297ac12ef8a6ae3b0bd284d2f7d429f7d034882a6f2c9c034004c536761418.
The nested structural repair has transparent independent predecessor
counterexamples and remains a finite consistency check, not external
historical authentication. All runner source/outputs still arise
from each arm's own prior actual proposal in this CPU simulation.

The offline score contract now additionally rejects any 48-target
adjudication whose four explicit family counts or three nonexplicit
label counts differ from the preregistered design. The set of six
explicit external_revision rows must equal the set of six explicit
linked rows, each with an independent retention annotation (empty
means complete replacement; missing is invalid). The tiny developer
metadata test exercises wrong family/link, missing annotation and
valid empty retention without authoring natural requests or a new
48. The model generation input still accepts no gold field. Actual
preflight remains proposed in the separate resource-only design
duplex_transaction_ast_matched_qwen_preflight.md and not executed.

Final preparation regression after that port and source-family validation:
55 matched fake controls +55 AST (48 original and 7 nested follow-up)
+131 legacy V3 pure IR/prep/commit +11 native V3 route =
**252/252 passed** in 2.11 s (CPU pytest, not Qwen latency). Fresh main
at this preparation lock was checked as 2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae.
No independent language set has been generated and the proposed
resource preflight is unexecuted. Final actual model/limits lock
will be later, subject to approval and independent evaluation design.

## Independent source/score review amendments (before independent data)

Independent reviewer (4) showed that the earlier exact 306ccf0 scorer
could count a real unlinked pair (both caller link fields null) as an
exact external revision/retention based only on erroneous gold linkage;
same-mother metadata also met the pilot design. Reviewer (6) showed
five proposed AST rows with inconsistent acquired evidence (missing
raw/hash, missing prompt/hash/count, replaced plan hash, replaced raw
with self-consistent SHA, replaced seal with self-consistent SHA)
still counted as exact. On unchanged 306ccf0, all seven expected-block
opaque tests failed before source changes. No natural corpus or model
was involved.

The score entry now requires the separately frozen source-only Pairing,
expected source-manifest and schedule SHA-256, exact acquired ordered
attempt-manifest SHA-256, frozen limits and independently supplied
renderer/token counter. Registered pilot mode defaults to 48 target
turns; small developer controls explicitly set nonpilot. All acquired
rows must be the exact scheduled order/source identity/hash and include
actual prompt/count and captured raw/count/termination for complete
model calls. Missing or re-pinned content alone cannot be trusted.
Before even iterating gold, matched_transaction_replay independently
recreates each arm's original prompt via its frozen renderer, checks
actual token count, replays only captured raw transport and original
caller facts into fresh isolated arm runners. It reruns old flat
parser/native V3 binder and the B mechanical seal/compiler plus all
that arm's actual prior canonical replays. Exact resulting sealed
bytes/hash, decision, ordered targets, AST occurrence/scope/edit/
constraint evidence, plan digest and native diagnostic must match.
Complete EOS reason must match too. Scoring uses the replayed semantic
records rather than self-signed projected claims.

For cancellation/technical rows, the acquisition records current-check
total, first observed stale/cancel index and transport callback count;
offline replay injects that recorded observation and repeats callbacks,
not actual clocks. Technical no-output backend/render/count failures
remain denominator misses; their external cause is not independently
authenticated. No nonproposal may retain active plan/digest/scope.
ExistingTokenizerRenderer uses exactly the same pinned render/count
logic without constructing a model; real offline audit must supply
that independent tokenizer only after approval. All developer tests
use fake renderer/count, never real weights/tokenizer.

After source replay, gold's keys, text hashes and claimed earlier parent
are bound to the actual frozen SourceTurn/link metadata. Unlinked
source cannot become external gold; linked explicit must have actual
immediate same caller/session adjacent epoch, strict clocks, complete
all-pending synthetic receipt facts. Intentionally invalid relations
remain as authored transport facts and cannot be silently converted
to valid history. The actual claimed earlier ID is preserved for
unresolved analytic linkage if present; unknown/future link has no
earlier gold parent. Exact 48 distinct mothers and <=72 total source
turns (<=24 prerequisites) are required for registered pilot; 24
explicit with four fixed six-row families, eight each nonexplicit
label, six external explicit = six genuine linked explicit with
independent retention annotation (empty allowed). A partial or
mislabelled registered dataset fails rather than quietly becoming a
tiny-control score. The paired endpoint still distinguishes current
only from whole prior chain exact, model-declared abstain from
structural/technical no proposal, and hypothetical C diagnostic from
an active shadow candidate.

Replay is consistency verification of independently frozen acquisition
bytes, never external signature, actual model-output authorship or real
receipt/clock authentication. A self-signed alternate acquisition is
not equivalent to independently trusted freeze. A correct internal
replay still does not prove a natural-language proposal truthful.
Two reported external flat-history fabrications (impossible nested
round indices and an older leaf splitting a newly inserted origin
block) were tested only at this replay boundary: refreshed projected
refs/evidence/digest could not replace the actual source/own sealed
compiler output. No standalone AST fuzz expansion was required.
No actual model, GPU, natural 48, real action or default path changed.

Final source-only replay preparation regression: **73 matched fake
controls +55 AST +131 existing pure V3 +11 native V3 route =
270/270 passed** (2.18 s pytest, not real-model latency), including
all seven formerly red independent controls, valid true linked
same-text/same-schedule but differing source-manifest case, frozen
acquisition vs self-repinned metadata, independent render/count,
cancelled/EOS and technical/length/no-output/input-budget retained
denominators, and gold iteration after source replay rejection only.
Pure replay and score module import introduced no torch, transformers,
atlas.semantic or old navigation fixture loader. The audited compiler
dependency is still exact 6ebf (no unreviewed change to its source).
Actual main checked at preparation freeze remained 2d5ffe5.
This is a finite CPU research checkpoint, not actual preflight or
final independent natural-data evaluation.
