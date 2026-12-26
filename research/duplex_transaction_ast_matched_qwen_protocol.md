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
