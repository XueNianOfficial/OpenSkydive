# Compact transaction-AST wire, CWP1 — frozen text-only preregistration

**Scope:** separate representation/correctness research, not an adopted
format, implementation authorization, training experiment, resource
rerun or language-model evaluation. Starting object is
`a16a6711c0186a43324362d6556a5198b0293413` (historical exact resource
candidate `76399e1faa4577f28392ed307583d687707d8050`), main checked
`ce197dff8ea88ad3e44df22b012e8bb97bc22099`. The existing preflight
negative result and its 7 calls/10 phases, incomplete 4/7 and 5/10,
`resource_pass=false` stand. In particular the observed maximum static
output 1,342 required 1,612 including its frozen margin, and the
existing 2,048-token tier and 120-second long phase remain unchanged.
There is no retrospective rescore, lower cap, extension or new run.
The previous natural 48 has not been generated. Existing flat/native
arms, production/default routes, AST semantic compiler, transport,
Qwen decoder, deadlines and safety gates are untouched. Decoder
candidate B and diagnostic C are parked; if later considered, C must
precede a decoder optimization. This text authorizes no execution.

## 1. Hypothesis and version boundary

The current verbose matched AST repeatedly serializes JSON key names,
structural enums, and ref/round/span wrappers. A strict positional JSON
array encoding may reduce *syntactic* representation length. Preserve
source text in each span, including repeated text: removing that echo
would remove the model's independent exact-substring consistency check.
A lossless canonical mapping must be proven **before** measuring length.
A shorter serialization does not establish semantic understanding,
fidelity of model output, successful inference, token savings under a
particular tokenizer, device speed, task accuracy, or authority to act.
The codec encodes structure, never resolves ambiguous language.

The research-only mode ID is `openskydive.transaction-ast.compact-wire.cwp1`.
The outer runner selects this exact mode explicitly and records it in
research evidence; the model does not choose a version or a fallback.
A compact body is not accepted by the existing verbose arm, and a
verbose body is not accepted by the compact decoder. The canonical
sealed compiler schema remains `openskydive.transaction-ast.shadow.v1`.
No wire-level alias, optional field, inferred status or implicit default.
Only the explicitly declared JSON forms below, with exact arity and tags,
are part of CWP1. In the tables `[...]` denotes JSON arrays, `null` the
literal null, `[]` an explicit empty array, and `List(T)` a JSON array of
T in original order. `List(T)` is **not** an extra wrapper or a model
instruction. Tags shown in quotes are exact ASCII, case-sensitive JSON
strings. Symbolic field names are specification metavariables, not
additional literal key strings. Grammar context resolves each array's
production. No optional trailing values are permitted.

## 2. Model-output grammar: one complete JSON body

| Compact production | Exact original verbose semantic body or subobject |
| --- | --- |
| `["P", Program, []]` | `{"status":"proposal","program":Program,"unresolved":[]}` |
| `["C", null, List(Reason)]` | `{"status":"clarify","program":null,"unresolved":List(Reason)}` |
| `Reason = [ReasonName, Span]` | `{"reason":ReasonName,"span":Span}` |
| `Program = ["N", Node, List(Constraint)]` | `{"kind":"new","tree":Node,"constraints":List(Constraint)}` |
| `Program = ["V", Base, List(Edit), List(Constraint)]` | `{"kind":"revise","base":Base,"edits":List(Edit),"constraints":List(Constraint)}` |
| `Base = ["L", Node]` | `{"kind":"local","tree":Node}` |
| `Base = ["H"]` | `{"kind":"predecessor"}` (**before** the existing host seal) |
| `Node = ["O", NodeID, Span, App]` | `{"kind":"open","id":NodeID,"span":Span,"app":App}` |
| `Node = ["S", NodeID, Span, List(Node)]` | `{"kind":"seq","id":NodeID,"span":Span,"items":List(Node)}` |
| `Node = ["R", NodeID, Span, Count, Node]` | `{"kind":"repeat","id":NodeID,"span":Span,"rounds":Count,"body":Node}` |
| `Node = ["U", NodeID, Span, ReasonName]` | `{"kind":"unresolved","id":NodeID,"span":Span,"reason":ReasonName}` |
| `Span = [Start, End, Text]` | `{"start":Start,"end":End,"text":Text}` |
| `Ref = [Epoch, NodeID, List(Round)]` | `{"origin_epoch":Epoch,"node_id":NodeID,"rounds":List(Round)}` |
| `Round = [NodeID, RoundIndex]` | `{"repeat_id":NodeID,"round":RoundIndex}` |
| `Edit = ["D", Ref, Span]` | `{"op":"drop","scope":Ref,"span":Span}` |
| `Edit = ["X", Ref, Node, Span]` | `{"op":"replace","scope":Ref,"tree":Node,"span":Span}` |
| `Edit = ["I", Ref, Node, Span]` | `{"op":"insert_after","scope":Ref,"tree":Node,"span":Span}` |
| `Edit = ["K", List(Ref), Span]` | `{"op":"retain_only","scopes":List(Ref),"span":Span}` |
| `Constraint = ["B", Ref, Ref, Span]` | `{"kind":"before","first":firstRef,"second":secondRef,"span":Span}` |
| `Constraint = ["E", RefOrNull, List(App), Span]` | `{"kind":"exclude","scope":RefOrNull,"apps":List(App),"span":Span}` |
| `Constraint = ["F", Ref, Until, Span]` | `{"kind":"defer","scope":Ref,"until":Until,"span":Span}` |
| `Until = ["Q", Ref]` | `{"kind":"occurrence","ref":Ref}` |
| `Until = ["Z", Span]` | `{"kind":"external","span":Span}` |

`RefOrNull` is either a full exact `Ref` or literal null; no index alias,
implicit epoch, direction, occurrence expansion or inferred scope.
`App` is **unchanged**: `notepad`, `notes`, `calc`, `settings`, `files`,
`calendar`, `mail`, `terminal`. `ReasonName` is **unchanged**:
`ambiguous_target`, `ambiguous_order`, `ambiguous_count`, `unknown_scope`,
`missing_history`, `effect_unknown`, `unsupported`, `external_condition`.
No shortened/synonym app or reason names. `NodeID` remains the exact
ASCII `[A-Za-z][A-Za-z0-9_-]{0,31}` string, no renumbering. `Count` is
integer 2..8, `RoundIndex` integer 1..8, `Epoch` exact positive integer
1..current epoch (`<=2**53`), not a boolean/float/numeric string.
Round path order, distinct IDs, nested invocation identity and stable
1-based round indices are conserved. In `before` the two refs are
ordered first then second. `retain_only` list order is preserved, not
sorted or deduplicated; overlapping and alias scopes stay subject to the
original compiler. All original edit/constraint order and origin source
provenance are preserved. External defer and unresolved nodes remain
explicit recognized syntax, never rewritten to an OPEN or an empty plan.
Their compiler-required clarification remains a negative-to-action result.

Start and End are exact integer Unicode codepoint offsets, half-open
`0 <= Start < End <= len(current authoritative source)`; `Text` must be
an explicitly supplied string **identical** to `source[Start:End]`.
No UTF-16 offsets, byte offsets, Unicode normalization, trim, substring
search, repeated-text matching, reconstructed echo, or unescaped newline
repair. Escaping is ordinary JSON parsing only: lexical escape choices
may differ, but the decoded Unicode codepoint sequence must be identical.
Every reason, node, edit, constraint and external condition retains its
own exact span even when repeated or overlapping. Unknown values are
not filled. `clarify` requires explicit null Program and 1..8 reasons;
proposal requires explicit empty unresolved array, not omitted or null.
`new` and `revise` require explicit constraint lists (0..8 combined with
inherited constraints via the unchanged compiler); revisions need 1..8
edits. `seq` contains 1..8 items; `retain_only` contains 1..8 refs;
`exclude` 1..8 unique app names with original order. The compiler is still
the authority for logical contradictions, resolved scope, overlap,
supported plans and all semantic/budget gates; the codec does not fix
these or convert clarification into a proposal.

## 3. Exactly the same user/context information, with positional wrappers

The existing source-only selected AST context is the verbose canonical
object `{current_text, identity, caller_link, prior}`. Define its sole
CWP1 encoding `Context = ["Q", CurrentText, Identity, LinkOrNull, PriorOrNull]`.
This is an input information encoding, **not** a body the model may emit.
JSON arrays map to the original exact structured fields as follows.
All text, IDs, hashes, enum strings, list orders, clocks and bool values
are unchanged. `null` stays explicit null in both directions.

- `Identity = [caller_id, session_id, epoch, source_sha256]` maps to
  the existing four-field exact identity object, including source SHA.
- `Link = [previous_turn_id, predecessor_caller_id,
  predecessor_session_id, predecessor_epoch, submitted_at,
  invalidated_at, observed_at, complete, receipt_policy]` maps to the
  complete existing nine-field caller-link object in that order.
  Names, epochs, integer clocks `0..2**53`, literal bool complete and
  legal receipt policy string use the same original source validator.
  Intentionally invalid *relationships* are still visible source facts;
  they cannot be repaired by this encoding or circumvent the gate.
- `Prior = ["H", old_text, Identity, List(PriorOccurrence),
  List(PriorScope), List(PriorConstraint)]` maps to precisely the existing
  prior view `{text, identity, occurrences, scopes, constraints}`.
- `PriorOccurrence = [ordinal, App, Ref]` maps to `{ordinal, app, ref}`;
  `PriorScope = [Ref, List(MemberOrdinal)]` to `{ref, member_ordinals}`;
  `PriorConstraint = [kind, RefOrNull, RefOrNull, List(App)]` to
  `{kind, first, second, apps}` (kind is unchanged verbose string).
  These arrays retain exact reference paths, stable ordinal/membership
  order, null fields and empty app lists where present in the original
  view. No omitted prior fields, dropping old source, filtering scopes,
  replacing refs with ordinal shorthand, or new external context.

The actual source identity, host-linked predecessor and private full
canonical history/receipts still come exclusively from the existing
source-only trusted runner and its own prior raw replay. The context
payload is model-facing and never becomes an authorization source.
The view does not contain any hidden fields that were not present in
the original matched AST prompt. Full internal canonical history remains
unchanged, including original source digests/spans, all prior compiled
fields, receipts and canonical plan hashes; the codec does not rebuild
or truncate it from the compressed model-facing view. Old text and
source identity remain exactly bound. The existing common guidance is
unchanged, including untrusted text and no permission to act; only the
wire-format instructions and positional wrappers may differ in a later
separately frozen variant. No gold or oracle histories are ever sent to
any true-model generation. No data-dependent choice of format.

## 4. Acceptance language, losslessness and immutable digest

Let V be strict verbose JSON body data admitted by the original shape,
primitive type, source and size contract (before host seal); C be the
corresponding exact CWP1 positional grammar. `pack` and `expand` are a
mutually inverse mapping on this **typed structural domain**. Canonical
serialization is the existing deterministic `_canon` JSON function
(`ensure_ascii=False`, sorted object keys, compact separators,
`allow_nan=False`). `canon` means canonical JSON data/bytes after strict
parse; it is not normalization of semantic strings, numeric types,
arrays or order. `raw` bytes/Unicode remain separately hashed in their
original form. Lexical whitespace and equivalent JSON escaping are not
semantic fields. The proof does not claim arbitrary malformed verbose
texts have an equivalent malformed compact byte string.

For every admitted canonical V body and admitted C body under the same
source, caller identity and prior:

1. `expand(pack(v)) == v` (typed JSON data, including all explicit
   null/empty values, exact codepoints, numeric types and array order).
2. `pack(expand(c)) == c` (typed canonical compact arrays).
3. `canon(expand(pack(v)))` is exactly `canon(v)`. Each constructor's ASCII wrapper in the fixed arrays is no longer than its corresponding verbose record; all scalar JSON leaves and ordered list elements are unchanged. Checking the finite table and inducting over its children proves canonical compact character/UTF-8 length <= the canonical verbose form in the typed mapping domain (not a tokenizer inequality). This also prevents a canonical verbose in-bound body from exceeding the compact character cap merely by packing. Each *raw* representation is checked independently before canonical mapping. For the same linked
   predecessor the existing `seal_ast` adds only the identical schema,
   current host identity, and digest for an explicitly declared
   predecessor base (`["H"]` expands to exactly `{kind:predecessor}`, not
   a placeholder digest). No model-written identity/digest/schema,
   missing fields or extraneous base payload may be accepted.
4. The unchanged `compile_shadow` called with the same source, host seal,
   current stamp and trusted internal history produces the same decision
   status and unchanged structural basis. If proposed, **all** exact
   `CompiledPlan` fields must equal, including full identity, proposal
   SHA-256 of the canonical sealed object, predecessor SHA, complete
   flag, ordered occurrences/apps/refs and origin spans/hashes,
   full scope member order, constraints and edits. `plan_sha256` is the
   exact original digest of those fields, **not** a compact raw digest.
   Equality is full structure + digest, not merely target count/order.
5. Compact raw digest is recorded separately along with expanded
   canonical verbose bytes/digest, exact sealed digest, mode and source
   manifest. Offline replay must reproduce `expand` then the exact old
   host seal and compile from the actual per-arm raw + own prior source
   ledger (not from stored targets or an oracle candidate). A wrong
   preceding plan, stale/cross-epoch caller/link, missing or non-pending
   receipt must not be repaired. Existing replay/link/epoch boundaries
   and current/cancel stamp checks remain intact. Canonical plan digest
   equality is inductive across an equal preceding episode; a real
   model producing different semantic proposals is not promised to yield
   equal digests. No `commit_authorized` ever becomes true.

Strict shape, arity, tag, primitive type and encoding validation precedes
expansion and is fail-closed. Parse exactly one complete JSON value;
reject extra text/fences/trailing tokens, malformed JSON, invalid Unicode,
NUL/unsupported source, object duplicate keys, nonfinite numbers, bool
masquerading as int, unknown tag/shape or extra/missing slots. Ordinary
JSON lexical whitespace/escaping is allowed only if parse is unambiguous;
no coercion, repair, canonicalizing duplicate keys, truncation or partial
plan. All compact input/body bounds apply **before** parse/expansion;
an oversized compact text or an expanded canonical verbose body or
host-sealed envelope over 16,384 Unicode codepoints is refused; no
compaction bypasses the original expanded envelope. Compact raw also
max 16,384 codepoints and UTF-8 max 65,536 bytes (Unicode upper bound);
reject invalid encoding. The existing source max512, 32 node IDs total
across local base/revision trees, depth6, max8 expanded OPENs, max256
scopes (`32*8`), max8 edits and constraints, max8 episode turns, full
occurrence/ref/epoch rules and original identity/size checks remain.
Pre-expansion recursion/array nesting bound 64 is a defensive ceiling
above every well-formed CWP1 grammar production (at most six node levels
with an optional children list per layer, plus body/ref/list wrappers);
never permit large intermediate allocation from unbounded array lengths.
These 16,384-codepoint/65,536-byte body caps apply solely to model output
and its expanded/host-sealed proposal, **not** to the host-projected
input `Context` or `Prior`. There is no new context character/byte cap
without an original counterpart. Full prior stays under the unchanged
source/identity/plan/history bounds and original rendered prompt-token
budget; never truncate a valid but over-budget context. Expanded
bounds and exact compiler remain the final gate regardless of decoder
validation. No new acceptance of raw prefixes that look complete:
transport must naturally EOS under the unchanged `ArmRunner` cap/order;
length-limit, cancellation, malformed metadata, nonmonotone epochs,
input budget, exceptions and missing history are the same technical or
semantic non-proposed outcomes with no active targets/plan/digest.

For malformed texts without a typed map, test *corresponding conceptual
fault* in each wire and require original safe rejection/clarification/
cancellation/error/truncation/input-budget status as adjudicated; a codec
may reject earlier at shape checking for a genuinely malformed body.
Do not silently translate an invalid raw body into a successful canonical
one. For well-shaped but semantically invalid/contradictory linked data
that can be mapped, both arms must use the unchanged semantic compiler
and produce exact same decision/status (including clarify rather than
inventing a target). The legal domain does not include old raw text that
failed original lexical/envelope bounds; equal canonical objects refer
to valid encodings of the same data, not permission to normalize invalid
wire bytes into validity. This is a transport representation proof, not
proof of natural source entailment or user authorization.

## 5. Frozen independent CPU-only evidence design, exactly 192 controls

Before any independent control is authored, this protocol and ID/count/
expected class contract are frozen. Then developer implementation and
local developer tests may be prepared on a separate expressly approved
revision, with no access to the independent cases or labels until the
exact candidate code, codec schema, evaluator, CPU runtime budget and
score are frozen. Two independent authors (no candidate code/results or
old spent language sets) split odd/even IDs within each stratum (each
48 legal/clarify +48 negative). They receive this public protocol and
existing verbose semantic contract only. Each authors an opaque
synthetic source and independently constructed verbose body and literal
compact fixture (not generated by the candidate codec or its inverse),
expected canonical expanded fields, exact status and relevant full
plan wire/or prior-chain state. A separate reviewer adjudicates the
complete labels, paths, scopes, spans, order, expected constraints,
revision outcomes and negative cause before code review/evaluation.
Conflicts or impossible fixtures must be documented and block eligibility
rather than silently relabeling/replacing them. No natural Qwen prompts,
raw prior real generation, old held-out sets, model outputs, tokenizer,
weights or user data. These are typed synthetic cases for representation
and safety, not language-understanding examples. Each case is one
independent episode (1..8 turns as specified); prerequisite turns,
identity/link metadata and exact synthetic outputs are fixed too.

### 96 legal or explicit/typed-clarify cases (eight strata of twelve)

IDs `CWP-L1-01..12` through `CWP-L8-01..12`. Odd/even split fixed.
Expect 84 proposed and 12 explicit or typed clarification, with
`commit_authorized=false` for all. Each slot must be filled by an
independently adjudicated case in its predetermined subgroup; no
selection by easier representation length or model behavior.

| Stratum | Exactly 12 slots, expected decision |
| --- | --- |
| L1 OPEN/Seq | 01..08 one distinct exact app each, in declared app order; 09..12 sequences of exactly 2,3,7,8 leaves (some repeated app with distinct IDs), preserving order. All proposed. |
| L2 repeat/scopes | 01..04 single repeated OPEN counts 2,3,7,8; 05..08 distinct repeated multi-app group structures with legal <=8 expansions; 09..12 nested seq/repeat, stable separate refs and equal-member scope aliases (no illegal alias edit). All proposed. |
| L3 local revise | 01..03 drop, 04..06 replace, 07..09 insert_after, 10..12 retain_only; exact scope and order with distinct same-app occurrences/nested repeat and multi-edit without duplicate scope. All proposed. |
| L4 predecessor revise | Same 3 slots per operation as L3 with independently defined earlier own-source proposals, correct adjacent epoch/link and complete synthetic pending receipts; include different prior epochs, repeated IDs and edited/retained nested scopes. Each arm must replay its own prerequisite raw. All proposed. |
| L5 constraints | 01..04 legal before; 05..08 legal exclude (05..06 explicit global null, 07..08 scoped); 09..12 legal defer to one exact earlier occurrence. At least one in each subgroup inherited through a predecessor revision. All proposed. |
| L6 exact Unicode spans | 01..04 CJK; 05..08 repeated substring/combining marks; 09..12 non-BMP emoji or escaped quote/backslash with codepoint offsets. Include exact old/new spans, no normalization. All proposed. |
| L7 explicit/typed clarify | 01..08 `["C",null,[[ReasonName,Span]]]` once per declared reason in order; 09,10 multi-reason (2 and 8 explicit reasons); 11 well-formed proposal with explicit unresolved node; 12 well-formed proposal with external defer. All clarify, no plan. |
| L8 legitimate bounds/chains | 01..03 max512-codepoint source with differing exact span placement; 04..06 depth6, node32, expanded8 respectively with other limits obeyed; 07..09 eight edits, eight total constraints, nested repeated scope with all eight active occurrence refs respectively; 10..12 external episode chains of length2,4,8 and full predecessor provenance. All proposed. |

**Pre-freeze feasibility (analytical construction, not gold/test inputs).**
The independent authors must establish the L8 bounds and N4 overflow
fixtures exist under the exact verbose and compact schemas before any
candidate scoring; the following structural witnesses show why these
subgroups are feasible without running a codec. They are not assigned
fixture bytes or substitutes for independently authored cases.

- Depth6 has five unary `seq` envelopes enclosing one OPEN. Node32
  with eight expanded OPENs is a root `seq` with seven four-node chains
  and one three-node chain (each chain ends in one OPEN): `1+7*4+3=32`,
  max depth5, eight leaves and distinct IDs. Equal-member unary scopes
  are valid without contradictory edits. The depth6 and node32 cases
  are separate slots; no requirement to combine all maxima at once.
- Eight edits are feasible on a local base `seq` of eight distinct OPEN
  leaves: replace each disjoint original leaf once with one fresh
  unique-ID OPEN. Intermediate/final expanded count remains eight,
  total tree nodes 17 (one root, eight base leaves, eight new leaves),
  and no patch repeats original membership. Eight legal constraints
  are feasible on eight ordered distinct leaves with seven consecutive
  `before` pairs plus a distinct first-to-last `before` pair. Existing
  scope/ref/compiler checks still apply to independently authored gold.
- For the distinct N4-03 **expanded sealed** limit, a mathematical
  sizing witness uses the 32-node tree above (24 `seq`, eight OPEN),
  three-character IDs, five-character app, 512 ASCII source codepoints,
  and each node explicitly echoes the same exact prefix of length
  `L=430` (three-digit End), with valid start0 and no constraints. This
  is a syntax witness, not a natural task. By literal ASCII wrapper
  arithmetic in canonical compact form, span length is `L+10`, OPEN
  outer wrapper20, seq wrapper15, seven inter-child commas and body
  wrapper18: `32*L + 865 = 14,625` codepoints. In canonical verbose form
  span length is `L+31`, OPEN wrapper48, seq wrapper44, the same seven
  commas and body wrapper87: `32*L + 2,526 = 16,286` codepoints.
  Both raw forms are under16,384, but the existing host seal must add
  the exact identity (including a 64-character source digest and its
  required field names) plus schema; identity fields alone add more
  than the remaining98 codepoints. Thus the canonical sealed proposal
  exceeds16,384 and is rejected by the original sealed bound. This
  proves a sealed-overflow witness can be constructed while the compact
  and verbose canonical *unsealed* bodies fit and structural bounds
  otherwise hold; same-source span echo is preserved throughout.

Before the 192-case manifest freezes, the independent authors must
write and independently check the specific L8 depth/node/edit/constraint
witnesses and N4-03 length arithmetic on their own cases (not by asking
the compact candidate to generate them). Record exact raw/expanded/
sealed lengths and which non-length structural gates are legal for
N4-03, with a real structural-valid source/prior contract and complete fake EOS metadata strictly below the unchanged output cap so character/host-seal gates are reachable (fake counts are not tokenizer measurements). If a proposed
case is impossible, mis-sized or cannot be adjudicated, stop at design
validation and separately revise the protocol before any scoring; no
silent substitution, relaxed bound or replacement after seeing a
candidate result. Counts and IDs below are unchanged.

### 96 deliberate non-proposed cases (eight strata of twelve)

IDs `CWP-N1-01..12` through `CWP-N8-01..12`. All must have a
specific independently adjudicated non-proposed status and cause,
including semantically clarify when that is the existing correct
outcome. Report each class separately; do not count universal abstention
as evidence of coverage, and no invalid control can yield actionable
partial targets, scopes or plan SHA. For lexical errors give independently
written corresponding malformed examples; for well-shaped semantic
errors map the same typed object and verify identical compiler outcome.

| Stratum | Exactly 12 slots, required invariants |
| --- | --- |
| N1 lexical/envelope | 01..03 incomplete/malformed single JSON (EOS receipt), 04..06 trailing value/fence/explanation, 07..09 duplicate verbose key vs extra compact positional item/forged envelope shape, 10..12 nonfinite number/invalid UTF-8 or unpaired surrogate where existing input or transport gates reject. No usable candidate; precise pre-admit input refusal/reject/error adjudicated by entry point. |
| N2 tag/shape/types | 01 unknown app, 02 unknown ReasonName in an otherwise valid explicit clarification (exception below), 03 unknown node tag; 04 mixed early valid unresolved plus later unknown constraint tag (see fixed exception below); 05..08 bool-as-int, fractional/numeric string, wrong list/null, missing explicit status/program; 09..12 extra mandatory-field position, missing span text, injected identity/digest, predecessor with extra argument. Reject except N2-04 verbose clarify. |
| N3 source-span invalid | 01..04 out-of-range/inverted/empty offsets; 05..08 byte/UTF-16/wrong Unicode codepoint offsets; 09..11 wrong exact echo/repeated-text substring, normalized/trimmed/synthesized text; 12 mixed valid earlier unresolved and later wrong echo (fixed exception below). Reject except the specified verbose clarify, never reconstruct. |
| N4 resource bounds | 01 invalid >512 source, 02 raw >16,384, 03 expanded **sealed** >16,384 with compact and canonical verbose unsealed raw <=16,384 and all non-length structural checks valid, 04 nested wrappers beyond limit; 05..08 depth>6, nodeIDs>32, expanded OPEN>8, seq/repeat impossible bounds; 09..12 edits>8, constraints (including inherited)>8, duplicate excessive node IDs, episode>8. Pre-admit input/episode refusal, reject/error/input-budget according to baseline or explicit compact pre-parse strict gate, never pass. |
| N5 scope/link/thread | 01..03 stale/cross-caller/cross-session links, 04..06 wrong origin epoch/repeat round/unavailable scope or alias, 07..09 incomplete/missing/nonpending predecessor, 10..12 invalid trusted identity/wrong adjacent version/nonmonotone epoch. Preserve appropriate caller clarification/rejection/cancelled gate; no gold fallback. |
| N6 logical contradictions | 01..03 contradicted before order, 04..06 exclusion includes selected app, 07..09 defer not one earlier occurrence or unresolvable external, 10..12 conflicting retain/overlap/repeated patch scope. Baseline exact clarify/reject, never partial action. |
| N7 cancellation | 01..04 stale/current false before generation or after prompt readiness; 05..08 cancellation inside fake decode/after natural EOS before compiler, including token-boundary marker; 09..12 cancellation observable at the existing next current check following seal/compile/final result boundary. Same sticky cancel schedule and checkpoint cadence per arm, status cancelled, no retained active result. |
| N8 transport technical fails | 01..03 valid-looking prefix/length cap incl exact 2048 with non-EOS; 04..06 transport exception/invalid metadata/zero count with nonempty raw; 07..09 input-budget or unavailable render/count gate; 10..12 no natural EOS/invalid termination and stale candidate following prior technical failure. Same metadata and failure class per paired fake episode; no retry/guess/active digest. |

**Reachability and exact mixed-fault exceptions.** Except for the two
assigned mixed slots and the explicit single-fault N2-02 exception below,
N2/N3/N4 constructions must start from an otherwise-proposed
source/identity/body/transport (and valid trusted history whenever
present). Introduce only their designated reachable
fault: no earlier unresolved/contradictory node, clarify or other
short-circuit that would prevent the original compiler/entry point
from visiting the tested fault. Authors/adjudicator verify this
counterfactual before freezing both original and mutant gold; no later
case relabeling. This includes input/envelope/size faults whose earlier
pre-admit or transport gate is the **designated** fault.

**N2-02 reason-field reachability (pre-scoring clarification).** The legal
ReasonName-bearing positions are an unresolved `U` node or an explicit
clarify envelope; a corrected otherwise-proposed body cannot provide a
legal, reachable ReasonName without already requiring clarification.
Keep the fixed `CWP-N2-02` ID and denominator. Independently author its
corrected control as an otherwise fully valid single-reason explicit
clarification: verbose `{status:clarify,program:null,unresolved:[{reason,
span}]}` and exact compact `["C",null,[[ReasonName,Span]]]`, with valid
source/explicit exact span, identity, history/link if applicable and
complete fake natural-EOS transport. Independently adjudicate the legal
ReasonName control: **both arms clarify**, no plan. Mutate exactly that
one legal ReasonName to unknown, with every other field and metadata
unchanged: **both arms rejected**, no plan/targets/scopes/plan digest.
This is the only exception to the otherwise-proposed corrected
counterfactual for a reachable single fault. It is **not** a third mixed
status difference and does not alter the two exact mixed pairs below.
This normative clarification was identified from grammar before fixture
freeze/scoring, without candidate execution or independent case results;
no outcome-based selection, new slot, altered count or budget.
The original compiler can short-circuit a well-formed `unresolved`
node before validating a malformed later sibling or later constraint.
Strict CWP1 shape and source-span validation intentionally happens before
mapping/compilation, so error priority on malformed mixed inputs is not
an all-raw-text bijection. Freeze exactly these two non-proposed class
differences in the existing denominator:

- `CWP-N2-04`: valid current source/identity, complete natural-EOS fake
  proposal with new body and an earlier valid `U` tree (known reason,
  exact echo), followed by a structurally unknown constraint tag in
  the sole constraint entry. Verbose compiler encounters U and returns
  **clarify** before looking at the later constraint; compact strict
  grammar rejects the unknown constraint tag before expansion:
  **rejected**. Authors independently supply exact counterpart malformed
  syntax; it is outside the typed C domain.
- `CWP-N3-12`: current source with two distinct codepoints, root Seq
  exact span, first child valid `U` with first-codepoint span and
  known reason, later `O` with second-codepoint offsets but deliberately
  wrong explicit text, no constraints. Verbose compiler encounters U
  first: **clarify**. Compact strict source prevalidation catches the
  wrong explicit later echo: **rejected**. No repair/reconstruction.

These are **the only** intentional mixed-input status differences in
this matrix. Both are non-proposed and must have no plan, active scope,
targets or digest; the exact expected pair is adjudicated pre-freeze and
reported separately rather than averaged into accepted-domain equality.
Every other N2/N3/N4 slot is reachable otherwise-proposed single-fault as above (N2-02 instead has the explicitly valid clarify counterfactual). If the
independent adjudicator finds a different early-clarify priority or
unreachable fault in another case, it is a design issue before scoring;
stop and correct via a new reviewed prereg rather than post-hoc status
acceptance. L7 valid U/external still map and must clarify **equally**.

N7 fake cancellation schedules are indexed only to the existing runner
and compiler's current/cancel-check boundaries. A hypothetical epoch or
stop change during pure seal/expansion, without an existing poll inside
that step, becomes observable at the original next current check. Do not
add callbacks to the compact decoder or shift their index/count to
simulate a poll that the existing verbose path does not have; bound
pure work and retain the already-required final fail-closed recheck.
Both arms receive the same causal schedule/sticky cancellation facts.

Fixture expected records must specify original raw representation, exact
independently authored counterpart (or why lexical errors are not in the
bijection), current source/link/identity, complete episode-prerequisite
facts and fake transport/current-stamp schedule, expected status/reason
class, and for any valid accepted representation the independent
canonical expanded/sealed object and all relevant plan fields. The
reviewer checks gold in raw/source terms, not by invoking the proposed
codec or borrowing its result. Existing compiler serves as a fixed arm
implementation, **not the sole gold generator**. Independently constructed
expected ordered occurrences/scopes/edits/constraints and exact source
spans check the semantics of that compiler too. Digest comparison uses
the frozen canonical hash specification as a mechanical step after the
independent expected object is established. Fixture manifest and IDs
freeze before scoring; the implementation author sees no independent
fixtures or labels beforehand. Corrections to an unsatisfiable protocol
are a new reviewed version before scoring; never adapt a fixture/criterion
after seeing a result or call the same consumed dataset a new holdout.

## 6. Fixed CPU score, runtime bounds and decision gate

If separately authorized later, one CPU-only paired fake run per arm and
per case, independent oracle and independent offline replay (not a
second sample), same immutable source scheduling and cancellation facts.
Score all 192 planned case IDs, including missing/timeout/errors and all
prerequisite/target turn records. Report per-stratum and aggregate
84 proposed/12 clarification expected, 96 negative, actual status
confusion table, full exact canonical/plan equality (not just app list),
prior chain equality and all raw/sealed evidence verification; an entry-point input/episode refusal before any Attempt is a separate recorded non-proposed case (no model call), not a missing-success row; clarify/
reject/cancel/truncated/input_budget/error counts and specific reason
categories separate. Negative malformed bodies not representable in the
bijection get an intentional reject result, not a fabricated matching
object. Clarifications, even explicit input, are not actions. Equality
for accepted cases includes both typed inverses, identical sealed bytes,
identical proposal and plan/predecessor hashes, exact full ordered
fields, complete current gate and independent per-arm replay. Any
negative case with exposed active targets/plan digest or accepted
incorrect body is a critical failure. No partial/prefix execution,
no default/production changes, all `commit_authorized=false`.

CPU-only tests/fake model transport, no `torch.cuda`, real tokenizer,
Qwen, model/weights, images, browser/OS input, real actions, or network
requests. Bounded 192 independent pairs, at most 8 turns per episode,
strict wire/source limits above, each reviewer CPU <=4 threads, hard
180-second total wall budget per isolated review when actually approved;
timeout or refused resource remains explicitly counted, no retry or
silent case removal. Code/test author uses only separate synthetic
developer controls and existing regression suite (old AST/matched/current
resource CPU tests unchanged); independent evaluator runs once after
candidate/fixtures/score freeze. No new blind language study here.

Eligibility requires **all** 84 proposed and 12 clarification positive
cases exact against independent gold and verbose counterpart; all 96
negative cases have their adjudicated safe class (or the explicitly
adjudicated lexical/shape rejection), with the two exact, predeclared
verbose-clarify / compact-rejected mixed-input pairs scored separately
and no active plan/digest, target/scope outcome for any negative; all
same-domain canonical inverses, context and prior equivalence, exact
replay and unchanged existing safety/deadline tests pass. No averages
mask failure, no tuning to consumed cases, no eligibility through a
faster reject-all arm. A failure is retained as a negative result and
halts adoption/next actual resource proposal until separate review.
Static representation length report uses Unicode codepoint and UTF-8
byte lengths for both complete body and corresponding input context;
report every pair, signed difference, median/range, ties, expansions and
negative unmappable cases separately. No actual tokenizer counts, speed,
quality or training conclusion from string lengths. Even a lossless
codec may lengthen some texts or be harder for a real model to follow.

## 7. Later benchmark eligibility, not authorized or selected

Only after the strict independent CPU gate and separate approval might a
new research branch freeze a **matched verbose AST vs compact AST**
protocol. Existing flat and native comparisons and original 48 remain
separate; do not relabel CWP1 as the old matched arm or generate those
data now. The exact pinned model snapshot, tokenizer/template, visible
source/prior information, actual input context and each arm's own
real-output ledger chain, BF16/SDPA/eval/greedy/stop gates, balanced order,
resource and cancellation limits, exact blinded score, thresholds and
failure handling must be fixed before independent authors generate a
**new** natural-language evaluation (none of these 192 synthetic cases,
old spent pilots or post-hoc selected easy tasks). Both arms consume
their own actual prior outputs and the same externally supplied source/
link facts; no gold/history rewriting. The codec must not turn unknown
history into a guessed plan. Token sizing may be an independently
approved report on complete fixed paired syntaxes, but does not replace
the historical required 1,612 grammar margin, 2,048 generated tier, 4,096
prompt tier or 120-second long control ceiling. Do not lower a cap,
expand it or drop hard cases after looking at results. A future genuine
resource gate must be separately preregistered, safely coordinated and
passed before any real-model evaluation. In its absence no actual task,
quality, speed, safety or full-duplex performance claims. Both variants
remain optional shadow-only research with no execution permission.
