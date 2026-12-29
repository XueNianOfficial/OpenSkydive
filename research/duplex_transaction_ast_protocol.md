# Shadow compositional transaction AST — preregistered CPU compiler

Actual starting main `5c06cd8570fce2c2caffc635313a1e23c53962e6`.
New opt-in pure CPU research, separate from the historical generic NLI
failure, V3 flat slot ledger and proposal audit. The earlier V3 lexer
constructs a target/slot ledger before requesting symbolic completion;
the proposal audit verifies flat claims and lexical provenance. This
contract instead represents a compositional **model-proposed** semantic
tree, nested repetition and exact occurrence-scoped transaction edits.
It does not infer user intent from regexes or certify that a model's
proposal reflects natural language. Source spans only prove literal
reference equality; they never establish authorization or entailment.
No Qwen execution, training, vision, desktop, default integration,
arbitrary code, external action, or new language data in this phase.

## Transport, trusted caller and immutable result

Strict complete JSON object only, schema
`openskydive.transaction-ast.shadow.v1`; duplicate keys, nonfinite
constants, unknown keys and noncanonical app IDs are rejected. Input
source is exact unmodified nonblank Unicode, <=512 characters, and
complete JSON <=16,384 characters. Trusted caller supplies
RequestIdentity(caller_id, session_id, positive integer epoch,
SHA-256 exact UTF-8 source). Proposal echoes these four fields under
`identity`; they are not independently trusted because the model
echoes them. A caller-supplied CurrentStamp (identity, cancelled)
is checked at entry and again immediately before returning a proposed
plan; changed epoch/session/caller/digest, cancellation or unavailable
stamp gives cancelled, no plan. Boolean-as-integer is invalid.

Exact envelope:

```text
{schema, identity:{caller_id,session_id,epoch,source_sha256},
 status:"proposal"|"clarify", program: Program|null, unresolved:[Reason]}
Reason = {reason:<bounded enum>,span:Span}
Span = {start:int,end:int,text:str}, exact half-open unmodified-source slice.
```

A clarify status has null program and nonempty reasons. Proposal has a
program and an empty unresolved array. An Unresolved tree node or
unmet scope/history/constraint also yields clarify with **no partial
compiled plan**, regardless of other valid subtrees. Invalid shape,
transport, source reference, bounds, node IDs or app is rejected.
Complete structurally compiled output may be labelled proposed;
it is not semantic approval. All including proposed return
`commit_authorized == False`, and there is no execution method.

## AST and stable scope

Canonical app IDs fixed to the project's eight workbench OPEN targets:
notepad, notes, calc, settings, files, calendar, mail, terminal.
No write/click/OS command/other action, no loop evaluation or code,
no graph references to execute or re-enter a node. Nodes are strict
trees with unique current-origin ID (ASCII letter then 0..31 ASCII
letters/digits/_/-), maximum total 32 current nodes across base and
replacement definitions, depth <=6. Seq has 1..8 items; Repeat has
2..8 integral rounds. Maximum expanded OPEN occurrences **8** at
any intermediate or final stage. Zero actions are out of this positive
OPEN contract and require clarification. Each node has exact source
Span; wrappers may point at the full source but no span grants semantic
proof. Node keys:

```text
Open = {kind:"open",id,span,app}
Seq = {kind:"seq",id,span,items:[Node...]}
Repeat = {kind:"repeat",id,span,rounds,body:Node}
Unresolved = {kind:"unresolved",id,span,reason}
Ref = {origin_epoch:int,node_id:str,rounds:[{repeat_id:str,round:int}...]}
```

A Ref uniquely identifies a scope occurrence by origin epoch, node ID,
and ordered ancestor-repeat IDs/round numbers (1-based). A Repeat
node's own scope contains all its rounds; its body under one appended
round path is exactly one group occurrence; each Open under its path
is a distinct leaf even if app target is identical. Nested Repeat
paths retain outer and inner round indices. A Seq/root scope binds
its full ordered leaves. Deterministic compiler expands trees to
immutable ordered Open occurrences with stable Ref, app, original
source digest and Span; all valid nonempty contiguous node scopes
are indexed. Source digest includes the exact current request text,
not semantic meaning. Revisions preserve retained occurrence identity
rather than deduplicating app names or renumbering by flattened position.

## Program variants, edits and explicit constraints

```text
Program = {kind:"new",tree:Node,constraints:[Constraint...]}
        | {kind:"revise",base:Base,edits:[Edit...],constraints:[Constraint...]}
Base = {kind:"local",tree:Node}
     | {kind:"predecessor",plan_sha256:<trusted prior plan digest>}
Edit = {op:"drop",scope:Ref,span}
     | {op:"replace"|"insert_after",scope:Ref,tree:Node,span}
     | {op:"retain_only",scopes:[Ref...],span}
Constraint = {kind:"before",first:Ref,second:Ref,span}
           | {kind:"exclude",scope:Ref|null,apps:[app...],span}
           | {kind:"defer",scope:Ref,until:{kind:"occurrence",ref:Ref},span}
           | {kind:"defer",scope:Ref,until:{kind:"external",span:Span},span}
```

At most eight nonempty ordered edits, at most eight constraints.
Drop/replace operates on an exact currently active contiguous scope;
retain_only uses nonempty distinct mutually disjoint scopes and keeps
original sequence order; insert_after inserts immediately after the
specified active scope. Model cannot refer to a planned future scope
before it exists. Repeated patch target (including different scope IDs with identical active members) or overlapping retain scopes
are invalid. Removal invalidates any old scope containing a removed
member (including an ancestor with other retained leaves); insertion
does not silently add descendants to an old scope. Old scope with
noncontiguous retained members is no longer active. A later reference
to unavailable/revoked/fragmented scope clarifies; do not retarget
by app name, substring, order guess or remaining partial group.
Replacement subtree uses new current-epoch IDs; retained leaves
keep origin epoch and repeat path. Duplicate node IDs across any new
definitions reject; no arbitrary graph cycles/re-entry through IDs.

Before requires all first-scope leaves strictly earlier than all
second-scope leaves; no overlap or automatic reorder. Exclude scope
null checks the complete final plan; otherwise exact active scope.
Any forbidden target in scope clarifies (not silently remove). Defer
until a single earlier explicit occurrence preserves an advisory
completion dependency; it is not actual receipt or permission.
Unknown external condition/time/visual state clarifies, no scheduling
or placeholder action. A contradicted, missing or ambiguous
constraint returns no partial plan. Inherited predecessor constraints
are preserved/rechecked; replacing their referenced scope is not
silently allowed to drop them and may require clarification.

## Trusted cross-version history, never model-created

A supplied TrustedPredecessor marks a caller-linked revision; the
proposal cannot escape its receipt gate by selecting a new or local-only
base. Independently unrelated new requests omit that link; raw-text
recognition of an omitted link is outside the structural compiler.
Only a caller-provided independent TrustedPredecessor may supply a
prior plan for predecessor base. It contains complete immutable
CompiledPlan, expected plan digest, submitted/invalidated/observed
strict monotonic synthetic times, and exact per-occurrence receipt
records. Current and predecessor owner/session equal and predecessor
epoch positive immediately preceding current. Request and prior plan
digests/identity and model's base digest must match. The predecessor
plan has complete 1..8 unique occurrence IDs, validated app, nonempty
contiguous indexed scopes including each exact leaf, and immutable
constraints/provenance. Every active old occurrence has exactly one
trusted receipt bound to its occurrence, caller/session/epoch and
entire plan digest, with state **pending** (not dispatched). Missing,
duplicate, mismatched, incomplete, already dispatched, observed effect,
cancelled or unknown receipt clarifies the entire patch; compiler never
undoes/replays an observed effect or reconstructs missing old plans.
Metadata is assumed supplied by the trusted caller; actual receipt
authentication and synchronization are outside this CPU experiment.
No direct action commands or execute interface exist.

## CPU engineering gate before any independent Qwen language work

Implement optional module only; no mutation of legacy/slot/runtime/
default behavior. Test via independent reference expectations, not
production compiler used to generate its own target. Predeclare at
least 200 valid property cases (bounded random tree with separately
computed flattened tuple, including nested/local/repeated groups and
same-app identities), plus independently specified manual local and
external revision/constraint examples. At least 100 malformed/stale/
ambiguous mutations with expected rejected/clarify/cancelled and no
plan. Include exact spans, cancellation/new epoch at both boundaries,
old complete/digest/receipt mismatch, dispatched/observed/unknown,
invalid types/duplicate IDs, cycles via forbidden references,
empty/repeated edits, expansion/depth/node bounds, contradiction and
repeat stable scope, equivalent Seq grouping and order/multiplicity
metamorphic controls. Require 100% legal reference agreement and
100% invalid/no-partial blocked. Unit tests run stdlib + pytest,
CPU <=4, no GPU/Qwen/real app or old/new independent evaluation data.

Only if compiler meets gate and independent reviewer confirms scope/
history invariants, propose a **separately approved** matched actual
language generation experiment with existing Qwen. Decoder may
propose AST but compiler still cannot certify natural-language truth.
Compare existing ledger-first/flat completion and existing lexical
proposal audit, oracle AST injection/compiler and generated AST separately.
Future independent natural corpus newly authored after runner/prompt/model
freeze; do not reuse spent 48/D/120. Queue/expiry/cancel/service-time
and actual actions distinct. No semantic or <30 ms performance claim
from this CPU compiler.


## Post-review structural history hardening

The original CPU tests subsequently exposed three independent-review
old-plan scope/source-provenance contradictions, reproduced red before
the fix. See [history review](duplex_transaction_ast_history_review.md)
for original and amended structural results. Trusted old scope members
must share origin epoch and the exact scope repeat-path prefix; active
occurrences of one origin epoch agree on source digest, with current
origin tied to the prior identity's source hash. Current-version edit
origin/inserted epochs and constraints referencing current-epoch scopes
are checked; inherited constraints may retain older provenance. This
is structural consistency only, not an authentication/signature or
proof of arbitrary same-round Seq ancestry from a flat scope map.


## Second review: fixed-node definitions and tree scope shape

A repeat unfolds one tree node definition, not separate unrelated
nodes per iteration. Old active leaf references sharing origin
epoch and node ID must have the same app, Span, source hash and
ancestor-repeat identifier sequence; round indices may differ.
Scope references for the same node must likewise agree on ancestor
repeat IDs. When the node is an active leaf it cannot be an
alternate container in another round. Old active scope member
sets must be laminar (nested, equal or disjoint), with equal
aliases for distinct node IDs allowed. See the second history review
for five red-to-green independent fixture cases and legitimate
nested/retained/alias controls. These constraints remain necessary
but not sufficient for authentic history; canonical AST replay in
an internal authenticated ledger or explicit refusal of untrusted
external history is required in any future integration.
