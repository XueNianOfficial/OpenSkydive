# Shadow transaction AST compiler — CPU structural gate passed

Pre-registration `4615901ae6f886de8601320e35e837219143940b`; tested and
checked main `5c06cd8570fce2c2caffc635313a1e23c53962e6`. Implemented
only the optional `openskydive/duplex/transaction_ast.py` compiler and
its independent property/adversarial tests. No existing V3 slot
compiler, runtime, action gate, default behavior, model weights or
other module was changed. No previous independent corpus or new
language evaluation was read/generated; no Qwen, training, GPU,
desktop input or real effect.

The contract treats a typed model proposal as a bounded calculation,
not semantic truth. An Open tree, Seq and Repeat carry exact
source-reference spans; scope Ref combines origin epoch, unique node
ID and every ancestor repeat round. Thus two repeated OPEN targets
are distinct even when app strings coincide. Deterministic edits
refer to whole groups, specific rounds or leaf occurrences. Removing
part of a scope invalidates its old ancestor scope; inserting
within may fragment it. No app-name retargeting, renumbering,
implicit re-entry or arbitrary code. Before/exclude/defer constraints
are checked, not silently used to reorder or dispatch. An external
defer requires clarification. Unresolved anywhere returns **no**
partial compiled plan.

Current caller identity/source digest is matched against trusted
current stamp at entry and again before return. Caller-linked
predecessor revisions cannot evade receipt checks by choosing a
fresh/local-only base. The compiler requires a supplied complete
old plan, its exact digest, same caller/session/adjacent epoch,
strict ordered clocks, and exactly one matching pending receipt per
old occurrence. A single dispatched, effect-observed, cancelled or
unknown receipt, missing or malformed history, or stale current
stamp blocks the whole proposed edit; no undo, replay or claim of
already observed effects. Scope aliases with identical active
members cannot be repeatedly patched. These protections check
trusted synthetic structure; authenticating real callers, old
ledger provenance and actual receipts is the future caller's job.

## CPU test results

The fixed-seed valid-tree factory builds an AST and separately
computes an expected ordered app list with direct list concatenation
and repetition, without invoking the production compiler to compute
expected output. Manually constructed predecessor records and
expected local/external traces are independent of the compiler
algorithm; digest checks identify the supplied fixture rather than
generate expected language behavior. The fixture source strings are
opaque structural placeholders, not natural intent cases.

| Test group | Actual result |
| --- | --- |
| Independent random bounded AST / direct reference, deterministic repeat compile | 240/240 exact; rerun same digest |
| Equivalent Seq regroup metamorphic sources | 64/64 same sequence and stable leaf identities (128 compiled variants) |
| Random exact-occurrence / group patch with independent list edit | 61/61 in-bound exact; 3/3 over-bound blocked |
| Nested simultaneous outer/inner repetition and leaf patch, local whole-group/round/single-occurrence, retention/insertion and manual trusted predecessor | All specified manual expectations passed |
| Generated malformed envelope/node/value/graph-ref mutations | 168/168 blocked without plan |
| Nonpending receipt at each of six positions, 4 effect statuses | 24/24 blocked without plan |
| Further missing/duplicate/identity/digest/clock/plan/scope invalid histories; stale current stamp at either boundary; depth/nodes/expansion, duplicate JSON/nonfinite, unknown scopes, unresolved, constraints, repeated patch aliases, caller-link bypass | All passed, no partial plan |

New test file: 21 pytest tests including the above deterministic
multi-case loops. Existing pure V3 plan IR, prefix preparation and
commit-gate suites: 131 regression tests. Combined **152/152 passed**
in 0.33 s pytest test time, not a production latency benchmark.
Optional module import/AST check confirmed neither Torch nor
Transformers imported. No real generation or old blind dataset
loader participated.

The structural CPU gate (>=200 valid reference agreement and >=100
malformed/stale blocked) passed. This supports only the bounded
deterministic compiler on these formal inputs. It is not evidence
that user-language proposals will be accurate or that a typed
program, matching source span, pending synthetic ledger or compiled
sequence authorizes a real action. All outputs have
`commit_authorized == False`, no action or scheduling interface.
A caller misidentifying a semantic revision as unrelated, supplying
untrustworthy history, or receiving a valid but wrong model AST
remains outside this compiler proof; trust of the actual transaction
boundary and independent semantic validation are required.
Cancellation can still occur after return; a future real commit
path must perform its own current-state checks.

## Next gate (not run)

An independent reviewer should challenge stable scope/occurrence
identity, group/revision semantics, history digest and complete
receipt coverage, malformed input handling, and compare the exact
test/reference design. Only after review, separately schedule a
frozen actual-Qwen proposal experiment against existing flat,
ledger-first and claim-certificate routes on fresh independent
language sources. No new prompt/candidate calibration, decoding
or corpus generation is part of this CPU result. Compiler oracle
agreement, actual language interpretation, queue/cancellation and
real action performance must be reported separately.


**Subsequent independent review:** the original 929a485 CPU outcome
above remains as measured, but additional reviewer-supplied synthetic
prior-plan cases exposed wrong scope membership and source-provenance
acceptance. See [review and hardening](duplex_transaction_ast_history_review.md)
for the three reproduced red cases and amended CPU test results.
