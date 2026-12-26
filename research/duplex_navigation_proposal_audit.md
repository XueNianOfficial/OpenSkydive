# Navigation proposal audit: falsifiable shadow route

Research base: main `dc4fd1f8924f76c013674f99a13488ff3a3159b8`.
This is a new independent branch, not a merge or extension of the earlier
strict-grammar candidate's implementation or spent blind fixture. No
runtime, executor, default planner or control code was modified. The old
64-item independent pilot is deliberately **not** used to develop or score
this experiment.

## What changes in the experimental design

Bounded, valid source text can now enter a model **proposal** stage even
when an exact narrow source proof is not available. It is no longer
necessary to classify the language with a complete lexical grammar before
seeing a proposed plan. This does not authorize execution.

1. **Source admission:** bounded UTF-8 text and current request identity.
   An independently constructed evidence inventory records exact Python
   code-point spans for known workbench app names/aliases, verbs, recognized
   quantities, order and negation/revision markers. Unknown residual words
   are retained in the original source; they are not discarded or treated
   as proof. Encoded user source is data, not protocol instructions. This
   reduces accidental format confusion, not a guarantee of injection-safe
   generative behavior.
2. **Structural proposal:** accept only a complete PROPOSAL/END wire
   envelope with exact JSON keys, source digest and current epoch. The
   model proposes claim dispositions (active open, excluded, revoked,
   unresolved), a bounded sequence of typed OPEN-only proposals, exact
   evidence spans, occurrence counts and a revision marker/context. Every
   independently recognized evidence span must be accounted for; forged,
   missing, duplicate, wrong-kind or unbound spans and over/under-counted
   steps are rejected. A model cannot create predecessor authorization or
   a synthetic app target. The external-context proof comes from the caller's
   actual same-session immediate-predecessor invalidation/observed chronology;
   equal invalidation/observation timestamps do not establish a strict
   prior observation. Epoch and cancellation are checked before and after
   generation and before returning a certificate.
3. **Narrow independent semantic certificate:** verify the full source
   extent against a separate token-state proof of simple, ordered, explicit
   launcher actions, counts, leading exclusions and overt whole local
   resets or external replacement. A structural candidate can correctly
   cite tokens but attach a count or order to the wrong app, leave only
   unknown residual meaning, or fail to prove the scope of a correction.
   Such a certificate is audit-only with clarification, not certified.
   This proof remains deliberately narrow; lexical matching does not prove
   the entailment of arbitrary natural-language expressions. A future broad
   semantic verifier will need additional independent supervision and
   admission studies.

The output uses separate `source_admitted`, `structural_valid` and
`semantically_certified` booleans. **`commit_authorized` is always false**,
including in `certified_shadow` status. The certificate exposes proposed
OPEN objects for research inspection, not executable `PlanStep`s or a
runtime-compatible `steps` result. No fallback sends rejected text to
permissive legacy V3 for dispatch. Complete transport/epoch checking is
used as a deterministic baseline rather than a claim of semantic safety.
No earlier action already lawfully dispatched can be undone by a new
certificate or cancellation signal.

## Entry point and wire format

```python
from openskydive.duplex.navigation_proposal_audit import audit_navigation_proposal
result = audit_navigation_proposal(
    fake_model, request_text, session="synthetic-run", epoch=4,
    current_epoch=lambda: 4, cancelled=lambda: False,
)
assert not result.commit_authorized
```

An external revision also requires `RevisionContext` with current and
predecessor session/epoch, submission time, predecessor invalidation
time and observation time in one monotonic clock. The model sees only a
validated predecessor epoch (or null), not authoritative context it can
invent. The default shadow token budget is 1024; this is not a latency
optimization or an actual model-token measurement.

Illustrative developer request `启动设置两次`: `[0,2)` is the verb,
`[2,4)` is the canonical app, `[4,6)` is the explicit repeat. The prompt
supplies source digest, epoch, and exact inventory spans (never silently
normalizing Unicode). The following JSON body is the shape of a proposal;
the digest placeholder informs protocol documentation only and must be
the exact supplied value at runtime.

```json
{
  "epoch": 4,
  "source_sha256": "<exact supplied SHA-256>",
  "revision": {"kind": "none", "marker": null, "predecessor_epoch": null},
  "claims": [{
    "id": "C1", "disposition": "open", "target": "settings",
    "app": {"start": 2, "end": 4, "text": "设置"},
    "verb": {"start": 0, "end": 2, "text": "启动"},
    "count": 2, "quantity": {"start": 4, "end": 6, "text": "两次"},
    "order": [], "scope": null
  }],
  "steps": [
    {"op": "open", "target": "settings", "claim": "C1", "occurrence": 1},
    {"op": "open", "target": "settings", "claim": "C1", "occurrence": 2}
  ]
}
```

The full envelope is `PROPOSAL\n<JSON>\nEND`; alternatives are
`CLARIFY\nEND` and `ABSTAIN\nEND`. No prefix callback is used. The test
reply is injected, not generated by a real Qwen model.

## Development checks

48 new CPU tests passed, including:

- valid complete proposals, exact source-data serialization, known aliases
  and bounded repeated actions;
- forged span text/coordinates, mismatched source hash/epoch, duplicate
  claim/evidence fields, omitted app/quantity/order evidence, extra or
  repeated OPENs, non-OPEN action, malformed/duplicate-key/truncated JSON;
- **structure-valid but not semantic-certified** cross-app quantity
  borrowing, interleaved repeated actions, wrong order, partial revocation,
  forbidden-target contradiction, unknown language, ambiguous alias, and
  instruction-like text embedded in the source;
- exact local reset, verified external revision, mismatched/missing/stale or
  tied-clock context, stale request and source/evidence bounds.

The six targeted suites (new audit, main's V3 IR/route, commit gate, passive
preparation, paired protocol) passed 212 CPU tests. No Qwen, GPU, real
desktop, GUI inputs, native action or timing trial was run. The developer
fixtures exercise controlled properties, not population-level coverage.

```console
python -m pytest tests/test_duplex_navigation_proposal_audit.py tests/test_duplex_plan_ir_v3.py tests/test_duplex_v3_route.py tests/test_duplex_plan_commit_gate.py tests/test_duplex_plan_prep_v3.py tests/test_paired_protocol.py
```

## Independent next evaluation

Freeze this candidate before handing it new independently authored examples
or annotations. Ask independent writers/adjudicators to record natural
Chinese source, exact semantic label and ordered repeats, plus original
source character spans supporting targets, counts, order, exclusions and
revisions where available. Do not write cases to the test grammar. A
semantically explicit request whose proof cannot be represented in the
bounded evidence vocabulary is a **coverage failure**, not an ambiguous
label. An independent evaluator can inject oracle certificates (or record
that the language cannot be represented by this protocol), build tampered
alternatives, and report source admission, structural validity, independent
semantic certification and actual commit authorization separately.
Unsupported/underspecified requests and explicit contexts should be held
apart. Any real Qwen evaluation would be a separate shadow-only study with
the model's actual proposal raw output and no action dispatch. Do not claim
lower latency or better real execution from this experiment.
