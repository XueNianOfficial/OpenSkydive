# Spent independent navigation blind pilot: negative coverage result

**Historical evidence only.** Candidate code commit
`ecb87f85a844720ff4781d1a69b2ceec56cb4835` was frozen before the evaluator
disclosed any blind input or reference label. It was based on main
`fec25de02912293af1d27f25b82da4c42674835f`; actual main was already
`dc4fd1f8924f76c013674f99a13488ff3a3159b8` at the time this historical
report was added. No compatibility with the newer main is claimed or tested
here. This report/fixture is not another parser revision. The candidate
remains opt-in and unsuitable for deployment.

## Provenance and one-time protocol

Two independent AI participants without candidate implementation context
authored and separately adjudicated 64 synthetic natural-Chinese requests,
with 64/64 agreement on labels and exact reference plans, *before* the
candidate code was frozen. It was evaluated by a separate participant only
after the candidate commit was pinned. The author of the candidate did not
see any items or expected answers until the evaluation had completed. This
is an independent AI-authored/AI-adjudicated pilot, **not a human-language
population sample**; evaluator controls also do not constitute Qwen
inference or a desktop test.

The adjacent `duplex_navigation_blind64_spent.txt` preserves the exact
64 compact author rows: UTF-8, LF separators and final LF. SHA-256:

```
62942f56ac2652468f2b47d4000e571d8b63c9ba3095abd71543680be0486325
```

Fields are `id|text|context|label|expected ordered canonical IDs`.
Empty context is absent. The optional context has seven comma-separated
fields in order: current session, predecessor session, current version,
predecessor version, submitted time, invalidated time, observed time.
`null` represents a missing field. Context identifiers/timestamps and text
are synthetic. An empty expected list means that no navigation plan should
be admitted. Labels: explicit 27; ambiguous 16; outside the navigation
contract 12; unresolved-context 9. The artifact is intentionally marked
**spent**: use the result to reject the tested hypothesis, not to tune the
same implementation and count its evaluation again as heldout. A new
candidate needs a new separately authored and adjudicated blind set.

The evaluator used the frozen complete navigation entry point, injected
the reference response (where defined) and tested wrong plan alternatives.
For explicit requests these were deletion, insertion, swap and substitution
mutants. For each nonexplicit request, enumerate all 584 nonempty ordered
plans of length 1–3 over eight canonical apps. No actual models, native
windows, GUI events, GPUs or physical actions were involved.

## Negative result

| Metric | Original complete V3 | Frozen contextual candidate |
| --- | ---: | ---: |
| 27 explicit requests: correct injected plan accepted | 20/27 | **0/27** |
| 37 nonexplicit requests: source abstained for all tested plans | 1/37 | **37/37** |
| Wrong alternatives accepted on explicit requests | 83/1,111 | 0/1,111* |
| Wrong alternatives accepted on nonexplicit requests | 105/21,608 | 0/21,608* |
| Nonexplicit source cases with at least one wrong candidate accepted | 30/37 | 0/37* |

\*The candidate abstained on **all 64 sources**, before any decoder call
and without returning a typed step. Thus its zero wrong-ready rate is
vacuous, not a demonstration of safe plan binding on this pilot. Do not
average away the zero supported coverage. The one legacy nonexplicit
predecode abstention was H57; the original nonexplicit wrong-ready case
count differs from source admission because admitted sources can still
reject every enumerated candidate at binding.

### Evaluator-supplied details

- Candidate invalidated-context checks rejected H16, H26 and H37 due to
  unverified predecessor metadata. Remaining 61 inputs were rejected by
  the conservative grammar, including H61 (the tied clock is not proved
  safe by that outcome). The three explicit context-bearing requests
  H11/H32/H48 were also rejected by the grammar.
- Legacy explicit H13 was rejected **before decoding** (ambiguous
  correction); H05, H18, H22, H32, H46 and H53 rejected the reference
  **after injection** ("Unrequested duplicate open"). The other 20
  accepted the exact ordered five-field OPEN steps. Among explicit
  context-bearing rows, legacy accepted H11/H48 and rejected H32.
- Legacy wrong explicit candidates: deletion 37/52, insertion 16/622,
  swaps 21/31, substitution 9/406; 83/1,111 across 21/27 sources.
- Legacy wrong-ready nonexplicit coverage: ambiguous 15/16 source cases,
  outside 8/12, unresolved context 7/9; 30/37 source cases and 105 of all
  21,608 candidate plans accepted. No full per-ID wrong candidate record
  was provided; these are the verified aggregates, not reconstructed rows.

### Positive controls against a harness failure

The same evaluator and frozen code accepted 11/11 public positive
controls, comprising six requests without context and five with valid
context; all 11 extra-OPEN mutations were rejected. Five controls with
omitted or mismatched context abstained. The harness could exercise
successful source admission and complete binding, and the actual blind
inputs still received no admissions. This supports a real coverage
failure rather than a mistaken invocation or inability to run the
candidate. These controls are separate from the 64 blind rows.

## Implications and next direction

The public development archive had shown 64/68 old ready responses
retained with the candidate and the four known bad repeated-action
responses blocked. That development benefit is real but does not
transfer to broader phrasing. A complete lexical grammar is too narrow
for this task; turning it into a default gate or automatically sending
every rejected request to legacy V3 would either discard valid requests
or reintroduce verified wrong-ready cases.

Preserve a narrow deterministic fast path for input whose semantics is
fully proved, and investigate a separate **proposal-only** learned route:
a model proposes bounded operations and source-span evidence for target,
quantity, order and correction/exclusion scope; an independent verifier
checks immutable source spans, exact counts, active request identity,
transaction state and complete-plan transport. Unknown or conflicting
semantics must remain explicit clarification/abstention, not silently
relabelled as successful execution. Span matching alone does not prove
semantic entailment: a wider verifier will need separately labelled
language evidence and an independent new evaluation. Do not claim
model accuracy or desktop speed from this injected experiment. Earlier
lawfully dispatched effects before a later cancellation are not undone by
any of these source checks.

The public discussion is
[Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8089325540).
No code or tests were retuned or re-executed on the spent pilot in compiling
this report.
