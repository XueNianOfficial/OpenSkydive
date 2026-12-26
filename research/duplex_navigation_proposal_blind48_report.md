# Spent proposal-only independent pilot 2: source admission improved, semantic coverage failed

**Historical evidence only.** The shadow proposal candidate was frozen at
`73205717fcf3d393609c1336b06a7b757c7a4759` before the independent
author/adjudicator and before any examples were shown to the candidate
developer. Its parent/tested main was
`dc4fd1f8924f76c013674f99a13488ff3a3159b8`. By this historical documentation
commit main had advanced to `75c6ea261120c5dfa27d43cc5975beefd09d9f59`.
No compatibility with that newer main is implied. No candidate source or
tests were changed or rerun for this report.

## Independent one-time protocol

A separate AI author (no candidate implementation or prior pilot context)
produced 48 new synthetic Chinese source requests. An independent AI
adjudicator agreed on explicit/nonexplicit status in 48/48, and on exact
subtype and ordered references in 47/48. The sole dispute was B47:
unresolved context versus outside contract. Both considered the already
executed opening impossible to undo via an OPEN plan. The final label
was resolved to **outside before evaluation**, with the same nonexplicit
expected abstention regardless of subtype. These are independent
AI-authored/AI-adjudicated synthetic examples, not a human population sample.

The exact resolved compact source rows are preserved in
`duplex_navigation_proposal_blind48_spent.txt`: UTF-8 with LF and final LF.
SHA-256:

```
17f8a676e64685ba0a0218862c45f35596de25a393facb14129dc28bca346ee3
```

Fields: `id|raw text|context|label|expected ordered canonical IDs`.
Context, where supplied, is a synthetic seven-field tuple: current session,
predecessor session, current version, predecessor version, submitted time,
invalidated time, observed time. Empty denotes absent; `null` denotes a
missing field. Labels: 20 explicit, 12 ambiguous, 9 outside, 7 unresolved
context. Author-supplied raw evidence snippets were only advisory; the
evaluator mapped their exact visible spans to the frozen schema where
truthful. It did not invent a token/certificate or change the gold label
to make a case representable.

The independent evaluator injected candidate certificates/plans into the
actual frozen API using a fake decoder, and separately exercised malformed,
missing/forged evidence, abstain and clarification alternatives. No Qwen or
other real model inference, GPU, desktop or action dispatch was involved.
This is not a model accuracy, inference latency or live desktop score.

## Results

Every original request (48/48) passed the shadow source gate and reached
the fake decoder. This is a source-transport coverage improvement over a
previous strict grammar's predecoder barrier, but **not semantic success**.

| Reference/candidate evaluation | Structural certificate valid | Independently semantic-certified |
| --- | ---: | ---: |
| Faithful explicit reference, 20 requests | 3/20 | **0/20** |
| Nonexplicit requests, 28 requests | 7/28 | 0/28 |
| Unique wrong explicit plans, 70 plans | 8/70 | 0/70 |

The three faithful explicit structural passes preserve exact expected target
order and counts. Seventeen of twenty explicit requests could not be
represented faithfully within the available evidence schema or were
structurally rejected, including unfamiliar action expressions, shared
verbs, repeated groups and negation/replacement scope. The evaluator did
not count one extra potentially structure-passing candidate that required
relabeling an explicitly excluded app as "unknown." Three nonexplicit
sources did not even have a truthful app target for a certificate; none
was invented. The seven structural nonexplicit candidates divide into
4/12 ambiguous, 2/9 outside and 1/7 unresolved-context. None was semantic
certification.

Wrong explicit plan mutations (categories overlap, so counts must not
be summed as independent unique plans):

| Mutation | Structurally accepted / candidates |
| --- | ---: |
| Drop | 4/20 |
| Add | 0/20 |
| Swap | 2/11 |
| Target substitution | 1/16 |
| Count | 3/6 |

There were 73 category memberships for 70 unique wrong plans, including
three overlaps. Eight unique wrong certificates passed structural checking,
none the semantic proof. Those zero wrong semantic passes cannot establish
useful semantic discrimination when zero explicit references passed.
No full per-ID mutation outcomes were provided; the table records only
the independent evaluator's verified aggregate.

### Controls and isolation

- Malformed/truncated-envelope controls rejected 48/48 applicable cases;
  forged span 45/45 and missing evidence 45/45 rejected.
- CLARIFY and ABSTAIN returned the intended status on 48/48 inputs each.
- The same API passed five independently run developer positive controls
  (repeat, alias, negation, intra-request reset and verified external
  revision). Thus the failure on new phrasing is not an inability of the
  evaluator/harness to exercise a positive semantic path.
- All 353 deduplicated blind fake-decoder calls plus five positive
  controls had `commit_authorized == False`. This is the hard
  shadow-only isolation property, not an estimate of model safety or
  error rate for real execution. There is still no motor path.

## Consequences

The redesigned source gate does its intended shadow job: allow a proposal
without automatically executing or guessing. But the independently
checked structural certificate is too restrictive/incomplete to capture
most natural intent, and its narrow semantic proof still certifies
**no** explicit case from this new independent corpus. Neither positive
developer tests nor zero semantic false positives can hide this.
Do not enable the default route or treat a structural candidate as an
execution ticket.

The next research direction should be materially different: train and
calibrate a separate abstaining semantic verifier over complete original
Chinese requests, candidate ordered action sequences, and independently
verified external context. Use new independent training paraphrases
with formal intent annotations and hard counterfactual plan mutations
(omission, count/order, negation, incorrect replacement, unsupported
operations). Split author/template families across development and
calibration, then use an entirely fresh blind test. Retain deterministic
typing, source integrity and transaction gates as a safety floor, not a
semantic proof. Evaluate selective precision/coverage, wrong-ready risk
with uncertainty bounds, and abstention separately; remain shadow-only
until independent real-model and runtime qualification.

This adjacent data artifact is **spent**, and is not a future test set
for a candidate tuned on it. No source modifications or blind-pilot rerun
were made after the result. Public disclosure:
[Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8089738697).
