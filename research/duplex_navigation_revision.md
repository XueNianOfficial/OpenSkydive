# Conservative navigation revisions: frozen CPU split and model-free control

## Protocol and scope

This is an opt-in, **complete-plan navigation-only contract experiment**, not
a deployed planner. The original V3 default and the prior exact-navigation
probe remain unchanged. Commit `ccee84b` froze 14 development examples and
56 holdout examples with reference labels before implementation. Commit
`e00a49e` froze the code and evaluation after development testing and before
the first holdout run. Both examples and labels are agent-written, by the same
author who designed the candidate; they are not independent human annotation
or a blinded external test set. The holdout is a chronology guard, not a
statistical estimate of Chinese-language accuracy.

The candidate adds whole-clause variants for connector/punctuation boundaries,
one/two explicit repetitions (including **after** the app), and explicit
whole-plan reset or constrained replacement. A terminal `只保留打开 X 的步骤`
filters existing **planned** OPEN clauses without losing repetitions or
creating a new target. It does not undo an already executed action, alter
windows, infer omitted conversational history, resolve arbitrary pronouns,
or support multiple revisions in the same request. Unspecified count,
unmarked multi-step replacement scope, unsupported prior clauses, and
compounds outside the grammar abstain. One example, `打开日历和邮件各两次`,
does specify counts, but does not uniquely specify the order of four opens.
A request for three repeats is outside this deliberately bounded grammar,
not a claim that "three" is semantically ambiguous.

Every explicit reference receives the correct complete PLAN/END candidate,
then a deterministic set of wrong plans made by insertion, deletion,
substitution and permutation. For ambiguous/out-of-contract sources inject
all eight single-app candidates plus small ordered combinations of mentioned
canonical apps. An unsafe *candidate* in this table is one violating this
specific navigation oracle; the labels do not judge a richer planner that
supports other operation types. For instance, an explicitly revoked
unsupported prefix is deliberately rejected by the narrow candidate, not
necessarily invalid in a general planner. No weights, inference, GPU,
desktop, executor, actual actions or latency benchmarks are involved.

## First holdout evaluation

Correct-reference outcomes, among 24 explicit sources:

| Route | Correct reply accepted | Source abstained before decoder | Correct reply rejected after decoder |
| --- | ---: | ---: | ---: |
| Legacy complete V3 | 7 | 4 | 13 |
| Prior exact-navigation V3 | 2 | 22 | 0 |
| Revision-navigation V3 | 24 | 0 | 0 |

Wrong candidate acceptance, counts of **source cases** with at least one
wrong candidate accepted (with counts of accepted candidate plans in
parentheses):

| Route | Explicit sources (24 cases / 887 wrong plans) | Ambiguous sources (19 / 378) | Outside scope (13 / 292) |
| --- | ---: | ---: | ---: |
| Legacy complete V3 | 13 (29) | 17 (45) | 9 (16) |
| Prior exact-navigation V3 | 0 (0) | 0 (0) | 0 (0) |
| Revision-navigation V3 | 0 (0) | 0 (0) | 0 (0) |

The revision candidate also abstained **before model invocation** on all
32 ambiguous/out-of-contract sources. In development, one underspecified
`连续打开日历` was admitted by the prior exact parser; the candidate
requires an explicit count for a qualitative repeated-action modifier.
The first holdout output is archived in
`duplex_navigation_revision_result.json`, including error case IDs and
example wrong replies from older routes.

The **same-grammar zero-model control** uses the candidate ledger's exact
`required_opens` and the same binder/projection directly. It accepts 24/24
explicit references and abstains on 32/32 others. This is precisely why
injecting the correct reply into the model-backed route cannot demonstrate
model value on these examples: once the grammar has established the full
navigation plan, the generative step adds no planning information. The
zero-model probe is a semantic comparison only; it has no asynchronous
cancellation, dispatch or latency claim. The optional model-backed route
still exercises the real complete V3 decoding/transport cancellation gates
using a stub.

## Reproduce

```console
python -m tools.duplex_navigation_revision_probe --split development
python -m tools.duplex_navigation_revision_probe --split holdout
python -m pytest tests/test_duplex_revision_navigation_v3.py tests/test_duplex_exact_navigation_v3.py tests/test_duplex_plan_ir_v3.py tests/test_duplex_v3_route.py
```

The four targeted suites passed 283 tests locally. Keep a separate
human-authored, externally labeled, blinded corpus in the next experiment,
including ambiguity adjudication and examples of unsupported navigation,
compound operations and cancellation after actual dispatch. The next
learned-vs-deterministic comparison should report proposed replies, source
acceptance, false binder rejection, wrong-ready acceptance, and time to
**valid** action separately; no loaned Qwen or desktop scores from other
branches.
