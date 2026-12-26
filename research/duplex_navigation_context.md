# Contextual navigation contract: main-derived compatibility experiment

This is the third **opt-in** navigation-only source/transport experiment,
derived from main `fec25de`. The four prior research commits were selectively
ported; the earlier published branch and both opt-in routes are retained. The
ordinary V3 route still uses `build_slot_ledger`. No runtime mode, executor,
visual action or motor interface calls the new entry point.

## New source contract

- Review only a small exact workbench alias list for the common mail/calendar/
  files launchers. No substring rewriting, open-path inference or generic
  "document/file/option" aliasing. Explicitly sequenced, count-free "看" on a
  canonical shared launcher is treated as a navigation transition only.
  Standalone or content-inspection "看" remains out of contract.
- A negative constraint is supported only as a leading, whole-clause
  prohibition on opening one known launcher. It is not a requested action.
  It survives later intra-request corrections; any contradictory positive
  target abstains. Mid-sequence negations, unparsed prefixes, state-dependent
  permissions and arbitrary side effects remain outside the grammar.
- An explicit leading replacement marker on a new request is admitted only
  with caller-provided `NavigationRevisionContext` **and independent current
  request identity**. Session IDs must match, versions must be consecutive,
  and the predecessor must have been invalidated after this request's
  submission and by the recorded observation at decoding. The caller must
  obtain these fields from its real monotonic cancellation/version boundary;
  they are not model-derived beliefs or free-text authorization. Mismatched,
  missing, nonfinite, cross-session or stale identity cannot authorize the
  replacement. Cancellation still passes through V3 complete-transport gates.
  The metadata supplies no permission to reverse any previously executed
  action. The experiment cannot prevent an old action lawfully dispatched
  before a later correction arrived, nor restore its side effects.

The earlier exact and revision grammars remain separate entry points with
unchanged restrictions. Their complete frozen 56-example report, including
all error rows, was reproduced exactly on the main-derived port, then again
with the shared parser refactor.

## Public recorded-reply compatibility

Use the archived complete arm of the public
`research/paired/protocol01.jsonl.gz` (original public commit `2acd281`).
Replay the existing generator response from the archive without a model.
For the replacement-context condition, derive current version, predecessor,
invalidation and decoder-start observation from the public same-run request
and decoding journal. Do not inject context if the predecessor record is
missing. The old V3 result must match all recorded fields (status, reason,
raw, token count, typed steps) before comparing the candidate. Exclude the
eight archived cancelled bindings from the static reply comparison, even
though some other versions later cancelled after a ready result.

| Route applied to archived complete response | Old ready still ready | Old ready now source-abstain | Old ready now invalid | Old model-free abstain sources newly admitted |
| --- | ---: | ---: | ---: | ---: |
| Legacy V3 replay | 68 | 0 | 0 | 0 |
| Previous revision grammar | 44 | 20 | 4 | 4 |
| Contextual grammar, no predecessor context | 56 | 8 | 4 | 4 |
| Contextual grammar, verified predecessor context | 64 | 0 | 4 | 4 |

The removed 12 false abstentions are #202 (leading exclusion), #207
(explicit shared aliases) and #208 (sequenced look) × 4. The remaining eight
need valid context: #212/v2 and #214/v2 × 4. The only old-ready replies now
rejected with verified context are #204's genuinely short ED responses.
This checks compatibility with data used for development; it is not heldout
generalization. Four #205 abstentions had **no archived Qwen reply**; only
source admission is measured there. No repaired actual response or newly
successful desktop trial can be claimed. The unchanged original V3 already
handles #206, so its earlier successes are not attributable to this extension.

## Reproduce

```console
python -m tools.duplex_navigation_context_probe
python -m pytest tests/test_duplex_contextual_navigation_v3.py tests/test_duplex_revision_navigation_v3.py tests/test_duplex_exact_navigation_v3.py tests/test_duplex_plan_ir_v3.py tests/test_duplex_v3_route.py tests/test_paired_protocol.py
```

The six targeted suites passed 364 CPU tests before independent evaluation.
The model-free/recorded-response counts are not actual Qwen accuracy,
execution success, or first-action latency. The next independent AI-authored
and separately adjudicated pilot must remain disjoint from rule development;
its labels should not be used to tune the same reported test set. Further
human-authored and runtime admission tests are still needed before considering
any default or deployment change.
