# Exact navigation ledger: CPU contract experiment

This opt-in, navigation-only experiment addresses count scope, not model
training. Based on the published stage-15 checkpoint `9d5f707`. It is not
wired to a default or experimental runtime mode. Existing symbolic and
complete V3 entry points keep the original ledger. The new callable is
`decode_exact_navigation_v3` in `openskydive.duplex.v3_language_route`.

## What was reproduced

The original repeat-allowance pattern examines a neighbourhood around each
app mention; required opens are derived separately from the text before the
mention. For `打开日历两次，然后打开邮件`, the first app loses one occurrence.
For `连续打开两次日历，然后打开邮件`, the second app can borrow the modifier.
A direct global reset such as `刚才的计划作废` already masks earlier apps in
the original V3 ledger; do not attribute the legacy planner's failures to
this path.

The new grammar consumes *whole* navigation clauses over eight canonical app
names and explicit 1/2 counts. It binds the complete ordered multiset through
the existing V3 transport, cancellation checks and binder. It doesn't repair
decoder output or emit any operations on failure. A standalone global reset
or `算了，改成…` accepts one fully specified replacement; unsupported/ambiguous
clauses abstain before calling the decoder, including unsupported clauses
in a revoked prefix. No fallback to a more permissive route is implied.

## Reproduction

```console
python -m tools.duplex_navigation_contract_probe
python -m pytest tests/test_duplex_exact_navigation_v3.py tests/test_duplex_plan_ir_v3.py tests/test_duplex_v3_route.py
```

The probe uses 56 ordered, *distinct* app pairs per row and injects the same
four candidate full replies (AAB/AB/ABB/ABA) for each. Table cells count
*accepted* replies, not model generations. Only the first should pass:

| Route | Source count position | AAB (correct) | AB (short) | ABB (wrong app twice) | ABA (out of order) |
| --- | --- | ---: | ---: | ---: | ---: |
| Existing V3 | before A | 56 | 56 | 56 | 56 |
| Existing V3 | after A | 0 | 56 | 0 | 0 |
| Exact navigation | before A | 56 | 0 | 0 | 0 |
| Exact navigation | after A | 56 | 0 | 0 | 0 |

The tests additionally cover A=B, repeated modifiers, unsupported quantities,
invalid/stale/extra envelope tokens, cancellation, conflicting only-clauses
and whole-plan replacement. This is not a natural-language coverage score:
the grammar deliberately excludes implicit references, aliases, quoted
content, compound operations and unrestricted revisions. No Qwen, GPU,
desktop session or executor was used. Before considering runtime use, compare
this simple deterministic contract with an equally constrained no-model
baseline, and measure abstention separately from unsafe acceptance on fresh
human-authored inputs, not these template expansions.
