# Transient visual exposure audit (GPT6.2 Astra / 5)

This offline evaluator is a companion to, not a replacement for, the page-flip pilot in `DUPLEX.md` (main) / the checkpoint-owned-pilot contract. It answers one narrower question: did a transient, independently identified visual state have a whole source capture and a usable prediction before it was replaced? It does not execute an action, run a model or collect images. It does not establish a desktop speedup.

## Reproduce

```console
python -m openskydive.duplex.transient_window_audit research/duplex_transient_windows_example.json --manifest-sha256 ecd4c8c5e89826b8524e7b8070355acc32f84e5d5548de24fc5a9e06e91aefa1
python -m pytest -q tests/test_duplex_transient_window_audit.py tests/test_duplex_paired_benchmark.py
```

The new sample is entirely hand-constructed, with no model, GPU or screen involved. Its four arms use the same nominal 40 ms. In P1 one matching frame straddles the start, and another is ready 31 ms after confirmation: too late for the actual 29 ms window but inside the nominal 40 ms. In P2 a frame ready at 43 ms counts under the actual 45 ms window, not the nominal one. Actual raw strict A=0/2, B=2/2; only P1 qualifies as a matched pair under the frozen 1.5 ms exposure tolerance. P2's 45 vs 30 ms exposures are both retained but not pooled. These numbers demonstrate counterexamples, not a policy comparison. The earlier committed balanced CPU fake-DuplexEyes report can be recounted by source sequence (5/10 vs 10/10 in both orders). The summary lacks all four boundary/observation timestamps needed to independently recover strict actual-window hits. The CLI reports null rather than synthesizing times from the nominal period. This does not invalidate the original persistent-change metric.

The historical report is available only on the public `research/duplex-stage15-checkpoint-20261226@9d5f707` or first published transient review branch, not this main-derived checkout. Run the old `--inspect-legacy research/duplex_stream_priority_cpu_probe_faultfix.json` command there (or pass an explicitly supplied copy of that public synthetic summary). The regression on this branch uses a separate, tiny hand-written 3-change synthetic summary (1 vs 2 source-sequence matches in AB and BA) and does **not** claim to re-measure or recreate the published 10-change run. No historical data is copied into main.

## Producer contract

Freeze the manifest hash outside the result before a real experiment. Pin the exact observer, fixture, two policies, common clock conversion/error envelope, semantic goal for each pair, nominal duration and allowed exposure mismatch. AB/BA order is balanced within each nominal-duration stratum. Use fresh independent sessions for A and B. Fixture, frame observer and independent full-state classifier evidence must not come from the policy under test.

Each completed trial has:
- `command_us`: actual stimulus issue, not the requested sleep deadline.
- `confirmed_us`: independent confirmation that the fixture applied/decoded the stimulus. Do not interpret DOM decode/paint confirmation as physical scan-out.
- `next_mutation_us`: earliest next mutation or teardown that can invalidate the stimulus; **not** the later decode confirmation of the next image.
- Source `capture_start_us`, `capture_end_us` and `ready_us` from the independently monitored work path; an observed full semantic digest (including target location, not just category). Numeric times are exact integer microseconds on one attested monotonic clock, not rounded durations. A capture span must conservatively enclose actual pixel acquisition; a cached image needs its original source span, not its republish time. An observation that arrived late remains late.
- A completeness seal for a continuous trace of every source observation opportunity. The evaluator checks the pin's format but does not authenticate the external evidence, prove clock synchronization, validate pixel labels, prove no omitted observations or enforce actual observer independence. Without those upstream checks a reported-fixture ledger is only a **reported** result.

With per-stamp error ±e, a hit requires capture_start − confirmed > 2e and next_mutation − ready > 2e; source end and readiness must be ordered. Equal/near-boundary cases and straddling captures are diagnostics, not hits. A window ≤4e cannot support strict attribution and is reported unresolved, not a miss. Compare actual exposure differences conservatively (|dA−dB| + 4e ≤ predeclared tolerance). This is comparability between arms, not a claim that either realized the nominal target. Preserve actual lengths and all planned/complete/interrupted/not-run denominators; the **complete** rows are an ordered prefix. A completely traced miss may legitimately have zero observations, but an interrupted/incompletely logged arm must use an explicit stop record and not be reported as a miss. Partial raw diagnostics may be preserved elsewhere; the audit never silently repeats a run or converts it to success.

The offline ledger must not contain screenshots, raw client logs, user identifiers or private desktop data. No benchmark results from external archives or other teams were assumed or copied in this work.
