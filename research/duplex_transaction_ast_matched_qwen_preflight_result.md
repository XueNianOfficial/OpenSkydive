# Matched Qwen resource preflight — observed negative result (76399e1)

## Scope and frozen identity

This is a report on the **one approved 76399e1 acquisition**, not a
change to its pinned executable or its preregistration:
[matched preflight source and budget](duplex_transaction_ast_matched_qwen_preflight.md),
exact commit `76399e1faa4577f28392ed307583d687707d8050`, predecessor
`44ed63f69be3a638d2727dccf679f1c89ab9bcba` (the prior separately
archived pre-GPU artifact guard failure). Tested source lineage base
`2d5ffe5`, actual latest main checked before and after this experiment
`ce197dff8ea88ad3e44df22b012e8bb97bc22099`; related shared dependencies
were unchanged. The separately coordinated 2026-12-27 02:49–03:04 UTC
reservation had the same frozen maximum 720-second executor lifetime
and at most one attempt. The only invocation began 02:49:02.325672 UTC;
the supervisor exited status 1 at 02:53:06.376715 UTC (approximately
244.05 seconds after invocation). The unused reservation was released.
No repeated run, altered parameter, formal natural-language 48, semantic
score, real desktop/global input, model download or weight modification.
Default production path remains unchanged.

Two separately performed, offline, tiny receipt reviews by Astra (4) and
(6) agreed on all 19 listed internal file digests, 18 source digests,
exact direct process/receipt identity, and initial fingerprint, static
budget, actual model readiness, phase/call chronology and negative
termination. (4) separately reconstructed file/source binding and
individual receipt invariants using just the existing files; (6)
independently recomputed continuous board samples and timing/call
cadence. This verifies consistency of the recorded evidence, not a
second execution or external authentication of the local machine.
The frozen private archive contains 20 files, 200,599 bytes, including
its own exit record. No original artifact was altered or copied into
Git. The exit record's SHA-256 is
`7abedad90e87a09c68469871a5f3b68683fc4a98c86eecf7c1c538882c84e32d`;
the 19 referenced files and exact on-disk membership matched that map.
The terminal SHA-256 is
`fa5a39085ce266d9b349cb88b8ae517adf5215ae67859ea05cbdf8991945a4f6`.
Only these safe aggregates and digest evidence are published. No raw
prompt/decoded text, console, local path, actual UUID, session nonce,
weight, user information or full private receipts are included.

## Initial admission and actual loaded model

The initial local checkpoint fingerprint and deterministic CPU canaries
completed. The observed revision label was
`Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and the
index data size was 9,319,737,856 bytes. Both pinned shard hashes and
both pinned tokenizer/template hashes matched; 11 selected artifacts
were hashed, including the index/config and present auxiliary files.
This is initial evidence only: the later required post-fingerprint
was never reached. The initial manifest SHA-256 was
`dc07db1e4b4dad96e400da4f50b3e283196dcfa489b96d7e5f74d8578a51ecfe`.
The independent generation_config was absent as required, static EOS
from the local model config was 248044, and the actual runtime separately
reported generation EOS 248044 and tokenizer EOS 248046 with precisely
that union. The 18 preflight source hashes matched the exact reviewed
source and the retained launch manifest; the observed SHA-256 of the
canonical sorted compact relative-source-to-digest map is
`47717a7fd3bed1e01bf939e83eeb257db316533c34ec8710d6384976e7888d4a`.

Observed runtime: Python 3.12.13, Torch 2.12.1+cu132 (4 CPU threads),
Transformers 5.27.1, NVIDIA driver 621.47 distinct from runtime CUDA 13.2,
single RTX 5090. Actual model receipt recorded BF16, SDPA, eval,
no gradients, greedy native decoder, local-only, use_kernels false and
verified same physical-device identity across parent/child/board receipts.
The actual UUID and private session identifiers are not published.

Fixed static token sizing: thirteen canaries, maximum prompt 3,479 and
maximum syntax output 1,342. Frozen ceiling with 15% prompt and 20%
output-plus-EOS margin required at least 4,001 and 1,612 respectively.
The first fitting frozen tiers were **4,096 prompt and 2,048 generated**;
combined 6,144 was within the verified model and tokenizer limit 262,144.
Seven workload calls had been predicted before GPU admission. Parent go
was recorded with 664.64 seconds remaining (>=630), after valid CPU
receipt and the frozen continuous 30-second cold-board gate. Phase 1
actual model load started 02:49:57.900128 UTC; actual model-ready receipt
02:50:06.273066 UTC (8.373 seconds relative to that phase start). Peak
allocator reserved/allocated on model-ready was 8,670/8,658.938 MiB.
These are the initial resource/preparation observations, not a complete
performance or semantic model evaluation.

## Fixed denominators and measured controls

Of the **seven planned calls, three completed at their specified length,
one returned cancelled (partial), and three were not started**.
Of the **ten planned phases, five started**, three smoke phases and both
finalization phases did not start. Nothing missing was replaced, scored,
or counted as success.

All times below are exact receipt fields in milliseconds rounded only
for display; time-to-first-argmax is a host callback mark, not a user
perceived response. Output counts are model-returned token counts;
no generated token content was used to optimize or evaluate language.

| Frozen call | Prompt tokens | Cap | Returned | Termination | First argmax ms | Call elapsed ms | Peak reserved/allocated MiB |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| warm | 44 | 64 | 64 | length | 2903.445 | 8036.858 | 8782 / 8761.882 |
| stress_short | 44 | 128 | 128 | length | 54.219 | 10172.413 | 8782 / 8761.882 |
| stress_medium | 44 | 512 | 512 | length | 123.160 | 40943.673 | 8826 / 8790.651 |
| stress_long | 3991 | 2048 | 1493 | **cancelled** | 821.211 | 119994.881 | 12114 / 11520.842 |
| smoke_flat | planned only | 2048 | — | not started | — | — | — |
| smoke_ast | planned only | 2048 | — | not started | — | — | — |
| smoke_ledger | planned only | 2048 | — | not started | — | — | — |

All four returned call receipts' prompt and output content hashes matched
without publishing the content. Callback counts were 65, 129, 513 and
1,495 respectively; the first three matched the frozen `length` cadence
and had no cancellation. The near-limit long prompt had 3,991 tokens,
105 below 4,096, with recorded 563-token padding step. The long call was
partial and cancelled; there is no accepted full-length or EOS resource
completion from it, regardless of having produced more than 512 tokens.

Phase starts and absolute fixed per-phase caps:

| Phase | UTC start | Cap s | Observed |
| --- | --- | ---: | --- |
| model_load | 02:49:57.900128 | 120 | ready |
| warm | 02:50:06.274072 | 30 | complete |
| stress_short | 02:50:14.317217 | 45 | complete |
| stress_medium | 02:50:24.493715 | 75 | complete |
| stress_long | 02:51:05.442532 | 120 | cancelled |
| smoke_flat | — | 60 | not started |
| smoke_ast | — | 60 | not started |
| smoke_ledger | — | 60 | not started |
| release | — | 30 | not started |
| postfingerprint | — | 30 | not started |

The long call's cancelled receipt was sealed at 02:53:05.452691 UTC,
120.010159 seconds after phase 5 began. The parent `fixed workload phase
deadline` stop receipt was 02:53:05.546095 UTC, 120.103563 seconds after
phase 5 began. The child cancellation receipt preceded the parent
stop record by 93.404 ms. The worker terminal recorded `PreflightError:
hard resource deadline`; the direct worker exited 1. It would be wrong
to attribute child cancellation causally to the later parent stop
record; both deadline controls operated, and the driver's internal
execution timeline is not separately observed by this experiment.

## Board observations and termination

The 1,178 board-wide telemetry samples were finite and contiguous
(receipt sample gap 0.187–0.219 seconds), with free memory 17,768–30,531
MiB and temperature 44.91–59.21 C. The active observed minimum free was
not below the 12,288 MiB pressure floor and max temperature did not
reach 85 C. The largest observed own allocator peak was long reserved
12,114 MiB, below the 16,384 MiB cap. None of those observations proves
a cause of the measured decoding time. They are board-wide readings,
not per-kernel utilization or attribution to a particular process.

The final recorded board free memory was 30,516 MiB, equal to the
admission receipt, with last utilization 0%. Board-wide power at that
last sample was 105.49 W, versus 20.45 W in the initial sample; equality
of memory and a single utilization observation do not certify physical
release or a new cold/admissible device state. The parent did not
record a successful normal release receipt: `release_verified=false`.
There was no own worker `gpu_released` or `postflight` evidence. The
parent Job was closed, the recorded own direct worker and launcher
process handles/IDs were confirmed exited, and the reserved time was
released to the other researchers. This is process cleanup evidence,
not a successful formal resource-release certificate for the card.

The exact terminal outcome is **resource_pass=false**. No complete
parent resource gate was independently recomputed by the run itself,
since the complete seven-call and normal release/post-fingerprint
contracts were absent. No p95 resource summary for the fixed seven
calls (or estimate of the formal48 operating budget) is authorized.
The two subsequent independent checks only audited the existing partial
receipts. Natural language accuracy, real action behavior, model
training improvement and ordinary desktop latency remain unmeasured.

## Narrow next hypothesis, not an adopted change

The two completed post-warm calls and the cancelled long stream exhibit roughly
12.4–12.6 returned tokens/s in this particular resource stimulus after
warm-up, including tokenizer/prefill and host/device overhead. A naive
same-rate calculation for 2,048 tokens is over 160 seconds, but this
is not an independent measurement, a reliable projection to other
prompts, or a justification to retroactively expand the 120-second
cap. The unexecuted smoke calls cannot be assumed short enough.
The frozen static maximum output required the larger 2,048-token tier
(1,612 minimum after the original margin); choosing 1,536 retrospectively
would violate the frozen sizing criterion. No cap or tier is changed.

Static source inspection only: the exact native greedy `_decode` loop
runs the language model/head, converts each GPU `argmax` to a host integer,
checks cancellation after each argmax, advances cache/attention mask and
finally decodes text. The matched wrapper records callback timestamps,
with no prefix callback; the live cancellation guard checks the stop
marker and allocator state. These boundaries suggest multiple competing
hypotheses: model/cache computation, host-device synchronization, and
callback/receipt scheduling may contribute. Existing per-call markers do
not isolate these durations or establish which is dominant. A future
separately preregistered causal resource diagnostic could instrument the
per-token terms while preserving exact greedy outputs, cancellation
opportunity and old admission caps, or reduce the *static syntax*
overhead by a separately reviewed format (never reducing natural task
coverage by excluding hard cases). Neither is executed or selected here.
Any new device test, model rerun, changed resource budget or formal48
would require fresh review, independent data and explicit scheduling.

[Prior release notice](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110251725)
· [Independent aggregate result](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8110314457).
