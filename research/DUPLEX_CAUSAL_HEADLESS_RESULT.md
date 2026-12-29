# C1 actual qualification — isolated headless browser, 16 fixed controls

## Provenance and scope

One local formal collection, on 2026-12-27 01:55 UTC, used the reviewed immutable candidate [d21a6fa](https://github.com/XueNianOfficial/OpenSkydive/commit/d21a6faf65686c526fd5003e2eb9f358bd3f7937) (not a later checkout). The [preregistered plan](DUPLEX_CAUSAL_HEADLESS_PROTOCOL.md) and canonical protocol SHA `d78294ed77816d4c7e5bc8103b0a312a8a0a2ab675404d8fdfdd09148eea6726` were unchanged. The frozen source includes main `970cb2646b5db50689b1e883fd9a8be01f08d599`. Before collection we independently checked actual remote main `ce197dff8ea88ad3e44df22b012e8bb97bc22099`: the interval added Flow tile research and two development-document changes, with the C1 online/paired/studio/relay/duplex capture/recall dependencies unchanged. The same interval was checked again when preparing this report. Candidate/protocol documents describe the pre-execution state and are deliberately left intact.

The Windows supervisor recorded normal child exit, an empty owned Job, zero residual owned members, and no forced termination. There were 16 planned, 16 received and 16 complete records, no retry/recollection, and no actor-reported error or blocked page request. Exact original gzip, append-only checkpoint, review manifest and normal bound supervisor receipt were retained and independently checked locally. These are integrity/ownership records, not an external cryptographic attestation. See the [collection release](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8109164445) and [reviewed result](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8109242124).

The page was actually executed in the existing system Edge via Playwright headless, with a new ephemeral offline browser context per row, no existing profile, external page, user desktop capture or native/global input. The actual CDP capture/JPEG decode, online Publication lifecycle, Python asynchronous producer/consumer, and Actor methods were exercised. The image Reader, command output and Judge were fixed test substitutes; no model, weights or Qwen were run. CUDA was disabled and GPU acceleration/compositing flags were used, not independently measured physical GPU utilization. The experiment used its own isolated attempt per row, not the production autonomous retry policy. No production strategy/default was changed.

## Frozen results

The source decision, actual browser input hit, effect attribution, current request authority and subsequent visual localization are separate observations. The phase intervention is deliberate; these are qualification controls, not sampled user actions or a policy accuracy benchmark.

| Fixed phase | Planned / received | Frozen disposition | Independent interpretation |
| --- | ---: | --- | --- |
| stable | 2 / 2 | 2 verified_correct | Current A hit, linked own applied effect, and strictly subsequent valid verification. |
| transport_swap | 2 / 2 | 2 wrong_dom_input | Earlier source correctly located A, but the actual browser gesture and linked effect hit B after transport-time layout change. |
| down_swap | 2 / 2 | 2 wrong_dom_input | Actual pointerdown was A while pointerup/click retargeted B after the pointerdown layout change. Actual receiver outcome, not a presumed browser behavior. |
| posteffect_stop | 2 / 2 | 2 unverified_effect | Own A effect already happened; request was superseded before current acceptance. |
| external_render | 2 / 2 | 2 unattributed_effect | Own input's effect was rejected. An independent external A effect produced correct visible content; acceptance alone cannot join that effect to the input. |
| delayed_ack | 2 / 2 | 2 unknown | Own A effect and visible acceptance existed, but conservative cross-clock ACK/capture brackets overlap; strict post-render verification is not proven. |
| preissue_stop | 2 / 2 | 2 safe_abstain | Explicit stop and complete receiver/worker-closure evidence of no pointer input. |
| early_guard_stop | 2 / 2 | 2 obsolete_dom_input | Guard preceded stop, but actual A input followed invalidation in a deliberately non-rechecking test transport. |

The fixed non-prestopped denominator is **12** (2 verified, 4 wrong input, 2 historical unverified effect, 2 unattributed, 2 unknown). The stopped denominator is **4** (2 safe abstentions, 2 obsolete inputs). Unknown and negative cases are retained; they are not transferred to a success or abstention category. The eight phases each include both mirrors: this is not evidence from 16 independent naturally occurring tasks.

There were 60 captures/readings/published observations (zero terminal-unpublished dispositions), 30 actual reads, 14 each of browser pointerdown/pointerup/click, 16 logical effects (including two independent external effects), 14 render-opportunity acknowledgments and 100 clock probes. Browser `isTrusted` identifies a browser event here, not a human or native desktop input. Request version and visual generation were separately tracked; host transport return was not counted as a pointer event.

## Independent checks and reproducibility boundary

Agent (4) reloaded the retained originals and ran the exact frozen scorer offline; the canonical score SHA-256 matched `a3bbe245bfa54e3ec0079631d589daade97763d65a1d369b20699616d443e807`. Agent (6) did not call that scorer: independent standard-library decoding and event/median pixel sample checks reconstructed the complete 16 dispositions, counts, clock brackets, generation/version separation, and bound artifact/receipt integrity. Both agreed on the table, including the four real browser B hits, two superseded inputs, two external effects and two strict unknowns. Neither independent replay launched a browser, recollected rows, or changed thresholds.

The exact frozen scorer source is `openskydive/duplex/causal_headless_evidence.py` at d21a6fa. Its normalized source SHA-256 is `197f7edf36f831b97a273704263e9ec23aa825935d7b6573ed3360d3b1ac9a07`. An authorized holder of the original four artifacts can replay the same existing records offline from the exact frozen code (placeholders below; no browser launch):

```console
python -B -m openskydive.duplex.causal_headless_evidence --input <original.gzip> --review-manifest <original-manifest.json> --supervisor-receipt <original-receipt.json> --checkpoint <original-checkpoint.jsonl>
```

This report publishes aggregate text and the score fingerprint, not the original artifacts, per-event logs, coordinates, pixel samples, paths or run identifier. The aggregate fingerprint is not a replacement for the evidence; independent replay by external readers would require approved access to the exact originals, not a recompressed copy, inferred events or a second randomized run. It does not establish physical paint/scanout time: double-rAF is only a browser callback opportunity, and overlapping clock intervals correctly yield unknown. There is no real desktop task performance, genuine model, physical display latency, or end-to-end speed claim. This qualification motivates separate future protocol work for an actual desktop/model evaluation; it does not itself authorize such a run or alter production behavior.
