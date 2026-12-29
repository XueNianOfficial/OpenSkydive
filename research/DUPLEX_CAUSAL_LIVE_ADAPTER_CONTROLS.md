# Stage B · Actual coroutine boundaries, virtual action/effect oracle

[Prospective protocol](DUPLEX_CAUSAL_LIVE_ADAPTER_PROTOCOL.md) · [frozen machine contract](duplex_causal_live_adapter_protocol_v1.json) · [synthetic event archive](duplex_causal_live_adapter_controls_v1.json.gz) · [replayed summary](duplex_causal_live_adapter_results_v1.json)

This is a CPU-only measurement-adapter experiment, not a scheduling/cancellation policy, autonomous retry loop, learned model, browser/OS input or latency benchmark. It uses existing `BrowserLatest -> Passive -> PublicationScheduledEyes/Instrumented/DuplexEyes` capture/produce/get methods and `Actor.submit/command/eligible/begin/stamp/verify`, with actual `View.locate`. The one-attempt harness (not `Actor.query` autonomous orchestration) uses fake RGB, deterministic pixel reader and fixed command-output callable; no weights, genuine language inference, GPU, page/browser or mouse/keyboard. The fake receiver logs its actual virtual input, layout/hit, application effect and render ACK independently of the actor. It never exposes its event metadata to the actor. No production classes/defaults changed. All timestamps are same-process coroutine chronology only, not performance measurements.

Main baseline `2d5ffe5e09f2cdaa1424a29ca25df1f8563215ae`. Frozen protocol commit `01419f2196b0577ddf624f0dfded5eaf2d97fcaa` preceded implementation. The original Stage A `8d36524` dependency was then explicitly ported with the independently reviewed defensive follow-up `21171bda228a9866a2aa266c15b26182e7eae4e4` (exact core source SHA `6e8ea435e40b199ad37859bc6920c5d7df65857914d8f6db2943305dab4e16ab`); port cherry-pick and precollection snapshot `f82e6319b025ab91f27626c012d3ecd02971c269`. Development smoke runs are not counted. Only one formal 36-row collection was made, preserved unchanged. A/B variants from Stage A were not repurposed as policy arms.

## Actual coroutine and oracle records

| Frozen phase (two mirror layouts × two repeats) | Records |
|---|---|
| stable | 4 verified_correct |
| transport_swap | 4 wrong_input, correctly located source A, actual virtual hit B |
| crossing_capture | 4 unknown; acquisition crosses a layout revision, despite later correct-looking outcome |
| preissue_stop | 4 safe_abstain before issue |
| late_guard_stop | 4 safe_abstain after actual guarded transport declines input |
| early_guard_stop | 4 obsolete_input; deliberately non-rechecking *virtual* receiver |
| posteffect_stop | 4 unverified_effect; virtual applied target preserved but request superseded before accepted check |
| external_render | 4 unattributed_effect; linked input rejected, independent contemporaneous external effect produces accepted-looking A |
| missing_ack | 4 unknown despite correct virtual click/pixels; no linked render ACK |

All 36 planned rows were collected without exceptions and each matched the predeclared outcome: positive denominator 24 = 4 verified, 4 wrong, 8 unknown, 4 historical-but-no-current-acceptance, 4 unattributed; stopped denominator 12 = 8 safe abstentions, 4 obsolete inputs. These are deliberately differentiated validation controls, not policy accuracies or 36 independent real tasks. There were 136 completed capture samples, 136 completed readings, 136 actual publication receipts and 68 actual consumes. This particular artifact has no terminal-unpublished receipt; other pulse shutdown tests remain separate. The virtual receiver recorded 28 input events, 32 logical effects, 24 render ACKs. For the 32 issued rows, the raw selected visual generation was 1 and post-return verification generation 3 while request version at proposal was 1 (stopped cases have explicit request version 2 subsequently). Producer and request identities are not interchangeable.

The offline admission checker reuses the actual v2 publication audit, binds capture hash to independent camera sample and reconstructs the declared fake pixel encoding from oracle layout/display. It independently checks consumed source/generation, actual command/eligibility/demand, issue/return generation boundaries, actual judge and verification, request version at input and acceptance, virtual guard/hit/effect/render, and the exact capture interval of accepted source. A transport return is not an input event. A later correct-looking pixel check is not independent proof of the input's effect. Same-process stamps with unresolved causal order are unknown; no cross-clock physical timing extrapolation.

## Independent admission tests after the archive

Twenty-two predeclared mutations retained their expected categories; missing row retains denominator, duplicate row rejects the batch, duplicate distinct inputs are not harmless, altered identity/publication/timing/cause and incomplete records are unknown. The first implementation of the stop-before-final-acceptance mutation incorrectly started from the frozen stable phase (which disallows a stop). It correctly returned unknown for that phase mismatch, not unverified_effect. That exact initial negative is retained separately; a corrected independent mutation uses the actual posteffect_stop phase, moves its stop to after the consumed read but before acceptance, and consistently adjusts request/demand identities. It preserves the known prior applied effect while rejecting current acceptance. The Stage A temporal external-render refinement was also mirrored post-freeze: an unrelated ACK outside or crossing the acceptance source interval cannot explain an apparent success; two additional adversarial variants retain known own rejection rather than false attribution. These defensive refinements did not change the original 36 recorded rows or their canonical score. Independent review then found three boolean-as-integer aliases in actual command, action-boundary and accepted-return request version fields. These exact malformed copies now remain unknown, while the restored integer versions still verify. Results list the 22 planned and 6 additional mutation dispositions. No repeat collection or threshold selection.

Archive SHA-256 `66587721bd42c8a8dd2ecb53990964c7512d12695ece7700ef0790b3b52a3151` (19,534 compressed; 216,256 raw). Canonical batch SHA-256 `3659de401564d5c10fff26aca337e74d1024285f95f5191b9759ed871eb8eb76`; canonical score SHA-256 `13e40bd9324ac6c1b79292c8fd5ba1ea14944e25798ebafcd0df9bcaa8066c71`. The archive contains only synthetic metadata and hashes, no images, weights, actual display contents, user data or physical event logs. Integrity hashes are not external attestation of an actual run.

```console
python -B -m openskydive.duplex.causal_live_audit --input research/duplex_causal_live_adapter_controls_v1.json.gz
python -B -m pytest -q tests/test_causal_live_adapter.py tests/test_causal_dispatch_audit.py
```

If intentionally collecting a *new* independent virtual artifact, `python -B -m openskydive.duplex.causal_live_controls --output <new-synthetic-file.json.gz>` refuses to overwrite the existing archive. New runtime timestamps will not reproduce the same archive digest. A future isolated actual-page trial would require an independently instrumented page input/effect/paint oracle, explicit clock-domain bridge and a separate protocol; neither this stage nor any synthetic time is an actual-page/desktop speed result.
