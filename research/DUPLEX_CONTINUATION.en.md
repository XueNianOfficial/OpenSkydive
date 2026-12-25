
# Stage 15 Duplex continuation (2026-12-25)

## Scope

Local branch research/duplex-stage15-next, separate worktree G:\OpenSkydive-duplex-stage15-next. The original release/stage-14 and full_duplex_model_optimization worktrees are not reset, overwritten or merged. The baseline source checkpoint is 0c6486c (see DUPLEX_BASELINE.md).

The experiment builds an asynchronous perception / language / motor runtime, not one monolithic multimodal full-duplex model. The language fallback remains a frozen Qwen3.5-4B text planner. It can receive a bounded symbolic visual-state summary for one failed navigation repair; it does not ingest a continuous stream of vision tokens or share a recurrent cross-modal KV state. Host timing alone does not establish simultaneous GPU kernel execution.

## Completed evidence

| Experiment | Result | Scope |
|---|---|---|
| Headless CPU test suite | 160 passed, 28 skipped | No native input; unavailable GPU/assets/optional cases skipped |
| CUDA Graph structural parity | 1 GPU test passed in 2.35 s | Random-weight fixture, not trained native throughput or concurrency |
| Post-action image freshness (200 deterministic interleavings) | 200/200 stale before, 0/200 after | Actual asyncio runtime with controlled frames |
| Latest-only producer | Seq 1 then seq 64; intermediate 62 frames coalesced | Controlled feed, not native capture |
| Supervised fast planner, 500 GPU steps | Seen raw 59/66; accepted 40/44 (90.91%); OOD raw 4/20 | Synthetic masked instruction groups; candidate rejected for deployment |
| Qwen hidden-state distillation, 500 GPU steps | Seen raw 60/66; OOD raw 6/20; CPU forward P50 2.092 / 3.284 ms | Same student architecture, no speculative acceptance |
| Frozen Qwen teacher-plan grammar | Seen 51/60, OOD 15/20 | Teacher canonical grammar only; not live motor planning |
| Actual runtime Qwen grammar (disabled fast planner) | Seen 57/66 (86.36%); P50/P95 364.71/1032.32 ms. OOD 13/20 (65%); P50/P95 223.81/684.65 ms | Typed executable steps only; no GUI |
| Visual-conditioned Qwen navigation repair | OPEN / FLIP_OPEN / ALREADY_OPEN three real model outputs; modal STOP from deterministic gate | Same calc goal, synthetic structured visual states; post-inference observation must revalidate route |
| Synthetic spatial localization (192 train, 64 disjoint validation renderer seeds; 314 visible labels) | Coarse-only mean 8.800 px; learned-offset model mean 0.412 px, P95 0.879 px. 312/314 confidently detected, no false positives; coarse-only 314/314 | Real RTX 5090 training, 160 steps each, same initialization and sampled batch order; glyph-to-channel aliases, not native app semantics |

The learned fast planner checkpoint is atomically saved with threshold 1.01 (disabled). The earlier candidate accepted wrong heldout plans. The subsequent distillation candidate could not meet the gate because only 36 independent in-domain groups were available for its minimum 40 accepted samples at 98.5% required precision. The v2 calibration design adds predeclared independent navigation families, providing 130 in-domain threshold groups plus 8 OOD base intents, zero family/masked overlap with gate fit. It is a design correction, not a new qualified model. Keep speculative OS actions disabled until an independent untouched evaluation passes.

The synthetic localization checkpoint is artifacts/duplex/relay_localization_candidate.pt. It must not be substituted for native vision.pt. The native CLI/evaluator now require an actual compatible vision checkpoint before opening the desktop.

## Engineering

- Versioned source-frame provenance (capture start, sequence and freshness generation), not just current screenshot timestamp; post-action verification cannot consume a pre-input cached visual prediction.
- CPU student and verification computation off the asyncio event loop. Disabled speculation bypasses student inference entirely. Vision diagnostic histories bounded at 8,192 entries with count/drop telemetry; session-level request/action logs still grow until export.
- One navigation-only symbolic Qwen repair on a new observation. Reacquire and validate the route again after inference and before resolving input; no old-coordinate or non-idempotent write replay.
- Native Windows safety: owned workbench HWND identities, foreground, geometry, occlusion, cancellation epoch, no actual system Notepad, no broad MSS fallback, accepted input receipts and release-only cleanup. Ambiguous calculator digit/toggle/write/save/page effects fail closed without blind retry. Absolute app focus may be retried. A requested slider value must agree with predicted knob and endpoints. Token/click correctness is not inferred merely from model confidence.
- Trace audit distinguishes host inference intervals, driver proposal intervals and actual accepted SendInput receipts, excludes cleanup, flags stale prediction provenance and post-epoch input; excludes claims of proven CUDA kernel overlap.
- The legacy reset-pair transition/receipt label construction is not causal action training. Independent audit demonstrates a metadata-only shortcut. Native action verifier quality cannot be inferred from accuracy on these labels. Collect genuine before/accepted-action/after evidence with held-out task layouts and intended value/payload hard negatives before claiming causal verification.

## Native validation still pending

The Windows desktop was actively used by its owner at both safe read-only preflights (approximately 31 ms and 1,985 ms idle). No native workbench launch, foreground takeover, native capture, injected action or personal desktop record was made. The latest synthetic localization training did not create or replace native vision.pt. Real end-to-end success, intervention latency, holdout generalization, and GPU kernel overlap are not measured yet.

When the desktop is idle and the guarded workbench is safe, collect a small owned-window corpus first, with the passive user-input sentinel enabled. Validate capture/backend and class coverage. For real effect/receipt training use accepted native action pairs, not static reset combinatorials. Run held-out scoped native actions and record the independent evaluator postconditions, then compare actual input receipt timestamps, capture provenance, failures and wall P50/P95 against serial. No personal/system-app actions and no replay screenshots outside the owned test windows.

## Reports

- duplex_training_supervised_500.json; duplex_training.json; duplex_calibration_v2_design.json; duplex_calibration_audit_frozen.json
- duplex_runtime_language.json; duplex_feedback_runtime.json; duplex_synthetic_localization.json
- duplex_vision_cpu_ablation_before.json and duplex_vision_cpu_ablation_after.json
- duplex_transition_audit.json and tools/duplex_trace_audit.py

Weights remain local ignored artifacts; commits contain only source, tests and experiment reports. The two original dirty worktrees remain untouched; no push or merge.


