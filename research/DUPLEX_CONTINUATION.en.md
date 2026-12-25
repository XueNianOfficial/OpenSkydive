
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

## Native validation at the end of the first phase (historical)

The Windows desktop was actively used by its owner at both safe read-only preflights (approximately 31 ms and 1,985 ms idle). No native workbench launch, foreground takeover, native capture, injected action or personal desktop record was made. The latest synthetic localization training did not create or replace native vision.pt. Real end-to-end success, intervention latency, holdout generalization, and GPU kernel overlap are not measured yet.

When the desktop is idle and the guarded workbench is safe, collect a small owned-window corpus first, with the passive user-input sentinel enabled. Validate capture/backend and class coverage. For real effect/receipt training use accepted native action pairs, not static reset combinatorials. Run held-out scoped native actions and record the independent evaluator postconditions, then compare actual input receipt timestamps, capture provenance, failures and wall P50/P95 against serial. No personal/system-app actions and no replay screenshots outside the owned test windows.

## Reports

- duplex_training_supervised_500.json; duplex_training.json; duplex_calibration_v2_design.json; duplex_calibration_audit_frozen.json
- duplex_runtime_language.json; duplex_feedback_runtime.json; duplex_synthetic_localization.json
- duplex_vision_cpu_ablation_before.json and duplex_vision_cpu_ablation_after.json
- duplex_transition_audit.json and tools/duplex_trace_audit.py

Weights remain local ignored artifacts; commits contain only source, tests and experiment reports. The two original dirty worktrees remain untouched; no push or merge.



## Follow-up after the workstation was freed (2026-12-25, local evening)

The first-phase desktop status above is historical. A later, guarded physical Win32 SendInput smoke succeeded on the manually focused, disposable Tk workbench: exactly three accepted input events (move/down/up), independent app oracle page 0 to page 1, fresh owned frames sequence 1 to 2 and 38,174 changed pixels, no held input and no safety trip. The owned window closed. This was an oracle-targeted scripted input-chain test, **not an autonomous-model desktop run**. Earlier synchronous and queued exact-HWND messages were accepted by Windows yet produced no app effect; they are rejected as test methods. No personal app or desktop-wide screenshot was used.

The passive native corpus was not trainable. An all-or-nothing run failed before persistence; a smaller incremental run captured exactly 1 train / 1 validation owned calc image; a distinct post-IPC-fix run captured 2 train / 1 validation image, then reset expired before GUI execution (8.002s). The runs are explicitly incomplete and contain zero genuine action/transition pairs. The native trainer refuses such a tiny/incomplete corpus; no native checkpoint was published. The two phases use local ignored artifacts `artifacts/duplex/native_targeted_incremental_20261225` and `artifacts/duplex/native_targeted_ipcfix_20261225`. The GUI IPC now has request expiry, session poisoning on failure, bounded queue drain, guaranteed rescheduling, and heartbeat/active-command diagnostics with headless tests. These improve failure visibility, but do not demonstrate the native reset root cause is fixed. Before another native attempt, use one bounded fresh diagnostic with these signals, rather than repeat the failed corpus collection. A possible distinct future design is a single-shot owned worker per acquisition if the measured diagnostic supports that hypothesis.

A real pretrained Qwen3.5-4B multimodal diagnostic on the two first-phase owned native captures identified calculator on both frames. Its explicit 960x600 pixel slider center outputs (500,750) and (576,780) were out of bounds, versus oracle centers near (536,467)/(524,467), with approximately 285px/317px error. Whole request wall latency was 3.927s cold / 1.692s next. This is a two-image diagnostic, not a train or a meaningful generalization estimate and not safe pointer localization. The successful synthetic Relay localization checkpoint remains non-native.

### V2 learned fast planner: actual training did not qualify

The regrouped calibration design enabled a genuine RTX 5090 frozen-Qwen distillation experiment (1,100 optimization steps; recorded distillation loss 0.1313 to 0.0582). The development checkpoint accepted 44/48 exact plans on the original seen holdout (91.67%) and did not reach the release target. The separately frozen 370-case external typed test (300 in-domain, 70 unsupported) accepted 130, of which 65 were exact (50%); ID coverage 121/300 (40.33%); 9/70 unsupported were wrongly accepted. The one-sided 95% lower precision bound was 42.46%. V2 speculation remains disabled with threshold 1.01 and the unqualified candidate is not promoted. Actual legacy Qwen generation on an independent 30 ID + 10 unsupported subset of that external set achieved 20/30 ordered exact and 0/10 unsupported nonempty, language-only; the subset is not a full-set evaluation.

### V3 source-bound typed plans and complete transport (experimental)

Two separate research interventions: A binds model-proposed slots to exact source literals, numeric expressions, requested order and desired toggle state; B commits a complete typed PLAN/END envelope, rejects malformed, cancelled and incomplete output instead of releasing an executable prefix. Qwen remains frozen. V3 is opt-in; legacy remains the default and does not gain the new safety checks from these experiments. V3 refuses desired-state operations the existing desktop executor does not implement; no downgrade to blind toggle. The legacy route must not be considered safe on arbitrary mixed known/unknown requests based on this work.

The independent frozen 46-case fixture (32 supported / 14 expected safe abstentions) was not used for prompt changes; all 138 paired route evaluations are in the raw holdout report. Exact fixture SHA-256 `b04042a7237b466093687b6d543b022f52c26b710f834752269471de75b87b75`, frozen route SHA-256 `b99f4d95be338df99c98226a63d7eb053f10bbd8aa2c59663dfb366775c75515`. Greedy local Qwen language inference ran on all cases, with randomized within-case route order. No real clicks were sent by this benchmark.

| Metric | Legacy stream | V3 ledger | V3 complete |
|---|---:|---:|---:|
| Exact supported typed plan | 17/32 (53.13%) | 28/32 (87.5%) | 28/32 (87.5%) |
| Exact + existing executor compatibility | 17/32 | 23/32 | 23/32 |
| Exact / emitted supported plan | 17/31 | 28/28 | 28/28 |
| Negative cases emitting a nonempty plan (lower better) | 11/14 | 0/14 | 0/14 |
| Whole language call P50 / P95, ms | 369 / 912 | 417 / 855 | 581 / 1068 |
| Plan release P50 / P95, ms | 134 / 193 | 548 / 859 | 738 / 1086 |

The V3 variants improve supported exact accuracy by 34.38 percentage points on this fixed set. Relative to legacy, each wins 13 supported cases, loses 2, both correct 15, both incorrect 2 (paired). V3 ledger and complete have 27 jointly correct, one unique win each, and three jointly incorrect; full transport therefore has no demonstrated aggregate accuracy gain on this small holdout, but does provide a strict completion contract and approximately 190ms extra release P50 relative to ledger. Legacy's release is the first incremental prefix, not a verified complete plan, so its release latency has a different safety/semantic meaning. The five exact-but-incompatible V3 cases require an explicit desired-state toggle executor. V3 complete navigation accuracy was 4/6 versus legacy 6/6; literal binding was 10/10 versus legacy 4/10. Do not hide regressions by looking only at overall exact accuracy. Promote neither variant to general desktop execution until native qualifications and a broader untouched test pass; 28/28 emitted support and zero of 14 negative emissions do not establish production-level precision.

### Final verification and remaining work

Final complete headless CPU suite: 298 passed, 28 skipped. Independent checks cover stale source generation, actual receipt vs proposals, counterfactual visual repair, no blind replay for ambiguous writes, causal corpus label boundaries, exact-HWND/manual focus guard, and RPC queue expiry/pump. This and the successful one-action physical smoke qualify components only. No trained native vision model, no genuine native causal action-training set, no autonomous desktop success rate, no actual model-driven native P50/P95, and no device-level concurrent GPU kernel overlap have been measured. The runtime's async host streams and optional bounded symbolic visual feedback are not a single continuously vision-conditioned multimodal model.

Priority next experiments: (1) one diagnostic of native worker reset starvation with the new heartbeat/failure envelopes; if it qualifies, collect layout/seed-family-disjoint owned native pixels; (2) normalize requested coordinate frame, fit the paired native detector candidates on a clean training split, freeze target thresholds before independent testing; (3) collect actual accepted before/action/after pairs with requested numeric/text values and independent oracle; (4) provide a desired-state toggle executor with fresh state and postcondition, never blind duplicate; (5) after scope qualification, compare exact same native task/seed across async vs serial, preserving all failed/aborted attempts and actual input receipts and separating host interval from device concurrency. A direct multimodal continuous recurrent implementation remains a research hypothesis, not something delivered by the text planner plus visual monitor.

Follow-up evidence: `duplex_training.json`, `duplex_language_v2_external_result.json`, `duplex_external_runtime_subset.json`, `duplex_native_smoke.json`, `duplex_native_vlm_probe.json`, `duplex_v3_language_dev.json`, `duplex_v3_language_dev_refined.json`, `duplex_v3_protocol_frozen.json`, `duplex_v3_language_holdout.json`. Source, tests and reports only are committed. Model checkpoints remain local and ignored. No push, merge, original-worktree changes or additional desktop trials were made.


## Distinct single-window passive renderer pilot (late 2026-12-25)

The multiwindow RPC collector above is still unqualified and its original timeout root cause is unresolved. A separate one-toplevel Tk native test domain (`native_singlewindow_passive_v1`) was implemented without per-scene reset RPC. A bounded GUI `after` FSM renders an immutable declarative scene, verifies actual canvas geometry/font/oracle on two turns, paints a unique 48-bit generation witness, then publishes one READY. A separate writer uses exact owned HWND PrintWindow capture, verifies the visible RGB witness, crops its 24-pixel header out of the 960x600 model input, stages the frame and receives a matching generation/digest/hash receipt before the GUI can advance. The passive input-session sentinel, guard ownership/occlusion checks, independent watchdog and direct child-process supervisor fail closed; no input injection or forced foreground. A candidate not accepted by the protocol cannot become a dataset record. Native tests run only in this disposable renderer, not against personal apps or the production multiwindow workbench.

Headless checks before one authorized native smoke: independent 100-generation fake scheduler/receipt test, adversarial ACK/timing and writer checks, provenance validator, geometry coverage of all 36 target types in a larger hypothetical fold, and exact-child supervisor timeout mocks; combined passive-specific 38 tests passed. The one native run completed exit 0, 4/4 accepted (train: launcher-only, calculator; val: settings, notes), no outer timeout, no worker alive on shutdown. All four 960x600 content hashes were distinct, native RGB witness/header matched each generation and was retained separately for audit, and all 47 declared expanded target patches were nonuniform. Pairwise crop RGB changed by 306,075–575,906 / 576,000 pixels. Native capture time was 10.163–22.761 ms, READY-to-ACK 30.470–46.572 ms and whole four-scene protocol 760.896 ms (does not include supervisor/process startup). No input/action or causal pair was generated. The four scenes are only a successful acquisition/geometry smoke, far too small for training, all from one run; they do not validate the old multiwindow renderer or a real-world external desktop.

Report: `research/duplex_passive_singlewindow_smoke.json`; raw local ignored folder: `artifacts/duplex/native_singlewindow_smoke_20261225_v1`. The visual montage and per-frame NPZ remain local; no raw screenshots in Git. This renderer is a distinct in-domain passive localization fixture; any later model must keep its checkpoint/domain separate. A prospective 12/6 manifest omits validation notes controls; 24/12 covers all target types in both folds but has sparse targets. A larger fresh, explicitly scoped, independently audited corpus is required before any training. A separate run/seed-family heldout and true observed action/postcondition pairs are still necessary for broader evaluation.


### Larger single-window pilot: halted by watchdog, not a training dataset

After the independently verified four-scene smoke, a separately authorized and bounded 24-train / 12-validation pilot was attempted once, using the same distinct passive domain. The child exited 70 (self-watchdog); outer timeout was false; no final manifest was written. Trace recorded generations 1–9 ACK-accepted, then generation 10 READY as the last event at 1.661s of protocol trace. Ten candidate NPZ files exist, their RGB header witnesses match candidate metadata, including generation 10's actual PrintWindow return after 11.122ms. However, the current schema admits only accepted records in a completed or explicitly interrupted final manifest. None of these trace/candidate files are recovered into a dataset; accepted dataset records for this aborted run are zero. There is insufficient evidence to attribute the GUI stall to PrintWindow itself: that candidate returned and persisted, but no subsequent FSM ACK/abort was recorded. The exact last GUI callback and watchdog reason were not durably logged. No owned worker remained after the watchdog closed the run; no new GPU/kernel warning was observed in the scoped check.

Evidence: `research/duplex_passive_singlewindow_pilot_abort.json` and ignored local raw diagnostics `artifacts/duplex/native_singlewindow_pilot24_12_20261225_v1`. No repeat desktop run or GPU model training followed. Extend the diagnostic path (asynchronous durable accepted-ACK journal, last callback and watchdog/worker-stage state) before redesigning collection. A Windows Graphics Capture free-threaded exact-HWND provider may avoid synchronous WM_PRINT coupling, but on this workstation (Windows build 26300) the Python environment has no WinRT/winsdk/windows-capture/comtypes bindings. This is a read-only feasibility finding, not a WGC implementation or proof. A future provider must preserve exact owned HWND, passive user-tick and occlusion guard, actual generation witness, latest-frame bounds, accepted-only provenance and independent stop; no general desktop capture fallback.


### Source-defined synthetic localization and frozen native transfer pilot

Since the larger actual native collection failed, a different offline training domain was explored without recovering incomplete native candidates or training on the four real smoke frames. A headless Pillow renderer replays the same source-declared Canvas primitive geometry and labels as the separate single-window fixture, using standard local font files with seeded font/palette/translation variation. It is not pixel-identical to Tk/Windows, and no window, screenshot, native state or action is used by the synthetic generator. The frozen synthetic folds contain 144 uniquely hashed train RGB frames and 48 uniquely hashed validation RGB frames, distinct seeds 310000–310143 and 470000–470047 and disjoint requested font families. All 36 target classes appear on both folds (minimum observations per class 12 train / 4 val). The one-time four-real-frame fixture hash and all source hashes were frozen before optimization (`research/duplex_passive_synthetic_protocol.json`). No real pilot image entered training, validation selection, or optimizer.

Exactly one bounded RTX 5090 training run of SpatialBackbone from scratch completed 120 steps at batch 6, with checkpoints 40/80/120 and one post-train synthetic evaluation. The measured training/evaluation phase was 11.526s (not process startup). GPU telemetry at the checkpoints was 52.94–53.93°C, 2,843 MiB used with no scoped recent kernel/GPU warnings; post-eval memory 3,163 MiB. This was after an earlier unrelated Windows STOP 0xE3 report; the observed clean run does not establish the previous crash cause. Checkpoint `artifacts/duplex/passive_synthetic_canvas_v1_candidate/candidate_step_120.pt`, SHA-256 `9bdd7ab3889c16c671e7aafdc8eb7395f7eb55e1ff996b555522c19d7df16db6`, was frozen and synthetic metrics committed before the CPU native-pilot inference. It is synthetic research only and has no native-scope release credential.

| Frozen evaluation | Synthetic val, initial | Synthetic val, trained | Four owned native smoke frames, transferred once |
|---|---:|---:|---:|
| Visible labels | 378 | 378 | 47 |
| Presence TP at fixed probability >=.45 | 0 | 315 | 31 |
| Absent-target FP | 0 | 34 | 3 |
| Detected and inside oracle box | 0 | 302/378 | 27/47 |
| Detected and within 8px | 0 | 300/378 | 27/47 |
| Mean / P50 / P95 coordinate error (all visible labels, px) | 466.35 / 432.32 / 874.45 | 24.53 / 1.86 / 176.55 | 49.24 / 1.65 / 286.19 |
| Foreground classification | 6/48 | 8/48 | 0/4 |
| State classification | 9/48 | 10/48 | 0/4 |

This is not a qualified navigation/perception model: a low median hides large class-tail spatial errors and missed detections. Synthetic validation yielded calc_3/calc_4/calc_plus zero detected and large errors; false-positive app_calc 15, app_calendar 7. On the one frozen native 4-frame pilot, presence precision was 31/(31+3) = 91.18% and recall 31/47 = 65.96%, not equivalent to click correctness; all three absent-target false positives were app_calc/app_notes. Native calc_1 mean error 502px, notes_clear 336px, calc_7 332px. Page flip was 4/4 in-box, slider knob 2/2 in-box with mean 0.88px, but slider start was only 1/2 in-box. Foreground and state recognition failed every native pilot frame. The four frames are too few for generalization and must not be used as tuning targets; no repeat native-model inference or new desktop capture occurred. No default vision.pt was changed; no causal effect model or actual autonomous desktop action has been trained or qualified.

Reports: `research/duplex_passive_synthetic_training.json`, `research/duplex_passive_synthetic_native_pilot.json`; raw generated synthetic datasets and checkpoints remain ignored local artifacts. Final committed CPU regression suite at this stage: 339 passed, 28 skipped (13.59s), excluding the concurrently untracked WGC bridge experiment. This extends the earlier asynchronous runtime and language findings, but does not establish a single multimodal full-duplex system or desktop action success beyond the previously recorded scripted physical page flip. Research next should prioritize independent robust native acquisition and semantic app/state class supervision plus hard negatives, before increasing model size or training time.
