# Opt-in stream-priority experiment (Stage 15)

This is an isolated research branch. **No real desktop, native input, trained
model, CUDA or GPU run occurred.** Both default runtime and checkpoints stay
unchanged. The new option is `dataclasses.replace(MODES["duplex_full"],
priority_vision=True)`; none of the default modes opt in.

## Working hypothesis and actual integration

The existing producer already runs `DuplexEyes.produce` continuously, and Qwen
decodes off the event loop. Its 50 ms LLM-active pacing wait does not react to
important new captures; sparse/full-frame delta checks can miss a tiny state
change. A prior schematic ROI+watchdog simulation used an ideal decoder; this
experiment instead drives the **actual** producer through its existing
latest-only feed and encoder interface.

* Runtime sends an epoch-scoped **named target only**, from an already
  released `open` navigation step. A stale request cannot reopen old demand;
  submit/preempt, completion and failure clear it. No oracle coordinates,
  physical action, new action prefix or access to fixture state is involved.
* Vision uses a bounded 17×17 ROI centered on a high-confidence (>= .45)
  location from the last model prediction, or the model-predicted page-flip
  target if the requested icon is off-page. A changed ROI makes a new encode
  eligible earlier; it does **not** give the motor an action position.
* The watchdog schedules a whole-frame encode when nonidentical RGB has aged
  at least 100 ms since the encoded source. Exactly identical frames still
  cache; moving away from an old ROI is caught only when a persistent change
  remains. This is a scheduling target, **not** a hard real-time deadline or a
  guarantee of detecting short/transient changes between sampled frames.
* While Qwen is active, the 50 ms normal interval remains. ROI or watchdog
  demand may advance it to a **25 ms minimum after encoder completion**;
  it cannot encode on every noisy arrival. Explicit causal force-fresh,
  accepted-action boost, or actual language idle keeps the existing exception.
  Latest frames coalesce; no extra inference backlog is created.
* A single passive arrival waiter races the existing pace deadline and wake
  event. This depends on the existing owned continuous feed contract
  (immutable RGB, non-consuming latest frame, passive cancellable get; no extra
  capture). Both tasks are drained on timeout, cancellation and close. It
  never passes a shortened native feed timeout. Noncontinuous/unmarked feed
  uses original pacing; it does not gain extra capture calls.
* The owned feed's existing fault/cleared-latest latch is checked on the
  opt-in path before cache/return, around the async encoder and during pacing.
  A simultaneous wake must not hide a known capture fault. A completed/faulted
  producer or closing stream cannot return an older cached observation, even
  when the feed has no native error latch. Normal passive feed EOF is
  distinguished from encoder EOF. This is not a replacement for
  the capture ownership, native dispatch, focus or physical-input gates.
* Opt-in preemption keeps the LLM-active flag tied to the actual Qwen worker:
  the existing decode lock and flag are retained while an already-started
  thread drains, even after repeated task cancellation. The request's
  cooperative cancellation signal is set, but a non-cooperative thread
  remains busy rather than being declared done or allowing concurrent Qwen
  inference. Existing force-fresh generation and source-time admission remain
  unchanged; no native code or model weights have been edited.

## Reproducible fake-feed measurements

```
python -B tools/duplex_stream_priority_probe.py --balanced --output research/duplex_stream_priority_cpu_probe_faultfix.json
```

AB and BA orders replay the same seed 20261226, fixed 58-frame / 20 ms nominal
schedule, 10 persistent marker changes, 4 ms fake encoder sleep, a target
relocation outside the old ROI and one synthetic motor freshness signal. The
fake RGB pixel reader returns value **and** predicted location directly from
synthetic pixels; the evaluator independently checks both. Synthetic expected
positions and release times are not inputs to priority scheduling.

The first balanced working-draft raw report remains
`duplex_stream_priority_cpu_probe.json` (SHA-256
19e5748eeb594a4460e682225a43179a39e823c08948693f581e948a769a1eb6).
Corresponding raw source SHA-256 at that run:
* streams.py: 9e2f2f33835a2c767da118271f28579a2d13c20033a1daa42ba2d601210078a9
* runtime.py: d3bb4906d9e37f26102d2d78004f7262b3e720139fce9bed6d963267af8b70e0
* probe: 42aa7b74dd5eae6b11328e972c06a73ef01d32385074b3f82775eb50eafcd207

The second report, `duplex_stream_priority_cpu_probe_final.json`, embeds its
exact source hashes for first immutable revision e9958da. The successor
fault-closed worker-read fix repeats AB/BA in
`duplex_stream_priority_cpu_probe_faultfix.json`, with its own exact source
hashes (Windows raw SHA-256 ed704b6e7b9e0d3ffb4bf4ffdbb2c295b0b3d5f4e793cf89e7478d8484eb1261;
Git LF SHA-256 4b075a359ad2a8fe751d8fb04d29ed1aae929618b74adb82ead046cc41e5d6b5).
Keep all three raw results; never relabel the earlier runs.
These are descriptive CPU fake-producer wall-clock outcomes, **not GPU or
desktop performance**. Release-to-new-prediction is observed within each
persistent state's dwell. Unseen values remain null, not dropped from the
recall denominator. Latency percentiles are detected-only; they cannot
constitute a task-wide speedup when recall differs. Report the encoded count,
observed source age (publication-weighted), per-change source seq/age, and
waiter counts with the latency. Two repeats in reversed order reduce but
do not remove host-scheduling/order effects. The synthetic paired test gates
evidence accounting and waiter cleanup, not wall-clock superiority; separate
controlled event tests gate scheduling/freshness decisions.

Further qualification: real owned-window visual calibration and native
interactive benchmark are separate. Native visual state/semantic proof,
independent mode-agnostic outcome observation and actual GPU profiling of
language/vision under the same workload must precede any speed or concurrency
claim. The old independent desktop benchmark remains unexecuted. The
legacy transition labels and current native localization-only model are not
causal action-effect evidence.
