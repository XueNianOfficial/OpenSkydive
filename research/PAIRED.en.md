# Duplex visual scheduling · paired Relay trials

[简体中文](./PAIRED.md) | English · [Scheduler review](./DUPLEX.en.md) · [Relay release](./RELAY.en.md) · [Source](../openskydive/paired/)

## Four live rounds · 2026-12-26

**Decision: retain the Relay entry point and use regular pacing as an experimental control.** Pacing approximately halved Reader calls at unchanged completion rates on both sets. Priority scheduling helped with briefly displaced icons, but neither its target-region nor its watchdog path fired in either action suite. The evidence does not support changing the default.

**Scope.** Frozen Qwen3.5-4B (BF16), CUDA Reader, CPU Effect and Receipt on an RTX 5090 and headless Edge 159.0.4402.78. Language inference and browser actions ran live. The project's virtual page supplies fictional tasks, rendered screens and injected failures; the actor gets only instructions and RGB. No system desktop was accessed. Transformers used its Windows PyTorch fallbacks for convolution and gated delta updates. Times are P50 / P95 in milliseconds. A first action may be a page flip. Stop measures receipt of the stop command through draining prior work. Replacement latency excludes stops.

| Fixed: 28 tasks × 4 rounds | First action | Replacement to action (32) | Stop (8) | End to end | Reader calls |
|---|---:|---:|---:|---:|---:|
| Relay serial | 319.8 / 677.3 | 183.5 / 523.0 | 17.1 / 29.2 | 628.1 / 1145.3 | 1,220 |
| Relay parallel | 157.7 / 357.1 | 213.1 / 447.9 | 29.8 / 74.9 | 548.4 / 982.2 | 3,950 |
| Paced | 161.5 / 341.1 | 201.5 / 425.9 | 33.7 / 65.3 | 530.4 / 958.9 | 1,972 |
| Priority | 166.2 / 373.1 | 211.3 / 444.2 | 36.2 / 64.2 | 538.1 / 996.5 | 1,969 |

Every arm in every round achieved 28/28 final, 23/28 strict and 10/10 replacements or stops, giving 112/112 final and 92/112 strict per arm. Strict failures consistently occurred on 5 and 8 (misrouting), 22, 23 and 24 (truncation). In `r01-c022-paced` the note `版本 29` initially became `版本 2`. Status indicated a successful save. Draft comparison predicted mismatch 0.999966, then 0.005269 after retry, allowing completion. In `r01-c008-parallel` Search was redirected to Mail. After retrying Search and then opening Mail, the first save was refused and the next succeeded. No obsolete dispatches were issued after invalidation. The 128 interrupted open actions had already been issued and did not wait for validation. Cancellation could not undo them.

| Held out: 12 tasks × 4 rounds | First action | Replacement to action (8) | Stop (4) | End to end | Reader calls |
|---|---:|---:|---:|---:|---:|
| Relay serial | 556.3 / 900.1 | 372.3 / 565.0 | 16.1 / 18.0 | 1045.9 / 1540.2 | 797 |
| Relay parallel | 143.3 / 233.0 | 189.6 / 227.6 | 57.1 / 96.5 | 871.6 / 1138.4 | 2,392 |
| Paced | 141.3 / 221.1 | 179.9 / 200.9 | 63.1 / 68.2 | 854.5 / 1160.5 | 1,260 |
| Priority | 142.5 / 208.8 | 171.6 / 214.4 | 60.1 / 70.2 | 836.5 / 1185.8 | 1,259 |

The held-out suite was scored separately: 48/48 final, 40/48 strict and 12/12 replacements or stops per arm. Strict failures: 103 and 108. Tasks were fixed in advance and include eight visits, repeated targets, self-correction within an instruction, quoted instruction-like data, stops and delays. The renderer and 12-app vocabulary are shared with the fixed suite. Across four rounds every condition occupied each position once per task, covering all 12 directed adjacent pairs. `serial` combines on-demand vision and buffered language. `parallel`, `paced` and `priority` share streaming language, one writer and the verifier. Pacing uses a change gate with a 50 ms busy interval. Priority adds a 25 ms minimum interval, an 8-pixel radius around a predicted target and a 100 ms watchdog.

- **Within-task, within-round differences.** Median paced minus parallel end-to-end latency: −10.269 ms on fixed tasks (faster in 71/112 pairs; 95% interval −23.026 to −4.344 over 2,000 whole-task bootstrap samples), −17.264 on held-out tasks (34/48; −25.580 to −6.536). Priority minus paced: +6.250 (−3.336 to +16.171) and +2.480 (−13.554 to +22.515). These medians of paired differences differ from the difference between arm medians. Repeats are correlated; the intervals describe variation in these tasks. Both pacing variants had worse held-out P95 than parallel.
- **30 ms target.** Fixed paced Reader host 2.351 / 5.195, Reader CUDA events 1.465 / 3.711, capture start to prediction 19.934 / 25.214 (1,955/1,972 under 30 ms), Effect 0.266 / 0.520, Receipt 1.621 / 3.573. Full language decode 264.221 / 612.370. No first or replacement action arrived within 30 ms. CUDA events measure stream intervals including host submission gaps. Kernel concurrency remains unproven. Total calls include work drained on exit; fixed parallel had 3,838 calls before completion.
- **Freshness.** The audit checks original encoding provenance, capture start, generations across dispatch, strictly advancing evidence after WAIT and draft-to-receipt pairing. Paced and priority blocked 97 and 99 attempts to reuse a source on fixed tasks and 43 and 42 on held-out tasks. Every arm had zero accepted stale observations and zero newly issued obsolete actions. Causally valid evidence can still be old: the first action's encoded frame was 161.424 / 341.071 ms old under fixed pacing, over 100 ms in 112/112 trials. Every cache hit matched the encoded RGB byte-for-byte. Dynamic scenes need a separate test.
- **Startup and clock effects.** Warmup is reported separately. Qwen load / first generation: 15,118.666 / 2,989.797 on fixed, 10,277.301 / 2,048.239 on held-out. The Windows Python 3.12 event-loop clock has 15.625 ms resolution and callback traffic affects wakeups. With Relay's nominal 30 ms early replacement, actual fixed medians were 36.412, 14.522, 16.217 and 14.076 ms in table order. The timing difference confounds early replacements, especially comparisons with serial.

### Did the priority branch run during transient changes?

Separate passive probe with **no motor dispatch**. After Qwen published Search as the first target, it continued decoding an eight-step plan. The page changed an activity strip and repeatedly swapped 56×56 patches containing Search and Home. Three layouts, two durations, AB and BA per layout and duration, eight changes per trial. Each timer ran independently. Strict detection requires capture starting after `img.decode()` acknowledgement, matching new pixels, a fresh Reader encode, score ≥0.5 and position within 16 pixels on both axes before the next change. “Pixel ready” also allows capture to begin before acknowledgement, provided that both matching pixels and the prediction return inside the window. This diagnostic cannot authorize dispatch. Acknowledgement is a page protocol boundary; physical display latency was not measured.

| Timer / nominal ms | Actual P50 (paced / priority) | Strict (of 48 each) | Pixel ready (of 48 each) | Reader calls (paced / priority) |
|---|---:|---:|---:|---:|
| Event loop 40 | 30.820 / 28.914 | 1 / 22 | 6 / 39 | 50 / 60 |
| Event loop 75 | 62.532 / 61.148 | 30 / 28 | 48 / 48 | 60 / 60 |
| Worker 40 | 40.579 / 40.546 | 20 / 29 | 26 / 48 | 60 / 60 |
| Worker 75 | 75.502 / 75.510 | 29 / 31 | 48 / 48 | 60 / 60 |

All 192 windows per run fell completely within decode. Each run had 96 target-region and 12 watchdog triggers. At worker-timed 40 ms, pacing missed 28: 22 late and 6 without an eligible encode. All 19 priority misses were timely only in crossing captures, followed by cache hits on unchanged pixels. Similar crossing effects occurred at 75 ms. A claim of 48/48 strict detections would be incorrect. Both timing runs and all misses are retained. Three layouts and repeated swaps of one pair provide limited external validity.

### Records, playback and reproduction

[Smoke](./paired/pilot01.json) · [Fixed](./paired/fixed01.json) / [age](./paired/fixed01-profile.json) · [Held out](./paired/heldout01.json) / [age](./paired/heldout01-profile.json) · [Event-loop probe](./paired/pulse01.json) · [Worker probe](./paired/pulse02.json). Each matching `.jsonl.gz` begins with the environment, model and source digests, design and warmups, then one raw trial per line. Timestamps are milliseconds from first submission, or from observation startup for the probe. `requests` includes versions and invalidation times; `boundaries` marks dispatch and return. Join `reads`, `readings` and `captures` by `seq` and `source`; follow cache entries to the original prediction. `effects` and `receipts` correspond to `actions[].checks` in call order. `decoding` includes raw text, prefixes, publication and cancellation. Note literals reach the executor only.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m pytest -q tests/test_paired_bridge.py tests/test_paired_audit.py
& $py -B -m openskydive.paired.archive --verify pilot01 fixed01 heldout01 pulse01 pulse02
& $py -B -m openskydive.paired.profile fixed01 heldout01
# The following require local checkpoints, an idle GPU and Edge. Choose unused IDs.
& $py -B -m openskydive.paired.run smoke02
& $py -B -m openskydive.paired.run repeat28 --suite fixed
& $py -B -m openskydive.paired.run repeat12 --suite heldout
& $py -B -m openskydive.paired.pulse event02 --timer asyncio
& $py -B -m openskydive.paired.pulse wall02 --timer wall
& $py -B -m openskydive.paired.audit repeat28
& $py -B -m openskydive.paired.pulse_audit wall02
& $py -B -m openskydive.paired.replay smoke02 repeat28 repeat12 event02 wall02 --zip
```

Open `artifacts/paired/<id>/index.html` locally or extract the ZIP beside it. Switch paired arms and events or step through frames with the arrow keys. PNGs are local, deduplicated by SHA-256 of the RGB bytes. Portable archives reproduce task, timing and localization checks; offline probe checks propagate strict labels through identical image hashes. Independent pixel checks need the original PNGs. Before loading weights, sample every five seconds and require 30 seconds with utilization ≤15% and ≥20 GiB free. While resident, check remaining memory and temperature between trials. Board samples can include other processes.

## Intake · 2026-12-26

The isolated worktree starts at `ccc925a`, one handoff document ahead of `main` (`00083e9`). The other worktrees, uncommitted changes, local native client and published artifacts remain in place. All input is fictional and confined to the project's own headless Edge page. System desktop capture, OS input and native training remain paused.

- [Offline checks](./paired/admission.json): dependencies passed. All 738 indexed Qwen3.5-4B tensors were present. The SHA-256 of each full shard matched the local download metadata for revision `851bf6e8`. The report also fingerprints both Relay checkpoints. Recomputing the audit over the 178 released trials reproduced `relay_audit.json` exactly. Local `Relay-14.zip` SHA-256: `742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`.
- First suite: 420 passed, one Motor load failure due to a missing `artifacts/motor/icons.npz` in the isolated copy. Restoring that existing fixture gave 421 passes with CUDA enabled. Model weights and test expectations were unchanged.
- **CPU simulation**: [AB/BA repeat](./paired/cpu-priority.json) of the same 58 frames. Regular scheduling detected 5/10 in each order, priority 10/10. Total fake encoder calls were 22 and 34. The freshness report matched the [previous JSON](./duplex_vision.json) exactly: zero stale reads across 100 boundaries during pacing and another 100 during encoding. The 4 ms encoder is simulated.
- **Pre-change browser smoke with real models**: [eight traces](./paired/pre-change.json). RTX 5090 with frozen Qwen and CUDA Reader; CPU Effect and Receipt. Zero-based cases 8, 14, 22 and 25 ran once each. Original parallel and serial each finished 4/4, 2/4 strict, 2/2 revisions and zero newly issued obsolete actions. End-to-end P50/P95: 810.334/1261.589 and 716.293/1442.074 ms respectively. Case 8 recovered from misrouting and rejection; 22 corrected a truncated save. This small run establishes runnable controls.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B tools/check_env.py
& $py -B -m openskydive.paired.evidence
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

See [setup](../docs/REPRODUCE.en.md). The full suite also needs prior training fixtures. The original partial evaluator replaces `artifacts/relay/relay_results.json`; we ran it once in a clean worktree and archived the result separately.
