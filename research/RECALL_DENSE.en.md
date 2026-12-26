# Recall · Replacing the work bookmark while retaining the backup

[简体中文](./RECALL_DENSE.md) · [Receipt verification](./RECALL_RECEIPTS.en.md) · [Model](../openskydive/recall/delta.py) · [Browser experiment](../openskydive/recall/continuous.py)

Subtracting the old value before writing the new observation helped the policy handle repeated changes. A matched accumulation-only control passed zero full sessions. The Delta update passed 762 of 768 evaluations. Those evaluations cover 256 fixed trajectories repeated with three training seeds. Evidence is limited to two bookmark roles, 12 windows and six command events.

## 1. Retention under repeated writes

The [earlier benchmark](./RECALL.en.md) focused on idle frames. Each new trajectory has 243 steps. The first three bind work and backup, then select work. Each of 48 rounds pauses, processes a save receipt, selects a role, resumes it and switches to the other role. Full success requires all initial proposals, all three waiting proposals per round and both answers in every round to be correct.

- Each group contains 32 pairs. Within a pair only the first backup observation changes. Identical later images, receipts and requests must produce different backup answers.
- Each task seed has two groups. One contains 48 valid saves. The other alternates 24 valid saves with eight refusals, eight truncations and eight superseded saves. The groups share goals and role order. Counting target changes includes the first replacement.
- The [60 source transactions](./recall/receipt-probe.json) cover 12 layouts and nine distinct save targets. Each is checked on its own recorded clock before resampling with replacement. Other observations use frozen Reader features from 12 additional layouts. This offline test does not simulate concurrent clocks or execute new browser saves.
- The policy takes 12 foreground scores and seven one-hot events including a blank. Receipt validation and the visual gate decide whether to generate a work binding. Blank events produce a proposal but discard the candidate state. Ground truth uses content integrity and request validity independently. Labels, step indices and target IDs stay outside the policy. Binding the latest valid save to work is a benchmark rule.

### Results

[Per-step predictions, task order and training traces](./recall/dense.json) · [Weight-free checks](../tests/test_recall_dense_report.py)

| Policy | Parameters | Work / 36,864 | Backup / 36,864 | Work after invalid receipt / 9,216 | Previous target reused / 25,950 changes | Full / 768 |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 59,437 | 35,749 | 2,441 | 8,314 | 2 | 0 |
| Recurrent Transformer | 78,349 | 33,290 | 22,549 | 8,165 | 418 | 2 |
| Hybrid | 134,221 | 30,784 | 9,014 | 7,780 | 1,648 | 0 |
| Additive | 4,297 | 12,380 | 32,560 | 3,364 | 7,440 | 0 |
| Delta | 4,297 | 36,864 | 36,858 | 9,216 | 0 | 762 |

Another 1,698 valid writes repeated the current target and were excluded from the stale-target denominator. Delta passed 250, 256 and 256 trajectories with seeds 6126, 6127 and 6128 respectively. All six errors occurred in mixed sessions for 6126. After a work query the model repeated the work answer when asked for backup. In task seed 30601, mixed trajectory index 4, round 42, the expected pair was A, J and the model returned A, A. We observed no invalid receipts writing the wrong target in these trials.

### Update rule

A GRU processes events and produces a 32-dimensional control state and query q. A learned projection maps an event to a normalized address k and strength β. The value v contains the Reader foreground probabilities. Each step updates an 8 × 12 matrix M, reads at q, then compares the window scores with a separate wait score.

```text
Delta      M ← M + β k (v − kᵀM)ᵀ
Additive   M ← M + β k vᵀ
Readout    [qᵀM, wait(h)] × exp(log_scale)
```

For a unit k and β equal to one, a read at k returns v after a Delta update. Orthogonal addresses remain unchanged. Learned addresses need not be orthogonal and can interfere. Both matrix policies carry 512 bytes of FP32 logical state, 32 + 96 numbers. At the end of an all-valid trajectory, GRU carries 384 bytes, recurrent Transformer 373,248 and hybrid 373,632. This excludes parameters, journal data, storage allocation and framework overhead. Sessions retain the 256-step limit.

All five temporal policies train on identical example orders per seed, with 900 updates on batches of 32 sequences of length 20. The additive and Delta models share parameter count, direct window-channel readout and architecture. Both were trained separately. Other comparisons reflect whole-design differences. A frame-only reference appears in the data for seed 6126 only.

## 2. Changing a request while a save is pending

[Recapture logs](./recall/continuous-fresh.json.gz) · [Reuse logs](./recall/continuous-reuse.json.gz) · [Paired timings](./recall/continuous-latency.json) · [Tests](../tests/test_recall_continuous.py)

An initial pilot with 12 isolated Edge sessions and ten rounds per session opened 240/240 requested windows. It exposed a redundant screenshot between decision and localization. We repeated the 12 layouts with and without that screenshot. Seeds 141000–141011 alternate which condition runs first. Each session resets the desktop once. Bookmarks, page selection and saved notes persist across rounds. The driver focuses save targets, types synthetic notes, presses Enter and supplies pause, selection and resume events. Delta seed 6126 chooses both navigation targets. Relay locates the button visually and issues browser mouse events.

Each arm has 120 saves, 24 per condition with balanced initial roles. All 24 clean and 24 delayed saves updated memory. Each arm blocked 24 refusals, 24 truncations, 24 superseded requests and 120 duplicate deliveries. All 120 rounds passed both queries. Opening the requested windows 240/240 times required 341 mouse clicks, including 101 page changes. The two arms share tasks and are reported separately.

On the first observed WAIT during a delayed save, the driver selects the other role. This revokes the pending write. All 24 changes per arm finished processing before the terminal check. Each original save eventually succeeded in full. None updated memory after revocation. Both requested windows were subsequently reached. The test covers plan changes while waiting. Clicks occur after the terminal check, so interruption of an in-flight click remains untested. Truncated text still needs repair.

Other policies ran offline on the recorded observations, commands and write decisions. Correct proposals per arm were frame 12, GRU 153, recurrent Transformer 232, hybrid 222, additive 129 and Delta 240. We checked the replayed Delta logits against live values. Only Delta controlled the page. The other models' proposal counts cannot establish their closed-loop success rates.

## 3. Timing and the 30 ms target

One CPU inference thread. Policy timing begins with encoded inputs and ends at target selection. Observation to decision includes capture and Reader. Observation to completed click adds localization, any page change, target click, simulator event handling and redraw. Each timer starts within a resume or switch query. Earlier save waits, language generation and native display latency are outside these intervals.

| 240 queries per arm | Recapture P50 / P95, ms | Reuse P50 / P95, ms | Reuse ≤30 ms |
|---|---:|---:|---:|
| Policy | 0.392 / 0.671 | 0.394 / 0.557 | 240 |
| Observation to decision | 26.70 / 33.54 | 26.23 / 30.51 | 221 |
| Observation to completed click | 73.71 / 129.85 | 46.96 / 93.65 | 0 |
| Direct open, 139 | 67.21 / 78.37 | 42.97 / 48.80 | 0 |
| Page then open, 101 | 110.58 / 143.03 | 86.07 / 96.70 | 0 |

Reuse was faster in all 240 pairs. The median of paired savings was 24.13 ms. Subtracting the marginal medians gives a different statistic. The scene was stationary between decision and the synchronous first localization. Page turns always forced a new capture. Only localization changed, so variability in earlier decision timing cannot be attributed to reuse. In the reuse arm, handling the revised selection took 0.31 / 0.48 ms from structured event arrival to state update. Waiting for the first WAIT is excluded.

**End-to-end latency still exceeds 30 ms.** In the reuse arm median capture took 14.38 ms and visual encoding took 11.18 ms. A next experiment could test asynchronous capture with generation checks and revalidate requests just before dispatch, including sudden scene changes and preemption. This experiment did not invoke Qwen, modify the main scheduler or interact with the native desktop.

## 4. Reproduction

Use Windows Python 3.12 with the desktop dependencies. The following checks read the published records without weights or a browser.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/test_recall_dense.py tests/test_recall_dense_report.py tests/test_recall_continuous.py tests/test_recall_continuous_replay.py
& $py -m openskydive.recall.continuous_audit --input research/recall
```

For training and live runs, first run train and silent from [Recall](./RECALL.en.md) and prepare the [Relay receipt weights](./RECALL_RECEIPTS.en.md). With matching Reader and gate hashes, omit `--archive` to use the repository snapshot. Otherwise collect a new receipt probe. Frame counts and timings depend on scheduling.

```powershell
& $py -m openskydive.recall.train_delta
& $py -m openskydive.recall.repeat
& $py -m openskydive.recall.receipt_probe
& $py -m openskydive.recall.dense --repeat --archive artifacts/recall/receipt-probe.json
& $py -m openskydive.recall.continuous --paired
& $py -m openskydive.recall.continuous_audit
& $py -m openskydive.recall.continuous_replay --mode reuse
& $py -m openskydive.recall.continuous_replay --mode fresh
```

For shared weights, pass `--reader <observer.pt>` to train_delta, repeat and dense. Pass `--relay <Relay weights directory>` to receipt_probe and continuous. Outputs under `artifacts/recall/` are overwritten on reruns. Open `continuous-reuse/index.html` or `continuous-fresh/index.html` for frame-by-frame commands, raw outputs, receipts, timings and click feedback. Query images precede clicks. Internal page-turn captures are not saved individually. To repeat the pilot, omit `--paired` and use the default replay mode.
