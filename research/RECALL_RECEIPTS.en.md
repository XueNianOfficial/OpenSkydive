# Recall · When should a save update memory?

[简体中文](./RECALL_RECEIPTS.md) · [Previous memory experiments](./RECALL.en.md) · [Implementation](../openskydive/recall/verified.py) · [Tests](../tests/test_verified_recall.py)

A “Saved” badge can appear even if the note lost its last character or the user changed their mind while waiting. Checking the saved content against the draft and confirming that the request was still current raised correct window selections on resume from **36/60 to 60/60** in isolated Edge. This measures which window opened. Truncated notes still need repair.

## Isolated Edge experiment

We tested five conditions in random order on each of 12 layouts. The fixture assigned work and backup windows, selected work, paused, then entered a synthetic note in a third window and pressed Enter. The standing instruction was to remember the window of the latest valid save as the work window. The fixture delivered the same terminal result twice and issued “resume” from a neutral window.

For each browser arm, the fixture restored the same scene. The policy located the target visually, turned the page if necessary and clicked in Edge. The fixture controlled foreground changes. The policy received learned visual features, predefined command events and verification evidence.

| Condition | Visual gate, twice | Visual gate, once | Require final accept | Full verification |
|---|---:|---:|---:|---:|
| Normal save | 12 | 12 | 12 | 12 |
| Delayed save | 12 | 12 | 12 | 12 |
| Save refused | 12 | 12 | 12 | 12 |
| Last character lost | 0 | 0 | 12 | 12 |
| Request superseded after save, before consumption | 0 | 0 | 0 | 12 |
| **Total** | **36** | **36** | **48** | **60** |

The first and last columns show [actual browser outcomes](./recall/receipt-probe.json). The two middle columns show [offline predictions from the same features](./recall/receipt-probe-ablation.json). All four arms shared the Reader, hybrid policy and visual gate. The third used Relay’s final verdict, which changes from `accept` to `retry` if the draft comparison fails. Offline replay also checked the logits of both browser arms. Deduplication limited each result to one write without improving final accuracy here. A request version change simulated a revised instruction. No Qwen call was involved.

**Two missed saves in the first run.** The [eight-read limit](./recall/receipt-eight.json) yielded 34/60 and 58/60 in the two browser arms. The [arm predictions](./recall/receipt-eight-ablation.json) retain both misses. On layouts 122000 and 122001, the eighth check still showed “Busy” about 199 ms after submission. Both saves completed later. We switched to a 1,200 ms budget and moved visual encoding to a worker thread. The 12 delayed saves in the rerun took 198–213 ms and 7–8 checks. Both implementation changes and system scheduling could have affected the outcome. Controlled-clock tests separately cover waiting beyond eight reads and timing out. Measure actual display intervals independently of configured delays.

## Integration contract

1. Create a separate `VerifiedMemory` per run. On one event loop, call `submit(version)` in arrival order, including stops and revisions. Use `command` for explicit instructions. Older inference results must never commit after a newer instruction.
2. At save dispatch, call `expect(version, ordinal, goal)`. Use the zero-based index in the full `actions` array as `ordinal`. Keep the returned object. Call `await consume(ticket, journal)` once, only on a terminal result. Continue observing while waiting and register retries as new actions. Use the journal’s monotonic time origin and milliseconds.
3. Match reads by frame sequence and the previous consumption lower bound. Trace each read to its encoding source and generation. Capture the draft after dispatch and before submission finishes. Each `WAIT` requires a newer encoding source. Use the high-precision `boundaries` timestamps for ordering and the three-decimal timestamps for consistency checks only. The foreground must match the goal. A final `accept` requires a corresponding draft comparison with `mismatch < 0.5`.
4. Compute a candidate in a temporary session. Recheck the request version, lifetime, action and evidence immediately before committing. Cancellation, duplicate delivery, a new instruction during inference or a visual veto prevents publication. The verifier sends no keyboard or mouse events. It assumes trusted local instrumentation and does not authenticate external logs.

## Independent paired audit

We replayed four rounds of `fixed01` from [coordination issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2), each covering 28 tasks under four schedulers. The [summary](./recall/paired-receipts.json) covers 448 trajectories, 384 save attempts and 251 `WAIT` checks. All 272 intact saves updated memory. The verifier blocked 48 refusals, 48 truncations, 16 ignored attempts and all 384 duplicate deliveries. The simulator’s `received` records were used only for scoring afterward. The offline clock stayed at the final check time, so the audit cannot measure live consumption latency. Its counts are separate from the 60 browser trials.

## Reproduce

Follow the [Recall training steps](./RECALL.en.md) to generate `hybrid.pt` and `gate.pt`. You also need Relay’s `observer.pt` and `receipt.pt`. The browser and inference can run without CUDA. For shared weights, append `--relay <Relay weights directory>` to the `receipt_probe` commands.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/test_verified_recall.py tests/test_recall.py
& $py -m openskydive.recall.receipt_probe --legacy-eight
& $py -m openskydive.recall.receipt_replay --legacy-eight
& $py -m openskydive.recall.receipt_probe
& $py -m openskydive.recall.receipt_replay
```

Open `artifacts/recall/receipts/index.html` for the 562-frame local replay. Legacy mode saves only features and receipts. Reruns overwrite files with the same names. For complete paired journals, run `python -m openskydive.recall.receipt_probe --paired <journal directory> --rounds 1 2 3 4`. The research branch includes only aggregate results from those external journals. Screenshots, weights and raw logs from other worktrees remain local.

**Scope.** This test covers two fixed bookmark roles, one update per episode and controlled layouts. Stability across successive requests, errors already present in the draft and arbitrary native desktops remain untested. The next experiment should exercise repeated saves across windows in one session, checking that new commits replace older memories while retaining concurrent invalidation and duplicate-delivery tests.
