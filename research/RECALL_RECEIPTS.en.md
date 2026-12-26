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

We audited both archives from commit `0854840` associated with [coordination issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2). Each of the 28 fixed tasks and 12 held-out tasks ran for four rounds under each of four schedulers. We excluded warm-ups. Every intact save updated memory, and the verifier blocked every failed save and duplicate delivery.

| Archive and summary | Trajectories | Save attempts | Memory writes | Failed saves blocked (refused / truncated / ignored) | `WAIT` checks | Duplicates blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [fixed01](./recall/paired-fixed-receipts.json) | 448 | 384 | 272 | 112 (48 / 48 / 16) | 251 | 384 / 384 |
| [heldout01](./recall/paired-heldout-receipts.json) | 192 | 112 | 80 | 32 (16 / 16 / 0) | 133 | 112 / 112 |

Write and rejection counts use save attempts, including retries, as the denominator. We also tested one duplicate delivery per attempt. The held-out suite had no ignored saves, so it provides no evidence for that failure mode. The [original directory audit](./recall/paired-receipts.json) covers the same fixed trajectories and adds no new trials. Both suites are reported separately from the 60 browser trials above. We used the simulator’s `received` records only for retrospective checks. The offline clock stayed at the final check time. These counts cannot measure live consumption latency or overall task success.

## Reproduce

Follow the [Recall training steps](./RECALL.en.md) to generate `hybrid.pt` and `gate.pt`. You also need Relay’s `observer.pt` and `receipt.pt`. The browser and inference can run without CUDA. For shared weights, append `--relay <Relay weights directory>` to the `receipt_probe` commands.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/test_verified_recall.py tests/test_recall.py tests/test_recall_archive.py
& $py -m openskydive.recall.receipt_probe --legacy-eight
& $py -m openskydive.recall.receipt_replay --legacy-eight
& $py -m openskydive.recall.receipt_probe
& $py -m openskydive.recall.receipt_replay
```

Open `artifacts/recall/receipts/index.html` for the 562-frame local replay. Legacy mode saves only features and receipts. Reruns overwrite files with the same names. For a complete directory of fixed-suite journals, run `python -m openskydive.recall.receipt_probe --paired <journal directory> --rounds 1 2 3 4`.

This branch includes only the paired audit summaries. It omits raw archives, screenshots and weights. Copy the two `.jsonl.gz` files from `research/paired/` at commit `0854840` on `research/relay-paired-observations` into your local `artifacts/recall/` directory. The following commands stream the gzip-compressed `openskydive.paired.v1` journals and check manifest order and receipt evidence. They write `paired-fixed-receipts.json` and `paired-heldout-receipts.json` to the same directory. Compare each `archive_sha256` with the corresponding summary linked in the table.

```powershell
& $py -m openskydive.recall.paired_archive --archive artifacts/recall/fixed01.jsonl.gz
& $py -m openskydive.recall.paired_archive --archive artifacts/recall/heldout01.jsonl.gz
```

**Scope.** This memory experiment covers two predefined bookmark roles, one update per episode and controlled layouts. Errors already present in the draft and arbitrary native desktops remain untested. The [follow-up experiment](./RECALL_DENSE.en.md) examines whether new commits replace older memories over repeated updates in one session.
