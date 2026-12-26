# Recall · When should a screen observation change memory?

[New names](./RECALL_ALIASES.en.md) · [Dispatch review](./RECALL_AUDIT.en.md) · [Repeated writes and plan changes](./RECALL_DENSE.en.md) · [Verified memory writes](./RECALL_RECEIPTS.en.md) · [简体中文](./RECALL.md) · [Code](../openskydive/recall/) · [Tests](../tests/test_recall.py)

The strongest intervention in this two-bookmark benchmark was controlling when to commit recurrent state. Inference still runs on every frame. Discarding tentative state on frames without a new command improves retention, but misses changes conveyed only by the screen. A separate learned visual write gate addresses one such case.

This CPU experiment branches from `main@00083e9`. It leaves Relay and Duplex unchanged. The policy sees 12 foreground scores predicted from full RGB frames by the frozen Relay Reader and six exact command events plus a blank event. It has no external bookmark table. The benchmark does not measure open-ended Chinese understanding, Qwen decoding, GPU contention or native desktop performance.

## Matched histories

An episode binds the active window to each of two roles. The user selects a role, changes their mind, pauses, rebinds one role, selects again and resumes after distractions. One variant changes a single earlier foreground, another changes a single earlier message. The three share the same final frame and resume command but require distinct answers.

Each column below counts correct final proposals out of 288 trajectories in 96 related triples. The first four columns use [task seed 20402](./recall/paired-20402.json). The final column uses [20403](./recall/paired-20403.json). The subjects and histories overlap across delays. Both sets use the same weights and 12 held-out layouts. Reader identified all 144 foregrounds. Initial investigation used seed 20401.

| Policy | 0 | 16 | 64 | 192 | 192, second set |
|---|---:|---:|---:|---:|---:|
| Frame only | 0 | 0 | 0 | 0 | 0 |
| GRU | 287 | 285 | 276 | 249 | 257 |
| Recurrent Transformer | 288 | 253 | 100 | 25 | 23 |
| Hybrid | 288 | 288 | 267 | 70 | 61 |
| GRU, read-only on blank events | 287 | 287 | 287 | 287 | 288 |
| Transformer, read-only on blank events | 288 | 288 | 288 | 288 | 288 |
| Hybrid, read-only on blank events | 288 | 288 | 288 | 288 | 288 |

Each network trained on the same 900 batches of 32 sequences of length 20, seed 6126. Parameter counts were 3,565, 59,437, 78,349 and 134,221. The Transformer applies a shared [causal block](../openskydive/continuum/policy.py) twice. The hybrid applies a GRU first. Read-only variants share their respective weights and discard tentative GRU and KV updates on blank events. Session length is capped at 256. In the first 192-frame condition the ordinary hybrid solved all three variants in only 1/96 triples. Both read-only attention models solved 96/96. Ignoring distractors does not establish recall across hundreds of meaningful events. Training variance remains unknown.

## Silent changes

The standing instruction is to remember the last successfully saved window as the work window. Each pair differs only in one status badge during the pause. A linear classifier trained on 288 rendered examples from six layouts sees Reader outputs. It may generate a work bookmark update when the screen indicates a save and no explicit command is present. The destination role is fixed by the task. The classifier has no authority to click.

[Results](./recall/silent.json) on six separate layouts were identical at 16, 64 and 192 distractor frames. Command-only writes got 96/96 refusals and 0/96 saves correct per delay. Visual writes got both sides of 96/96 pairs correct. Both variants maintained a wait proposal throughout all pauses. Repeated badges, truncated saves and stale receipts require further testing.

## Isolated Edge check

[Recorded decisions and receipts](./recall/browser.json) cover 18 tasks with 32 distractor frames each, 756 screenshots in total. The fixture drives intermediate scenes. Each policy proposes a target on every frame. Only its last proposal triggers actual browser input, starting from a reset copy of the last scene. Relay locates the button, optionally changes pages, then clicks. The evaluator checks the resulting window and event log. The silent-write gate was evaluated separately.

| Policy | Final click | Paused throughout | Decision P50 / P95, ms |
|---|---:|---:|---:|
| Frame only | 0/18 | 18/18 | 0.297 / 0.500 |
| GRU | 18/18 | 18/18 | 0.354 / 0.618 |
| Recurrent Transformer | 8/18 | 0/18 | 0.939 / 1.334 |
| Hybrid | 18/18 | 18/18 | 0.957 / 1.385 |
| Hybrid, read-only on blank events | 18/18 | 18/18 | 0.868 / 1.266 |

In trial 3 the Transformer opened Mail instead of Favorites. The replay exposes logits rounded to five decimals. Decision timing excludes capture (median 19.974 ms), CPU visual encoding (27.355 ms) and execution. Policy order was fixed. No end-to-end 30 ms claim follows.

## Reproduce

Follow the Windows Python 3.12 and desktop dependency [setup](../docs/REPRODUCE.en.md) on this branch. Tests need no weights. Experiments use `artifacts/relay/observer.pt` from Relay training. To reuse it in another checkout, pass `--reader <path>` to train, evaluate, silent and browser. No Qwen download is needed for these experiments.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/test_recall.py
& $py -m openskydive.recall.train
& $py -m openskydive.recall.evaluate --seed 20402
& $py -m openskydive.recall.evaluate --seed 20403
& $py -m openskydive.recall.silent
& $py -m openskydive.recall.browser --triples 6 --gap 32
& $py -m openskydive.recall.replay
```

Outputs under `artifacts/recall/` are overwritten on reruns. Open `live/index.html` locally. Weights and screenshots stay local. Follow-up studies cover [versioned receipts](./RECALL_RECEIPTS.en.md) and [fixed-size memory under repeated writes](./RECALL_DENSE.en.md).
