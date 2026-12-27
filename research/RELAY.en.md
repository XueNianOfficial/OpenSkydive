# Stage 14 · Relay

**[Download the offline replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip)** · [Release notes and SHA-256](https://github.com/XueNianOfficial/OpenSkydive/releases/tag/stage-14)

[中文完整报告](./RELAY.md) · [Source](../openskydive/relay/) · [Trial logs](./relay_results.json) · [Paired comparisons](./relay_audit.json)

Relay runs an isolated 960 × 576 Edge desktop with 12 tools on two pages, movable layouts, per-window notes and unrelated visual updates. The browser receives mouse and keyboard events. The simulator can refuse, ignore, delay or misroute actions and truncate saved text. The policy receives RGB screenshots. Only training and evaluation use the simulator's labels and event log.

![Browser trial and concurrent work intervals](../docs/relay.png)

## Architecture

A frozen local Qwen3.5-4B publishes validated tool names at separators while it continues decoding the plan. A separate worker captures and encodes the latest screen. A single writer serializes actions and checks for cancellation before dispatch and before pressing Enter. Existing clicks cannot be recalled. A suffix of the form `记录「text」` supplies literal note content. The executor saves only after validating the complete plan. This interface implements a limited grammar.

The [reader and effect model](../openskydive/relay/model.py) use a dense 30 × 18 grid of launcher, foreground and status predictions. A small MLP compares before and after evidence for the requested target and predicts accept, wait or retry. Its synthetic supervision mainly tests the postcondition. A [second convolutional model](../openskydive/relay/receipt.py) compares the rendered draft and saved view to catch visible corruption even when the page reports success. The [runtime](../openskydive/relay/runtime.py#L214-L230) changes the verdict to retry at a mismatch probability of 0.5 or above. The model cannot detect an error already present in the draft. See [training](./relay_training.json) and [content validation](./relay_receipt.json).

A [supplementary source review](RECEIPT_VISIBILITY.en.md) explains how a note can be truncated while the field retains the full text. It also describes a trailing-space case that still needs measurement.

## Results

178 runs on an RTX 5090, randomized mode order within each task, one run per combination. The queued control uses only the ten interruption tasks. Time starts at request submission and includes retries and new instructions, ending when the last request finishes. It excludes model loading and browser startup. Failed runs are included in wall time.

| Variant | Completed | Strict | First dispatch P50, ms | Wall P50 / P95, ms |
|---|---:|---:|---:|---:|
| Full pipeline | 28/28 | 23/28 | 520 | 1,361 / 2,247 |
| Serial, on-demand frames | 28/28 | 23/28 | 544 | 1,090 / 2,021 |
| Continuous vision, wait for full plan | 28/28 | 23/28 | 992 | 1,761 / 2,480 |
| No verification | 15/28 | 15/28 | 542 | 1,443 / 2,035 |
| Pixel difference | 16/28 | 16/28 | 532 | 1,515 / 2,563 |
| Learned effect without draft comparison | 25/28 | 23/28 | 631 | 1,454 / 2,380 |
| Queued replacements | 0/10 | 0/10 | 536 | 2,552 / 3,130 |

Strict scoring penalizes two unwanted focus changes and three corrupted writes, even after recovery. The full system corrected all five. It dispatched zero stale actions after replacements versus 29 for the queue. Among eight replacements requiring a new action, median response time was 767 ms for the full system and 435 ms for serial. The other two requests were stops.

Host-side vision, language and action intervals overlapped in 26/28 trials. These intervals include scheduling and device waits. They do not establish simultaneous GPU kernel execution. Parallel execution finished earlier than serial in only 9/28 pairs, with a median paired difference of +232 ms. Load varied substantially during testing. These measurements apply to the fixed synthetic task suite.

## Reproduce

Follow [the Windows environment and backbone setup](../docs/REPRODUCE.en.md) in this working tree. Atlas training is optional. Relay uses its own observer and receipt checkpoints.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m openskydive.relay.train
& $py -m openskydive.relay.receipt
& $py -m openskydive.relay --show --interactive
& $py -m openskydive.relay.evaluate
& $py -m openskydive.relay.audit
& $py -m openskydive.relay.replay
```

Use synthetic input. Session logs record prompts and notes. Full evaluation overwrites the local benchmark and replay files. Extract `artifacts/relay/Relay-14.zip` and open `index.html` for offline playback.
