# Run a single synthetic drag with timed Chinese messages

[中文](REVISION_LANGUAGE_CLI.md) · [CLI](../openskydive/revision_memory/language_cli.py) · [Queue comparison](REVISION_LANGUAGE_BURST.en.md) · [Preview study](REVISION_LANGUAGE_FAST.en.md)

Run one local inference chain without capturing a desktop or issuing OS input. The mixed-duration M2 memory processes synthetic RGB frames in timestamp order, retaining two frames. The foreground controller steers a held copy. A background Qwen3.5-4B worker receives one to three complete replacement instructions at scheduled wall-clock times. There is no answer key in the runner.

## Four measured examples

The [anonymized trace](revision_evidence/language_cli/suite.json) uses one scene, seed 73000, `--suite --swap`, and the wait default. M2 retained zero-based frame indices 9 and 18, displayed as frames 10 and 19 in the replay. Its two readings were left then right. The cards subsequently swapped.

The single redirect and burst ended on the original right card, now on the left, at 450.36 and 650.48 ms. The burst dropped an unstarted cancellation. In the spaced sequence the system sent cancel at 501.43 ms. The replacement arrived at 552.01 ms, before cancellation took effect at 600.83 ms. Correctly decoding the new destination at 706.87 ms could no longer rescue the drag. The hold then cancel example settled at 600.27 ms.

CPU checkpoint loading took 16.60 ms. Starting the semantic worker took 17.96 seconds, with another 15.37 seconds for three warm-up calls. Median / maximum was 2.43 / 10.18 ms for 96 memory writes and 1.09 / 11.23 ms for 64 single-controller calls. These examples illustrate timing and do not estimate a task success rate. Recheck relative timing, version and command consistency using only the standard library.

```text
python -m openskydive.revision_memory.language_cli_check
```

## Run

Restore the local M2 checkpoint and manifest (`artifacts/memory/mixed/49201.pt` and `trained.json`), the full controller and its manifest (`artifacts/control/locked_731229/full.pt` and `train.json`), and the local Qwen3.5-4B directory. The runner checks both trained checkpoint hashes. Set `--model` to the offline directory if it is outside the default `models/Qwen3.5-4B`. No weights are downloaded. The real text service requires an NVIDIA GPU and checks available resources before loading.

```powershell
python -m openskydive.revision_memory.language_cli --preset burst --swap
python -m openskydive.revision_memory.language_cli --suite --swap --out artifacts/language/my_suite.json
```

Use an unused output name. Omit `--out` for console output only. To provide scheduled messages on a UTF-8 pipe with PowerShell 7, run

```powershell
'[{"at_ms":100,"text":"请放到第二次发亮的卡片上。"},{"at_ms":325,"text":"暂停拖动，按住鼠标别松开。"}]' | python -m openskydive.revision_memory.language_cli --stdin --history rl
```

Specify one to three messages ordered by integer arrival times from 0 through 750 ms. Each message has at most 256 characters. The entire UTF-8 JSON array is capped at 8 KiB. The scheduler reads the plan once, then delivers each replacement at its clock time. Each request must be self-contained given the initial drag context. Neither the report nor the console prints the submitted text. Shell history may retain commands.

The default policy sends WAIT until the latest intent arrives. Earlier unstarted requests can be dropped. A forward pass already underway runs to completion but cannot restore an old intent. Optional `--preview rule` and `--preview learned` can cause unwanted early motion. The learned option also requires the three L3 checkpoints. The CPU-only `--mock` always predicts the second flash after a fixed delay and cannot test language accuracy.

## Read the output

The default history is `lr`, with the left card illuminated first. The alternatives are `ll`, `rl` and `rr`. The default scene seed is 73000. With `--swap`, the two cards exchange positions during the drag.

The report records loading, warm-up, history writes, selected frames, direction readout and per-decision timing. Each 50 ms slot lists raw proposal, guarded command, dispatch, latest and adopted version, delayed effect and position. The deadline at 800 ms is reported separately from the final state after queued commands settle. `latest_unadopted` and `terminal_in_flight` identify two different unfinished states. `location` identifies the original card, 0 for left or 1 for right, with −1 for a miss and null when no drop occurred. `offset` is the physical position relative to center in six-pixel steps. A swapped card can end on the opposite physical side.
