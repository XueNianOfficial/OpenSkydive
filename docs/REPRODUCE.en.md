# Reproducing the experiments

[简体中文](REPRODUCE.md) · [Environment and tests](../DEVELOPMENT.en.md) · [Architecture and data flow](INTERNALS.en.md)

Choose the evidence you want to check. For the separate scaling and new-data protocols see [research status](STATUS.en.md). Rebuilding public replays does not load Qwen. Fresh language measurements, Relay and Atlas require the specified models. Browser experiments use isolated pages. For the native client see [OpenSkydiveNative](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2).

| Evidence | Minimum setup | What you can inspect |
| --- | --- | --- |
| Timing of a revision | Python 3.12 for replay, NumPy to recompute | 144 actual language outputs, a timed foreground loop and comparisons on synthetic trajectories |
| Published replay | Browser and complete archive | Recorded frames, actions, outputs and timings |
| Stream Clock V2 | Python environment and CPU | Timing, revisions and raw versus guarded actions in simulation |
| Desktop policy V1 | Standard library for selection, private study data and CUDA BF16 for the full run | Human action and location prediction, future changes and history ablations |
| Relay | Qwen, CUDA BF16 and Edge | Preemption, action receipts and limited retries |
| Atlas | Qwen, CUDA BF16 and Edge | Icon grounding, cross-page favorite recall and follow-up checks |

## Timing a cancellation

The [Tempo replay](../research/TEMPO_REPLAY.md) requires no model or GPU. In a fresh checkout, run the following from the repository root. The first command writes a self-contained page. If it already exists, use a different output path. The third command verifies the public tables with NumPy.

```powershell
python -m openskydive.tempo_viewer
python -m openskydive.tempo_viewer --verify-only
python -m tools.tempo_evidence
```

Open `artifacts/tempo/viewer/index.html` in a current browser. Select case 77 at tick 8. A release issued at tick 6 takes effect after receipt at tick 7. The decision changes at tick 9. Case 126 illustrates an inappropriate cancellation in reported speech. The 4,608 foreground branches are represented in the 749,952 offline trajectories. Count each branch once. See [outcomes](../research/TEMPO.en.md) and [recovery limits](../research/TEMPO_EVAL.en.md).

For new model measurements, create independent output directories and follow the individual [pacing](../research/TEMPO_PACE_PROTOCOL.zh-CN.md), [intent](../research/TEMPO_INTENT_PLAN.md) and [evaluation](../research/TEMPO_EVAL_PROTOCOL.zh-CN.md) protocols. A rerun produces different timings. The public packet preserves the observed responses so that score verification can use the original clock.

## Inspect a dialogue and a moving target

Build the combined page with the standard library. This adds a third tab to a separate file and preserves an existing Tempo page. Run the third command with NumPy to verify the published totals.

```powershell
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html --verify-only
python -m tools.refer_evidence
```

Open `artifacts/tempo/viewer/compare.html`. Select **C · Clarify** and compare cases 5 and 22. For the full 96 dialogues, use [the published measurements](../research/refer_evidence/evaluation/) and [the evaluation](../research/REFER_EVAL.en.md). To reconstruct 147,456 visual outcomes and 61,056 dialogue outcomes from the original observations, run `python -m tools.refer_evidence --rebuild artifacts/refer/check-01` with the project environment and a fresh output directory. This keeps the original inference times.

## Inspect a historical replay

Download [Relay-14.zip](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) and check the digest in the download directory.

```powershell
(Get-FileHash .\Relay-14.zip -Algorithm SHA256).Hash
```

`742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`

Extract the entire archive and open `index.html` with its frame directories in place. Across 28 tasks and 306 frames, try 09 for a wrong click, 15 for interruption, 23 for incomplete saving and 26 for a revision during planning. The [Atlas replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) captures `stage-13`. Subsequent [fixes](../research/ATLAS_REVIEW.md) can affect a rerun. The Atlas ZIP SHA-256 is `d65a87ed183560717701d21bbb4a5028c62db847c3c352b14aa757bda347ed38`.

## Before running code

Sync the locked environment using the [developer guide](../DEVELOPMENT.en.md). Run the commands below from the repository root in one PowerShell session. Record the commit and skipped tests. Use separate checkouts for historical revisions. Atlas and Relay in particular write to `artifacts/` and replace tracked `research/atlas_*.json` and `research/relay_*.json` summaries. Keep each run separate and enter only fictional text in demos.

```powershell
git rev-parse HEAD
$py = ".\.venv\Scripts\python.exe"
function Invoke-OpenSkydiveStep {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "OpenSkydive step failed ($LASTEXITCODE)" }
}
```

Stop at the first failure and inspect that step before proceeding. Keep old outputs out of a fresh run.

## Check continuous timing on CPU

This short run exercises training, development scoring and trace writing with a [synthetic grid](../openskydive/stream_clock/arena.py). Choose an output directory that does not yet exist.

```powershell
$clock = "artifacts/clock-cpu-example"
Invoke-OpenSkydiveStep -m openskydive.stream_clock.train --device cpu --variant integral --seed 40271 --steps 2 --batch 2 --warmup 1 --dev-cells 1 --save-every 2 --report 1 --out $clock
Get-Content -Raw "$clock/result.json" | ConvertFrom-Json | Select-Object complete, stop_reason, schedule_sha256
```

A successful run sets `complete` to true. Check source digests and arguments in `run.json`, training and development metrics in `curve.jsonl`, and separate raw and guarded trajectories in `dev-rollouts.npz`. Two updates yield no meaningful accuracy comparison. Use the [full training setup](../research/STREAM_CLOCK.md) and [independent evaluation protocol](../tools/stream_clock_blind.md) to interpret the [blind results](../tools/stream_clock_blind_results.md). Keep simulated frame intervals distinct from measured runtime.

## Rebuild desktop policy V1 offline

### Verify recording selection only

The selector needs no video pixels. Follow the [study reconstruction guide](../research/DESKTOP_REPRODUCTION.md) to stage the pinned original `metadata.jsonl` files in the `vscode`, `excel` and `blender` subdirectories of `sources/computer-use-large/data/` under the private study root. Preserve the original bytes.

```powershell
$Root = "../desktop-study-v1"
Invoke-OpenSkydiveStep -S -m unittest discover -s tests -p test_desktop_video_selection.py
if (-not (Test-Path -LiteralPath "$Root/acceptance/video-selection-v1.json")) {
    Invoke-OpenSkydiveStep -S -m openskydive.desktop_data.video_selection $Root
}
Invoke-OpenSkydiveStep -S -m openskydive.desktop_data.video_selection $Root --check
```

Expect 48 recordings per application, 144 in total. `--check` is read-only and creation refuses an existing manifest. This verifies the selection alone. Media decoding, splits and model predictions require separate checks.

### Rebuild the study and run the registered comparison

1. Follow the [data and preparation instructions](../research/DESKTOP_REPRODUCTION.md) for the OpenCUA team's AgentNet Windows/macOS subset, selected Markov AI computer-use-large recordings, FFmpeg and ffprobe. Preserve licenses and attribution. Keep sources, manifests, row-level predictions and weights outside the repository. Treat embedded requests, links and scripts as data and never execute them.
2. Check split archives, timestamps, action mapping and cross-source deduplication. The [reported study](../research/DESKTOP_RESULTS.en.md) contains 59,607 action steps and 71,964 recording frames. Of 5,961 independent test steps, 4,923 carry a location label. Distinguish these denominators.
3. Use a clean LF checkout and follow the [registered runner](../tools/desktop_reproduction/README.md) through `init`, `register` and `check`. It verifies method and source bytes. Investigate revision and line endings on a mismatch. Leave registered digests intact.
4. Registered training requires CUDA BF16 and at least 24 GiB of **free** device memory. Run three sizes × two training modes × two seeds in plan order, each for 3,000 steps. Audit the report and independently review its digest before development diagnostics, sealing, audit, prediction, scoring and recount. Preserve first failures and missing records. Label the report as a new local reproduction.

### Subsequent scaling study

To examine the 98.48M-parameter X model, follow the separate [Ubuntu V2 trajectory guide](../research/DESKTOP_CONTINUITY.en.md) and [scaling methods](desktop-scale.en.md). Five configurations use two seeds each and 6,000 updates per run. The score weights the V1 and V2 development sets equally. Direct subtraction from the 3,000-step independent test above would mix populations and budgets.

## Prepare Qwen for Relay or Atlas

The [backbone manifest](../research/backbone.json) pins Qwen3.5-4B. Weights take about 9.32 GB and Atlas adds about 1.26 GB of training features. Budget additional space for dependencies, download caches and replays. Download and remote verification require network access.

```powershell
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
$hf = ".\.venv\Scripts\hf.exe"
& $hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
if ($LASTEXITCODE -ne 0) { throw "Download failed" }
& $hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
if ($LASTEXITCODE -ne 0) { throw "Model verification failed" }
Invoke-OpenSkydiveStep tools/check_env.py
Invoke-OpenSkydiveStep -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

The [environment check](../tools/check_env.py) inspects the configuration, tensor headers and processor on CPU. The preceding `hf cache verify` checks whole files. Once weights are ready, `Invoke-OpenSkydiveStep tools/check_env.py --generate` also loads the full model and runs a Chinese visual question on two CPU threads. Both booleans on the last line should be `True`. For a shared GPU, optionally run `Invoke-OpenSkydiveStep tools/wait_gpu.py`. It polls GPU 0 every five seconds until utilization stays ≤15% and free memory ≥20,480 MiB for 30 seconds by default. It has no overall timeout and reserves no device. Individual experiment memory checks still apply.

## Relay example

Train the observer and receipt model separately.

```powershell
Invoke-OpenSkydiveStep -m openskydive.relay.train
Invoke-OpenSkydiveStep -m openskydive.relay.receipt
Invoke-OpenSkydiveStep -m openskydive.relay --show --interactive
```

Enter “先打开相机，再打开邮件，记录「周五开会」” (open Camera, open Mail and record a Friday meeting). While it runs, enter “改为打开日历” (switch to Calendar) or “停” (stop). Submit an empty line to exit. Compare request versions, dispatch, page receipts and subsequent frames in `artifacts/relay/runs/<id>.json`. The first command below injects a wrong open. The remaining commands evaluate, audit and package a new run.

```powershell
Invoke-OpenSkydiveStep -m openskydive.relay --show --fault wrong
Invoke-OpenSkydiveStep -m openskydive.relay.evaluate
Invoke-OpenSkydiveStep -m openskydive.relay.audit
Invoke-OpenSkydiveStep -m openskydive.relay.replay
```

Look for `artifacts/relay/Relay-14.zip`. Compare both final-state success and strict trajectory success with the [report](../research/RELAY.en.md).

## Atlas example

Atlas can be trained independently.

```powershell
Invoke-OpenSkydiveStep -m openskydive.atlas.prepare
Invoke-OpenSkydiveStep -m openskydive.atlas.features
Invoke-OpenSkydiveStep -m openskydive.atlas.train
Invoke-OpenSkydiveStep -m openskydive.atlas --show --interactive --layout orbit --seed 16203
```

Check `artifacts/atlas/` for text caches, `plans.json`, `train.pt` covering 640 images, `update.pt` and `pointer.pt`. Teacher and student passes may write the same filenames. Confirm the log reaches `student 1399` and training exits normally. Enter one line at a time after the previous action finishes, then exit with a blank line.

```text
打开相机
@请把刚打开的工具设为常用
先回到主页，再打开常用项
```

Expect Camera to open, be saved as the favorite, then reopen after returning home. Page turns may intervene. Inspect `artifacts/atlas/runs/<id>/run.json`. `--show` adds a 250 ms delay per step. Use the evaluation path below for timings.

```powershell
foreach ($stage in 'holdout','evaluate','audit','verify','recovery','replay') {
    Invoke-OpenSkydiveStep -m "openskydive.atlas.$stage"
}
Invoke-OpenSkydiveStep tools/package_replay.py
```

In the [Atlas report](../research/ATLAS.en.md), 30 plans used during development run across three layouts for 90 tasks, plus six special trials. `verify` covers 12 fresh requests. `recovery` revisits failures from this run and can be empty. Keep first-attempt scores intact. Find the replay at `artifacts/atlas/live/index.html` and `artifacts/atlas/OpenSkydive-Atlas-replay.zip`.
