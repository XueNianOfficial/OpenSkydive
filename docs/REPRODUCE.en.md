# Reproducing Relay and Atlas from an Empty Directory

[简体中文](./REPRODUCE.md) | English · [Project Home](../README.en.md) · [Internals](./INTERNALS.en.md) · [Published Results](../research/ATLAS.en.md) · [Earlier Stages & Scripts](../DEVELOPMENT.en.md)

## Watch the offline replays

Extract [Relay-14.zip](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) and open `index.html` with the frame folders intact. No GPU or model download is required. Among 28 runs and 306 frames, try case 09 for a wrong click, 15 for interruption, 23 for an incomplete save and 26 for a changed instruction during planning.

The [Atlas replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) corresponds to `stage-13`. The commands below use `stage-14`, including the [Atlas fixes](../research/ATLAS_REVIEW.md). Skip cloning if you already have a checkout.

```powershell
Get-FileHash .\Relay-14.zip -Algorithm SHA256
```

SHA-256 `742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`

## 1. Installation and Baseline Tests

The verified setup is Windows x64, Python 3.12, NVIDIA RTX 5090, and Microsoft Edge. [uv.lock](../uv.lock) pins dependencies for Windows AMD64. Install Git, `uv`, Microsoft Edge, and an NVIDIA driver compatible with the pinned PyTorch CUDA build first. Run the commands below in PowerShell; dependency installation and model downloads require internet access, while runtime execution reads exclusively from local disk.

```powershell
git clone --branch stage-14 https://github.com/XueNianOfficial/OpenSkydive.git
Set-Location OpenSkydive
uv sync --locked --extra desktop --link-mode copy
$py = ".\.venv\Scripts\python.exe"
uv pip check --python $py
& $py -m pytest -q -rs tests
```

On a fresh checkout without model weights or cached artifacts, tests requiring trained checkpoints or explicit GPU flags skip automatically. Keep `-rs` to inspect skip reasons. You do not need to run Stages 1–12 before training Atlas.

## 2. Download the Frozen Backbone

[backbone.json](../research/backbone.json) pins `Qwen3.5-4B` to an exact commit. Model tensors take ~9.32 GB; reserve additional space for Python dependencies, download caches, ~1.26 GB of training features, logs, and replays. Neither the repository nor the offline replay package contains model weights.

```powershell
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
$hf = ".\.venv\Scripts\hf.exe"
& $hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
& $hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
& $py tools/check_env.py
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

`tools/check_env.py` checks model config, weight shard headers, and the processor on CPU. Both booleans printed by the final line should be `True`; if CUDA is unavailable, check your driver and virtual environment first. Training and live entry points currently require CUDA and BF16. Record GPU model, free VRAM, and concurrent load with `nvidia-smi`; minimum VRAM requirements have not been benchmarked.

## Run Relay after steps 1 and 2

Steps 3–6 below are specific to Atlas. Relay trains its own visual modules. Back up existing outputs in `artifacts/relay/` and tracked `research/relay_*.json` before rerunning. Use synthetic text as input is logged.

```powershell
& $py -m openskydive.relay.train
& $py -m openskydive.relay.receipt
& $py -m openskydive.relay --show --interactive
```

Try “先打开相机，再打开邮件”, then “改为打开日历” while it runs. Submit a blank line to exit. Run the full evaluation before packaging to populate the screenshots.

```powershell
& $py -m openskydive.relay.evaluate
& $py -m openskydive.relay.audit
& $py -m openskydive.relay.replay
```

The [Relay report](../research/RELAY.en.md) explains scoring and timing. The output is `artifacts/relay/Relay-14.zip`.

## 3. Prepare Data and Train

> [!IMPORTANT]
> From this step onward, scripts write into `artifacts/atlas/` and overwrite tracked `research/atlas_*.json` files. Back up any previous run you want to keep; published baselines remain recoverable from the `stage-13` tag. Wait for each command to succeed before running the next.

```powershell
& $py -m openskydive.atlas.prepare
& $py -m openskydive.atlas.features
& $py -m openskydive.atlas.train
```

| Module | Key Outputs | Completion Signal |
|---|---|---|
| [prepare](../openskydive/atlas/prepare.py) | `text.pt`, `eval_text.pt`, `plans.json` | 12 tools each have 7,680-D language embeddings; train and eval utterances saved separately |
| [features](../openskydive/atlas/features.py) | `train.pt` | First batch feature shape `8 × 12 × 20 × 2,560`; 640 screens processed total |
| [train](../openskydive/atlas/train.py) | `update.pt`, `pointer.pt` | Log prints `student 1399` and exits cleanly; the teacher stage writes the same filename, so file existence alone does not confirm completion |

Training uses synthetic screens and coordinate labels; see source for random seeds and dev splits. Different GPUs, drivers, or inference libraries can shift both training outcomes and measured latency.

## 4. Interactive Verification

```powershell
& $py -m openskydive.atlas --show --interactive --layout orbit --seed 16203
```

Enter these three Chinese commands one at a time, waiting for each turn to finish, then press Enter on a blank line to exit:

```text
打开相机
@请把刚打开的工具设为常用
先回到主页，再打开常用项
```

Gloss: *"Open camera"* → *"@Please set the tool just opened as favorite"* → *"Go back to home first, then open favorite"*.

Expected behavior is opening camera, home, then camera again (with page turns if needed). Referencing favorite before anything is written causes the agent to pause. Clicks go only to the isolated Edge test page spawned for this run, and each session saves timing, trace, and hit logs to `artifacts/atlas/runs/<id>/run.json`. Because `--show` adds a 250 ms visual pause after each action, use the evaluation suite below for timing measurements.

## 5. Evaluation, Ablations, and Packaging

```powershell
& $py -m openskydive.atlas.holdout
& $py -m openskydive.atlas.evaluate
& $py -m openskydive.atlas.audit
& $py -m openskydive.atlas.verify
& $py -m openskydive.atlas.recovery
& $py -m openskydive.atlas.replay
& $py tools/package_replay.py
```

| Module | What to Verify |
|---|---|
| [holdout](../openskydive/atlas/holdout.py) | Generates 30 plans; compare raw outputs against expected sequences in [atlas_holdout.json](../research/atlas_holdout.json) (used during prompt/system tuning) |
| [evaluate](../openskydive/atlas/evaluate.py) | Replays pre-generated plans across three layouts, checks [90 tasks and 6 targeted trials](../research/atlas_results.json), and saves frames |
| [audit](../openskydive/atlas/audit.py) | Checks [four visual variants and three write-gate policies](../research/atlas_audit.json), reporting static grounding and closed-loop runs separately |
| [verify](../openskydive/atlas/verify.py) | Plans [12 unseen phrasings](../research/atlas_fresh.json) live, checking raw language outputs and first-pass execution |
| [recovery](../openskydive/atlas/recovery.py) | Runs [separate Qwen visual review](../research/atlas_recovery.json) on misses from `evaluate` and `verify`; may be empty if there were no failures |
| [replay](../openskydive/atlas/replay.py) | Verifies frame counts, actions, and stage timings, then generates `artifacts/atlas/live/index.html` |
| [package_replay.py](../tools/package_replay.py) | Bundles only the index and referenced frames into `artifacts/atlas/OpenSkydive-Atlas-replay.zip` with checksum |

> [!NOTE]
> Always keep first-pass results separate when reproducing. Visual review adds latency and covers only selected misses. Locally generated replays embed your machine's timings, so the resulting ZIP hash will differ from the release artifact.

## 6. Regression Tests and Troubleshooting

```powershell
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q -rs tests
Remove-Item Env:OPENSKYDIVE_CUDA_TEST
git diff --stat -- research
```

- **Tests still skipped:** With only Atlas weights present, integration tests from earlier stages continue to skip; see [Project Home](../README.en.md) for earlier stage instructions.
- **`msedge` not found:** Verify your local Microsoft Edge installation. The test page runs at a fixed 640 × 384 viewport; changing resolution requires updating grid geometry, label mapping, and CUDA Graph capture together.
- **Out of VRAM during training:** Check for other GPU processes first. If you change feature-extraction or training batch sizes, record the exact values and avoid comparing against benchmarks from different settings.
- **Missing replay images:** Ensure `evaluate` completed locally. Cloning JSON logs alone does not generate PNG frames; use the offline replay ZIP to view published results directly.
- **Reporting issues:** Include GPU model, driver and dependency versions, layout name, seed, reproduction command, and the first error message. Never upload private screen captures or credentials. Contributions of hardware reproductions or experiment sponsorship are welcome via [SPONSORS.en.md](../SPONSORS.en.md).
