# OpenSkydive

[简体中文](./README.md) | English

[![Stage 13 · Atlas](https://img.shields.io/badge/Stage_13-Atlas-1f6feb?style=flat-square)](./research/ATLAS.en.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square)](./pyproject.toml)
[![PyTorch 2.12.1+cu132](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu132-ee4c2c?style=flat-square)](./pyproject.toml)
[![Backbone Qwen3.5-4B](https://img.shields.io/badge/Backbone-Qwen3.5--4B-6f42c1?style=flat-square)](./research/backbone.json)

Give a goal in Chinese and let a local model operate the screen step by step. OpenSkydive is an independent research project on desktop agents, focusing on three problems: handling mid-execution instruction changes, retaining and updating cross-window memory, and stopping before making a wrong click.

[Download Offline Replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [Internals](./docs/INTERNALS.en.md) · [Reproduce Locally](./docs/REPRODUCE.en.md) · [Experiment Data](./research/ATLAS.en.md) · [Sponsor on Afdian](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)

![Atlas replay viewer. Left: text-free icons that reshuffle after each action. Right: language plan, memory write gate, and per-step latency.](./docs/atlas.png)

## Watch a Real Run First

Download and unzip the offline replay package, open `index.html` in the root folder, and select **"环形菜单 → 更新与保留常用工具"** (*Orbit Menu → Update and Keep Favorite Tool*). No Python, GPU, or model weights are required.

1. The model opens the camera, receives `“把这个设为常用”` (*"set this as favorite"*), and stores the visual feature from the clicked patch.
2. It opens mail, receives a request to replace the favorite, and updates memory with the new feature.
3. It opens home, then receives `“不要把这个设成常用项”` (*"do not set this as favorite"*). The learned write gate outputs 0.003.
4. When asked `“打开常用项”` (*"open favorite"*), the model locates mail again even though the icons have reshuffled.

Switch to **"快捷栏 → 未完成"** (*Shortcut Bar → Incomplete*) to inspect a miss. Expand the raw output panel to view spatial attention scores, page-turn decisions, and stage-by-stage timing. Every replay comes from an isolated test page and never controls your desktop.

## Stage 13 · Atlas

| Research Question | Measured Result | Evidence |
|---|---|---|
| Can it plan and execute unseen live instructions? | 12/12 plan sequences correct; lightweight path completes 11/12 | [Live log](./research/atlas_fresh.json) |
| Can it locate targets under unseen layouts? | 89/90 regression passes across three layouts (including 9 expected stops) | [Step traces](./research/atlas_results.json) |
| Can it drop stale actions and keep valid memory? | 6/6 mid-flight overrides and memory updates; standalone gate handles 8/10 unseen phrasings | [Module ablations](./research/atlas_audit.json) |
| How fast is visual grounding? | On RTX 5090: visual decision P50 1.20 ms, P95 2.86 ms; full action cycle P50 37.84 ms | [Definitions & bounds](./research/ATLAS.en.md) |

> [!IMPORTANT]
> **1.20 ms covers only visual decision time after a plan is already installed.** Median planning time for live unseen instructions is 1.33 s. Both missed cases succeeded in a separate Qwen visual-review trial (~2.08 s for the first review); those recovery runs are not folded back into the table above (see [raw recovery log](./research/atlas_recovery.json)).

Atlas currently covers 12 known tools across two simulated panel pages. It generalizes to unseen layouts, but has not been verified on arbitrary desktop applications. This project conducts independent experiments around publicly described Skydive capabilities; it has no affiliation with OpenAI and uses no OpenAI internal code or model weights.

## Try It Locally

The verified environment is Windows x64, Python 3.12, NVIDIA CUDA, and Microsoft Edge. The repository provides source code, training scripts, and evaluation logs. Follow [Reproduce from an Empty Directory](./docs/REPRODUCE.en.md) to download the pinned `Qwen3.5-4B` checkpoint, prepare features, and train the added layers, then launch the interactive entry point:

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas --show --interactive
```

Try entering the following Chinese commands one by one (press Enter on an empty line to exit):

- `打开相机` (*"Open camera"*)
- `@请把刚打开的工具设为常用` (*"@Please set the tool just opened as favorite"*)
- `先去主页，再打开常用项` (*"Go to home first, then open favorite"*)

The `@` prefix marks an utterance as a memory-update request; the model predicts how much weight to write.

## Browse by Research Topic

| Stage | Research Focus | Reports |
|---|---|---|
| 13 | Chinese planning, full-screen visual distillation, and learnable memory updates | [Atlas](./research/ATLAS.en.md) · [Internals](./docs/INTERNALS.en.md) · [Reproduce](./docs/REPRODUCE.en.md) |
| 11–12 | Asynchronous capture, slot-free object memory, and real mouse/keyboard events | [12 · Studio](./research/STUDIO.en.md) · [11 · Continuum](./research/CONTINUUM.en.md) |
| 8–10 | Stepwise visual motor policy, randomized window layouts, and cross-window reading | [10 · Motor](./research/MOTOR.en.md) · [9 · Grounding](./research/GROUNDING.en.md) · [8 · Pilot](./research/PILOT.en.md) |
| 6–7 | Harbor virtual desktop and action-outcome prediction / error correction | [7 · Harbor Desktop](./research/DESKTOP.en.md) · [6 · Predictive](./research/PREDICTIVE.en.md) |
| 4–5 | Streaming Chinese commands, early exit, and recurrent memory ablations | [5 · Streaming](./research/STREAMING.en.md) · [4 · Recurrent](./research/RECURRENT.en.md) |
| 1–3 | Pixel mapping, online replanning, and initial Qwen3.5-4B prototype | [3 · Pixels](./research/PIXELS.en.md) · [2 · Routes](./research/ROUTES.en.md) · [1 · Prototype & Dev Notes](./DEVELOPMENT.en.md) |

Foundational research and evaluation protocols: [Initial Feasibility Study](./FEASIBILITY.en.md), [Round-1 Controlled Evaluation Design](./EVALUATION.en.md), [Architecture Study & CPU Probe](./research/ARCHITECTURE.en.md), and [Sources Index](./SOURCES.en.md).

> [!NOTE]
> Different stages use different tasks, screen resolutions, action spaces, and timing boundaries. Latency figures across stages are not directly comparable as a single leaderboard.

## Support OpenSkydive

If these experiments are useful to you, consider starring the repository or [sponsoring OpenSkydive on Afdian](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link) to help us train and benchmark models on lower-VRAM GPUs.

If you can contribute GPU hours, test hardware, or reproduction runs, see [Experiments & Ways to Support](./SPONSORS.en.md) or [open a collaboration issue](https://github.com/XueNianOfficial/OpenSkydive/issues/new?template=sponsorship.en.md).
