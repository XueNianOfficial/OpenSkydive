# OpenSkydive

[简体中文](./README.md) | English

[![Stage 14 · Relay](https://img.shields.io/badge/Stage_14-Relay-1f6feb?style=flat-square)](./research/RELAY.en.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square)](./pyproject.toml)
[![PyTorch 2.12.1+cu132](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu132-ee4c2c?style=flat-square)](./pyproject.toml)
[![Backbone Qwen3.5-4B](https://img.shields.io/badge/Backbone-Qwen3.5--4B-6f42c1?style=flat-square)](./research/backbone.json)

Give a goal in Chinese and let a local model operate the screen step by step. OpenSkydive is an independent research project on desktop agents, focusing on three problems: handling mid-execution instruction changes, retaining and updating cross-window memory, and stopping before making a wrong click.

**[Download OpenSkydive Native](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/latest)**, an unsigned standalone client for Windows x64. [Set up and run a separate local vision service](https://github.com/XueNianOfficial/OpenSkydiveNative/blob/main/README.en.md#local-vision-service) to let AI draw vector shapes and text on a transparent desktop overlay. Clicks pass through to the underlying app. Each mouse or keyboard action the client sends requires your approval.

In v0.3.2, the next board request includes visible annotations in the model's image. Hiding a layer keeps its editable description in the request. Clearing it removes both.

**[Download Relay offline replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip)** · [Setup](./docs/REPRODUCE.en.md) · [Architecture and ablations](./research/RELAY.en.md) · [Sponsor on Afdian](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)

**[Twelve desktop policy runs](./research/DESKTOP_RESULTS.en.md)** · [Development diagnostics and cache timing](./research/DESKTOP_POLICY_DEV.md) · [Sampling and reproduction](./research/DESKTOP_REPRODUCTION.md)

On 4,923 held-out [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet) steps with a target point, scaling the policy from 0.77M to 24.66M parameters raised the joint action and position hit rate from 15.27% to 18.19% using AgentNet alone. A hit requires the correct action class and a normalized Euclidean distance of at most 0.05. Adding [computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large) video brought the larger policy to 18.47%. The interval for this 0.28 percentage point difference includes zero. The policy often predicts a single click for other actions. This metric measures individual steps. The research checkpoints do not control the native client.

[Recurrent control](./tools/stream_policy_blind.md) and [duration and instruction changes](./tools/stream_clock_blind_results.md) are separate studies on a synthetic grid. The best raw policy in the timing study completed 87.41% of its main tasks but failed to resume correctly in the extended pause challenge.

**[Stage 15 · Duplex research review](./research/DUPLEX.en.md)** — The main branch includes experimental scheduling, planning and offline scoring. Priority vision is opt-in. The downloadable replay covers Stage 14.

**[Recall · Cross-window memory](./research/RECALL.en.md)** · [Verified writes](./research/RECALL_RECEIPTS.en.md) · [Live plan changes](./research/RECALL_DENSE.en.md) · [Name binding and packed state](./research/RECALL_ALIASES.en.md) · [Streaming review](./research/RECALL_AUDIT.en.md)

In paired, isolated browser sessions, reusing the decision frame reduced median observation-to-click completion from 73.71 to 46.96 ms. Both arms reached the correct window in 240/240 queries. The 30 ms goal remains open. A separate offline study probes retention of 15 two-character names. These studies use structured command events and exclude free-form language planning.

## Stage 14 · Relay

[178 browser trials](./research/relay_results.json) · [Paired comparisons](./research/relay_audit.json) · [Source](./openskydive/relay/)

The page says “saved”, but the last character is missing. Open **case 23** to see Relay compare the draft with the saved screen and retry. In **case 15**, the user changes the task during execution. The timeline shows language generation, vision and input dispatch.

Extract the entire ZIP and open `index.html`. The viewer contains **28 runs and 306 frames**, requires no GPU, and sends no desktop input.

| Result on the isolated Edge desktop | Measured |
|---|---:|
| Final completion with recovery / without verification | 28/28 · 15/28 |
| No wrong window or corrupted write, including intermediate steps | 23/28 |
| Correctly handled replacements or stops | 10/10 |
| Median end-to-end latency, parallel / serial | 1,361 ms · 1,090 ms |

These measurements cover a fixed synthetic task set. The serial control finished faster in this run.

![Relay browser trial and timeline](./docs/relay.png)

## Stage 13 · Atlas

![Atlas replay viewer. Left: text-free icons that reshuffle after each action. Right: language plan, memory write gate, and per-step latency.](./docs/atlas.png)

### [Download the Atlas replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip)

Download and unzip the offline replay package, open `index.html` in the root folder, and select **"环形菜单 → 更新与保留常用工具"** (*Orbit Menu → Update and Keep Favorite Tool*). No Python, GPU, or model weights are required.

1. The model opens the camera, receives `“把这个设为常用”` (*"set this as favorite"*), and stores the visual feature from the clicked patch.
2. It opens mail, receives a request to replace the favorite, and updates memory with the new feature.
3. It opens home, then receives `“不要把这个设成常用项”` (*"do not set this as favorite"*). The learned write gate outputs 0.003.
4. When asked `“打开常用项”` (*"open favorite"*), the model locates mail again even though the icons have reshuffled.

Switch to **"快捷栏 → 未完成"** (*Shortcut Bar → Incomplete*) to inspect a miss. Expand the raw output panel to view spatial attention scores, page-turn decisions, and stage-by-stage timing. Every replay comes from an isolated test page and never controls your desktop.

### Atlas regression results

| Research Question | Measured Result | Evidence |
|---|---|---|
| Can it execute live prompts? | 12/12 with uncached plans. Median planning time was 664 ms | [Live log](./research/atlas_fresh.json) |
| Can it locate tools across layouts? | 90/90 with 30 pre-generated plans across three layouts, including nine expected stops | [Traces](./research/atlas_results.json) |
| Can it override plans and update memory? | 6/6 targeted trials. The gate classified 10/10 prompts and retrieval succeeded on 1,439/1,440 combinations | [Ablations](./research/atlas_audit.json) |
| How fast is grounding? | RTX 5090 decision P50 1.27 ms, P95 2.86 ms, full cycle P50 42.01 ms | [Timing boundaries](./research/ATLAS.en.md) |

**Timing boundaries matter.** The decision starts with a plan and frame. The cycle adds frame wait, scheduling, clicking and redraw. Planning is measured separately. The offline replay preserves misses from the [original release](https://github.com/XueNianOfficial/OpenSkydive/tree/stage-13). These tasks have been reused in development.

Atlas currently covers 12 known tools across two simulated panel pages. It generalizes to unseen layouts, but has not been verified on arbitrary desktop applications. This project conducts independent experiments around publicly described Skydive capabilities; it has no affiliation with OpenAI and uses no OpenAI internal code or model weights.

### Run Atlas locally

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
| 14 | Concurrent perception, planning and action verification | [Relay](./research/RELAY.en.md) · [Reproduction](./docs/REPRODUCE.en.md) |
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
