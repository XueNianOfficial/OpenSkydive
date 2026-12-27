# Local Development and Early Prototype Notes

[简体中文](./DEVELOPMENT.md) | English · [Project Home](./README.en.md) · [Relay and Atlas setup guide](./docs/REPRODUCE.en.md)

For the current release, start with the [Relay and Atlas setup guide](./docs/REPRODUCE.en.md). This document indexes all earlier stages and preserves the Stage 1 prototype setup, offline checks, and baseline results. Model weights and local replays referenced below must be generated locally.

## Stage Index

| Stage | Source Path | Reports & Replays | Summary |
|---|---|---|---|
| Chinese navigation · Research | [Four language routes](./openskydive/navigation/) | [Results and replay](./research/NAVIGATION.en.md) | 360 real decodes. On independent items Chinese got 22/27 explicit requests right and accepted 21/37 other requests. Contextual rejected all before decoding. No actions. |
| Online memory · Research | [Isolated page and verification](./openskydive/online/) | [Live actions and shadow ablations](./research/ONLINE_RECALL.en.md) | 16 CPU sessions with predefined commands. Delta executed 352/352 correct navigations; dictionary replay tied. 52/352 first dispatches under 30 ms. |
| Flow · Incremental reading | [Synthetic tile readers](./openskydive/flow/tile_reader.py) | [Reuse and verification](./research/FLOW_TILES.en.md) | Check band boundaries and status strips while retaining duplicate and disabled candidates. Offline only. |
| Flow · Scheduling | [Recurrent policy](./openskydive/flow/multirate.py) · [Interval clock](./openskydive/flow/gap_clock.py) | [Interrupt and resume](./research/FLOW_MULTIRATE.md) · [Observation gaps](./research/FLOW_GAP_CLOCK.md) (Chinese) | Separate synthetic studies of memory updates and extra sampling, with per-frame actions, failures and cost. |
| Device traces · Research | [Reader and Qwen](./openskydive/overlap/) | [Measurements and replay](./research/OVERLAP.en.md) | Observed kernel overlap: graphs 4.379775 ms (post hoc replay check), native 0.224830 ms. Both traces warn of possible loss. Full overlap remains unknown. |
| 15 · Independent checks | [Offline audit](./openskydive/duplex/device_overlap_audit.py) | [Window attribution](./research/NSYS_OVERLAP.md) · [Shutdown races](./research/shutdown_races.md) · [Negative navigation result](./research/duplex_navigation_blind64_report.md) | The navigation candidate admitted 0/27 explicit requests on the spent pilot. |
| Flow · Research | [Video and timing](./openskydive/flow/) | [Capture](./research/FLOW.en.md) · [Timestamps](./research/FLOW_CLOCK.en.md) · [Memory and clocks](./research/FLOW_TIME.en.md) | Isolated change recognition, queuing and elapsed time. Independent of the default action policy. |
| 15 · Decoding | [Opt-in CUDA Graphs](./openskydive/fastdecode/) | [Language and browser trials](./research/FASTDECODE.en.md) | Two studies of 640 formal browser trials each. Median first action with fixed-prefix streaming: 32.666 / 26.245 ms, seven extra visits before revisions. Defaults unchanged. |
| 15 · Duplex | [Scheduler](./openskydive/duplex/) · [Browser evaluation](./openskydive/paired/) | [Review](./research/DUPLEX.en.md) · [Paired trials](./research/PAIRED.en.md) | 448 fixed, 192 held-out and 256 language trials in the isolated browser. Separate transient probes. V3 missed repetitions and abstained; defaults unchanged. |
| 14 · Relay | [openskydive/relay](./openskydive/relay/) | [RELAY.en.md](./research/RELAY.en.md) · [Replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) | Concurrent visual processing, plan updates and learned action verification |
| 13 · Atlas | [openskydive/atlas](./openskydive/atlas/) | [ATLAS.en.md](./research/ATLAS.en.md) · [INTERNALS.en.md](./docs/INTERNALS.en.md) | Language-conditioned full-screen grounding and learnable memory updates |
| 12 · Studio | [openskydive/studio](./openskydive/studio/) | [STUDIO.en.md](./research/STUDIO.en.md) | Async desktop capture, open object discovery, and long-horizon recall |
| 11 · Continuum | [openskydive/continuum](./openskydive/continuum/) | [CONTINUUM.en.md](./research/CONTINUUM.en.md) | Full-screen visual attention, dynamic object memory, and multi-session preemption |
| 10 · Motor | [openskydive/motor](./openskydive/motor/) | [MOTOR.en.md](./research/MOTOR.en.md) | Stepwise visual motor policy on Harbor; joint weights example: `python -m openskydive.motor --task split --seed 31184 --layout 592703`; local replay `artifacts/motor/live/index.html` |
| 9 · Grounding | [openskydive/grounding](./openskydive/grounding/) | [GROUNDING.en.md](./research/GROUNDING.en.md) · [harbor.html](./research/harbor.html) | Visual click grounding and streaming Chinese rerouting; Harbor menu supports independent layout IDs |
| 8 · Pilot | [openskydive/pilot](./openskydive/pilot/) | [PILOT.en.md](./research/PILOT.en.md) | Frozen Qwen vision encoder paired with GRU and recurrent Transformer; local replay `artifacts/pilot/live/index.html` |
| 7 · Harbor Desktop | [openskydive/desktop](./openskydive/desktop/) | [DESKTOP.en.md](./research/DESKTOP.en.md) · [harbor.html](./research/harbor.html) | Offline Harbor virtual desktop, Python API, and demo dataset generation |
| 6 · Predictive | [openskydive/predictive](./openskydive/predictive/) | [PREDICTIVE.en.md](./research/PREDICTIVE.en.md) · [predictive_replay.html](./research/predictive_replay.html) | Action-outcome prediction and visual error correction (dropped clicks, wrong moves, failed pickups, roadblocks) |
| 5 · Streaming | [openskydive/streaming](./openskydive/streaming/) | [STREAMING.en.md](./research/STREAMING.en.md) | [Streaming command controller](./openskydive/streaming/controller.py), CUDA Graphs, and early exit |
| 4 · Recurrent | [openskydive/recurrent](./openskydive/recurrent/) | [RECURRENT.en.md](./research/RECURRENT.en.md) | Hierarchical recurrent model and memory ablations, reusing Stage 2–3 encoders |
| 3 · Pixels | [openskydive/pixels](./openskydive/pixels/) | [PIXELS.en.md](./research/PIXELS.en.md) · [pixel_replay.html](./research/pixel_replay.html) | Pixel observations, cross-frame mapping, and online plan revision, reusing Stage 2 planner |
| 2 · Routes | [openskydive/routes](./openskydive/routes/) | [ROUTES.en.md](./research/ROUTES.en.md) | Multi-step planning and mid-flight rerouting, reusing Stage 1 features and pointer head (weights saved separately) |

## Base Environment

Run the PowerShell commands below from the repository root on Windows x64. Dependencies are pinned in [uv.lock](./uv.lock) for Python 3.12, PyTorch 2.12.1 + CUDA 13.2, torchvision 0.27.1, and Transformers 5.27.1, without modifying system Python.

### Offline Check on an Installed Environment

```powershell
uv pip check --python .venv\Scripts\python.exe
.\.venv\Scripts\python.exe tools/check_env.py
# Optional: load full weights and test Chinese VQA using two CPU threads
.\.venv\Scripts\python.exe tools/check_env.py --generate
```

The offline check disables CUDA, reads model config and headers of both weight shards, and verifies the Chinese multimodal processor without recomputing full file hashes.

### First-Time Setup or Cross-Machine Reproduction

Requires `uv` and the Hugging Face CLI. The backbone comes from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at the exact commit recorded in `research/backbone.json`. Model weights and `.venv` are excluded from version control.

```powershell
uv sync --locked --extra desktop --link-mode copy
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
```

### GPU Preflight Check

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
```

Polls GPU 0 every 5 seconds via `nvidia-smi` and returns once utilization stays at or below 15% and free VRAM stays at least 20,480 MiB for 30 continuous seconds. Thresholds can be adjusted with `--max-util`, `--min-free`, and `--seconds`. The script is read-only—it does not reserve VRAM or terminate other processes, so re-verify load before launching jobs.

## Stage 1 Prototype: Run and Reproduce

### Run the Trained Prototype

Once `artifacts/policy.safetensors` exists, the demo encodes newly rendered screens and Chinese instructions using local Qwen and schedules the action and state branches concurrently on CPU. It drives only an in-memory simulated pointer and never reads the real screen or injects OS input.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe -m openskydive.demo }
```

### Reproduce from the Frozen Backbone

These commands rebuild cached features, train the added layers, evaluate, and run the demo. Outputs under `artifacts/` are overwritten; original Qwen weights remain untouched:

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed' }
foreach ($stage in 'encode','train','evaluate','demo') {
    .\.venv\Scripts\python.exe -m "openskydive.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
.\.venv\Scripts\python.exe -m pytest -q
```

### Prototype Architecture

- **[Feature extraction](./openskydive/encode.py):** Freezes `Qwen3.5-4B`. Vision extracts an 8 × 12 spatial grid; text takes the last non-padding token's hidden state after appending a fixed task prompt (2,560-D each). Training covers 24 layouts × 5 pointer states and 60 short Chinese utterances, holding out part of the layouts.
- **[Dual-branch model](./openskydive/policy.py):** Shared 512-D representation. The fast branch predicts `point`, `wait`, `cancel`, and target quadrant; the slow branch updates task state via a GRU and assists target prediction. New instructions act directly on the current step, and the next frame reflects the previous pointer state. Trained 5,070,985 parameters for 150 steps (batch size 48, 9-step sequences).
- **[Runtime](./openskydive/runtime.py):** Accepts incremental instructions with version numbers. Late slow-branch outputs cannot overwrite newer instructions; already-processed frames, stale frames, and post-stop actions are never committed. [Unit tests](./tests/test_stream.py) deliberately block the slow branch to verify mid-flight overrides still take effect. Branches can schedule concurrently on CPU, but input encoding in the demo remains frame-by-frame serial; GPU kernel concurrency and long-horizon reasoning are not tested here.

### Local Results (2026-12-21)

Fixed seed 6789 with 4 held-out layouts, 512 nine-step sequences per group, random mid-sequence overrides, and trailing wait + cancel steps. Full-sequence pass requires every action and pointer location to be exact. Baselines reuse the exact same weights, swapping state retention for "keep last instruction only" or "stateless". Table reports synchronous batch evaluation; asynchronous behavior is verified separately in tests.

| Instruction Split | Dual-Branch Full Pass | Keep Last Instruction | Stateless |
|---|---:|---:|---:|
| Seen phrasings | 512/512 | 512/512 | 0/512 |
| Round-1 paraphrases (inspected during dev) | 512/512 | 512/512 | 0/512 |
| 12 newly held-out phrasings | 203/512 | 203/512 | 0/512 |

When Round 1 trained on only 12 phrasings, full-sequence pass on paraphrases was 0. Round 2 simultaneously expanded to 60 phrasings and added a fixed task prompt, so gains cannot be attributed to one change alone. On the newly held-out split, per-step accuracy was 75.48% and override-step accuracy was 62.89%. This confirms context retention is required, but does not prove the GRU outperforms keeping the latest instruction. The task spans only four colors, four fixed quadrants, and six intents—excluding speech, dragging, free coordinates, complex reasoning, and real software.

On an RTX 5090, 24 warmed single-frame encodings took 38.0 ms median (P95 40.3 ms) with ~8,959 MiB peak allocation during feature extraction. In a single 6-step end-to-end demo (6/6 correct), the first cold request after model load took 13.84 s, three subsequent steps with new text took ~175–180 ms each, and two screen-only refresh steps took ~41–42 ms each. Text computation used the PyTorch fallback without extra fused kernels. These small-sample local timings cannot be extrapolated to full desktop speeds.

Local logs are stored in `artifacts/encoder.json`, `artifacts/metrics.json`, `artifacts/challenge.json`, and `artifacts/demo.json`, with Round 1 baselines under `artifacts/baseline/`. Subsequent stages (Stage 2 onward) introduced earlier-condition dependencies to test long-horizon state directly.
