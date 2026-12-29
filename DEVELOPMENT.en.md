# Developer guide

[简体中文](DEVELOPMENT.md) · [Architecture and data flow](docs/INTERNALS.en.md) · [Reproducing experiments](docs/REPRODUCE.en.md) · [Desktop policy results](research/DESKTOP_RESULTS.en.md) · [Research status](docs/STATUS.en.md)

## Choose a starting point

The repository has several independent experiments. Start with the question your change addresses and its regression tests. You can do this before downloading Qwen or acquiring desktop data.

| Question | Source | Background |
| --- | --- | --- |
| Can a policy predict a human's next action from the screen before the action, a request and history? | [Data](openskydive/desktop_data/) · [Policy](openskydive/desktop_policy/) | [Sample definition](research/DESKTOP_DATA.md) · [Independent evaluation](research/DESKTOP_EVAL.md) |
| Do complete trajectories and a wider network improve location prediction? | [Ubuntu traces](openskydive/desktop_continuity/) · [Scaling](openskydive/desktop_scale/) | [V2 data](research/DESKTOP_CONTINUITY.en.md) · [Scaling protocol](docs/desktop-scale.en.md) |
| How can a policy track time through irregular frames, revisions and occlusion? | [Stream Policy](openskydive/stream_policy/) · [Stream Clock](openskydive/stream_clock/) | [Duration tasks](research/STREAM_CLOCK.md) |
| How do we locate icons, verify results and cancel old plans in a browser? | [Atlas](openskydive/atlas/) · [Relay](openskydive/relay/) | [Atlas review](research/ATLAS_REVIEW.md) · [Relay](research/RELAY.en.md) |
| Where do frame processing, language updates and action dispatch overlap? Which timings are comparable? | [Duplex](openskydive/duplex/) | [Measuring overlap](research/OVERLAP.en.md) · [Session handoffs](research/SESSION_WAIT.en.md) |

The 3,000-step desktop V1 benchmark, subsequent Ubuntu data and scaling experiments on development splits have different protocols. Check [current status](docs/STATUS.en.md) for the code and data partition that match your comparison.

Windows input and the transparent annotation overlay live in [OpenSkydiveNative v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2). Leave the client closed for the tests below.

## Set up the environment

Use PowerShell on Windows x64 with uv. In an existing checkout, skip the first two lines and work at the repository root. Keep the commit ID for comparisons across branches.

```powershell
git clone https://github.com/XueNianOfficial/OpenSkydive.git
Set-Location OpenSkydive
git rev-parse HEAD
uv sync --locked --extra desktop --link-mode copy
$py = ".\.venv\Scripts\python.exe"
uv pip check --python $py
```

[Project metadata](pyproject.toml) and the [lockfile](uv.lock) target Windows AMD64 and Python 3.12. PyTorch 2.12.1 and torchvision 0.27.1 use the CUDA 13.2 index. Transformers is pinned to 5.27.1. The initial sync downloads large wheels, even for CPU tests. The `desktop` extra adds MSS, OpenCV and Playwright. Windowed demos also need Microsoft Edge installed. Set `$py` again in each new shell.

## Run focused regressions

Start with clock and session boundaries on a machine without weights, private data or a GPU.

```powershell
& $py -B -m pytest -q tests/test_session_wait.py tests/test_session_wait_review.py
& $py -B -m pytest -q tests/test_stream_clock_arena.py tests/test_stream_clock_model.py tests/test_stream_clock_bench.py
```

For data changes, cover sampling, labels and scoring together. For scheduling changes, cover new input, actions already dispatched, late receipts and shutdown. Pick the relevant commands below.

```powershell
$desktop = (Get-ChildItem tests -File -Filter "test_desktop*.py").FullName
& $py -B -m pytest -q $desktop
& $py -B -m pytest -q tests/test_atlas.py tests/test_atlas_runtime.py
& $py -B -m pytest -q tests/test_relay.py tests/test_relay_receipt_boundary.py tests/test_relay_shutdown.py tests/test_relay_upstream_liveness.py
$duplex = (Get-ChildItem tests -File -Filter "test_duplex*.py").FullName
& $py -B -m pytest -q $duplex
```

### Before merging

The default `testpaths` covers only `tests`. Invoke the two evaluator test files in `tools` separately. They exercise scoring logic without producing a new blind score.

```powershell
& $py -B -m pytest -q -rs tests
& $py -B -m pytest -q -rs tools/stream_policy_blind_test.py tools/stream_clock_blind_test.py
git diff --check
git status --short
```

Check each exit code and retain the skip reasons. `OPENSKYDIVE_CUDA_TEST=1` opts into hardware tests. Prepare the model in the [reproduction guide](docs/REPRODUCE.en.md) and the trained artifacts described in [Streaming](research/STREAMING.en.md) and [Continuum](research/CONTINUUM.en.md) first. Use a separate PowerShell session.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -B -m pytest -q -rs tests/test_streaming.py::test_real_qwen_stream tests/test_continuum.py::test_graphs_replay_isolated_sessions
```

### Environment and revision checks

- Use a separate writable checkout. Some evaluations create temporary folders inside `tests/`. Path isolation checks require hard links and local page controls need an ephemeral headless Edge process. Preserve permission failures and rerun affected tests in a suitable isolated directory.
- In the Windows review a combined run stalled during backpropagation with an extra `OMP_THREAD_LIMIT=1`. Removing that extra limit and separating the processes resolved the stall. Record thread settings and the last test before counting coverage.
- The [paired collector](openskydive/paired/run.py) inventories Python files across six module directories. Eight new Duplex files take it from 102 to 110 entries. Historical [overlap](research/OVERLAP.en.md) and [transient](research/PULSE_REENCODE.en.md) evidence remains tied to its original inventories. Check historical runs at their recorded revisions. Register a new inventory before a new collection.

## Submit a reproducible change

1. Start with a failure. Recreate it with synthetic frames, a fake clock or a redacted fixture. Capture input order, expected behavior and what the previous code did. Include a late event or preemption when changing asynchronous code.
2. Separate training, development and independent evaluation. Fix splits, controls, seeds, stopping criteria and denominators in advance. Version changed scoring rules and preserve original reports and digests.
3. Record the commit, commands, hardware, sample count, incomplete trials and skips. State timing boundaries, warmup and whether queueing and execution count. Distinguish action prediction, task completion and observed OS effects.
4. Keep raw recordings, requests, personal paths and weights in controlled storage. Some training and replay scripts rewrite historical summaries under `research/`. Use a separate checkout and review each diff before sharing code, documentation or approved aggregates.

## Trace the prototypes

This is a reading order. Each stage has its own inputs and training requirements.

| Stages | Reading |
| --- | --- |
| 1–4 | [Original architecture](research/ARCHITECTURE.en.md) · [Routes](research/ROUTES.en.md) · [Pixels](research/PIXELS.en.md) · [Hierarchical recurrence](research/RECURRENT.en.md) |
| 5–9 | [Streaming language](research/STREAMING.en.md) · [Prediction](research/PREDICTIVE.en.md) · [Virtual desktop](research/DESKTOP.en.md) · [Pilot](research/PILOT.en.md) · [Grounding](research/GROUNDING.en.md) |
| 10–12 | [Motor](research/MOTOR.en.md) · [Continuum](research/CONTINUUM.en.md) · [Studio](research/STUDIO.en.md) |
| 13–15 | [Atlas](research/ATLAS.en.md) · [Relay](research/RELAY.en.md) · [Duplex](research/DUPLEX.en.md) |

To rebuild stage 1, prepare Qwen and use a separate checkout. The four steps cache features, train the policy, evaluate it and produce a simulated pointer demo.

```powershell
foreach ($stage in 'encode','train','evaluate','demo') {
    & $py -B -m "openskydive.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
```

Inspect `encoder.json`, `policy.safetensors`, `metrics.json`, `challenge.json` and `demo.json` under `artifacts/`. On unfamiliar phrasing in the early challenge the model scored 203/512, tying a control that retained only the latest request. Keep that control in view when interpreting a successful demo as evidence about long-term reasoning.

With the weights already in place, run `& $py -B -m openskydive.demo` alone. The [encoder](openskydive/encode.py) produces an 8 × 12 grid and a Chinese text representation, each with 2,560 channels. The [policy](openskydive/policy.py) shares a 512-dimensional representation. One branch predicts point, wait, cancel and the target quadrant. A GRU updates state. The [runtime](openskydive/runtime.py) rejects late results by version, as exercised in the [blocked worker test](tests/test_stream.py).

The early comparison used four held-out layouts and 512 nine-step sequences per group. Every action and location had to be correct. On familiar phrasing and paraphrases seen during development both the two-branch model and latest-request control reached 512/512. The stateless control scored 0/512 in all three wording groups.

### Further code and evidence

- Open the [pixel replay](research/pixel_replay.html), [prediction replay](research/predictive_replay.html) and [Harbor desktop](research/harbor.html) in a local browser. With the joint Motor weights, run `& $py -B -m openskydive.motor --task split --seed 31184 --layout 592703` and inspect `artifacts/motor/live/index.html`.
- **Language and resumption** — [Chinese navigation](research/NAVIGATION.en.md) · [Independent failure analysis](research/duplex_navigation_blind64_report.md) · [Online memory](research/ONLINE_RECALL.en.md) · [Paired closed-loop runs](research/PAIRED.en.md).
- **Capture and timing** — [Flow](research/FLOW.en.md) · [Timestamps](research/FLOW_CLOCK.en.md) · [Clocks and memory](research/FLOW_TIME.en.md) · [Incremental reading](research/FLOW_TILES.en.md) · [Multiple rates](research/FLOW_MULTIRATE.md) · [Frame gaps](research/FLOW_GAP_CLOCK.md).
- **Compute and concurrency** — [Streaming controller](openskydive/streaming/controller.py) · [CUDA Graph decoding](research/FASTDECODE.en.md) · [Device timeline](research/NSYS_OVERLAP.md) · [Shutdown races](research/shutdown_races.md).
