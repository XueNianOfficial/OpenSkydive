# Stage 7 · Cloud Harbor Virtual Desktop

[简体中文](./DESKTOP.md) | English · [Project Home](../README.en.md) · [Open Offline Desktop](./harbor.html) · Action Replay (locally generated `artifacts/desktop/demos/index.html`) · [Per-Run Results](./desktop_results.json) · [Source Code](../openskydive/desktop/)

Cloud Harbor (云港) is a logistics dispatch simulator that runs directly in a browser. All orders, inventory records, documents, and waybills are simulated data. You can open the page and operate it without a server, GPU, or real account. Reloading the page resets the initial task; current progress lives only in page memory.

![Default task interface](./desktop_preview.png)

## Starting with the First Order

The default scenario is a temporary reroute (`reroute`) under seed 4217. The inbox asks to ship 10 power modules to “南湾站” (South Bay Station).

1. Search `PW-32` in inventory, select a batch with enough available stock, enter 10, and reserve it. Check the success notice and reserved quantity for this order.
2. Search `YG-4040` in the document library, open the `R2` voucher, note the four-digit seal code, and click “关联至调度台” (Link to Dispatch Desk).
3. Select “南湾站” (South Bay Station) on the map, enter the seal code, review the waybill, and confirm. You can switch to other windows while dispatch is in flight.
4. Once the reroute notice arrives, check the new station and reopen the updated voucher under the same order ID. Update the attachment, station, and seal code, then confirm again. Previously reserved inventory remains valid.

Clicking the task name in the top-left corner lets you switch scenarios and enter a seed. Number keys 1–4 switch applications, dragging a title bar moves a window, and `Esc` closes standard dialogs. Clicking “暂停” (Pause) at the top cancels any pending action awaiting completion, which must be resubmitted after resuming. “改派” (Reroute) lets you manually change the destination and document revision before dispatch finishes. Closed windows can be reopened from the bottom bar.

## Tasks and Evaluation Criteria

| Scenario | Success Criteria and Main Distractors | Reference Actions |
| --- | --- | ---: |
| Standard transfer (`transfer`) | Fulfill requested quantity, match station, valid voucher, and seal code; dispatch exactly once | 24 |
| Temporary reroute (`reroute`) | Update station and voucher during initial dispatch; stale drafts cannot be resent directly | 39 |
| Recall and archive (`recall`) | Recall a dispatched waybill with a valid seal code, release stock, and move the specified voucher to recall records | 26 |
| Split-warehouse resupply (`split`) | Fulfill across at least two warehouses, retry after first reservation timeout, handle mid-run reroute, and move receipt to sign-off records | 58 |

Action counts include keyboard presses, text typing, and waits. Submitting a dispatch takes 1850 ms, and automatic rerouting triggers 820 ms after the first submission. Reserving, releasing, recalling, and archiving each take 740 ms. You may browse other apps while waiting, though only one write operation is processed at a time. Reroutes and pauses cancel in-flight requests: confirmed inventory stays reserved, whereas outdated stations, attachments, and seal codes must all be re-verified.

The seed determines orders, items, requested quantities, stations, batches, voucher revisions, and window layouts. Frozen batches, look-alike order IDs, outdated files, and insufficient stock act as distractors.

## Measured Scope

All four tasks were run on local Microsoft Edge across seeds 4217, 4218, 5312, and 8001 (16 combinations total). A reference script locates targets via DOM elements and visible text, then simulates mouse and keyboard events. Each run records coordinates, text, keys, and wait durations, and replays them on the same seed and on another seed.

| Experiment | Result |
| --- | ---: |
| Reference script task completion | 16 / 16 |
| Same-seed replay produces identical final score fields | 16 / 16 |
| Full original script replayed directly on the next seed (cyclic pairing) | 0 / 16 succeeded |

Because the cross-seed control changes both input values and layout simultaneously, it cannot isolate the effect of position shifts alone. Replay checks compare final score fields and do not require pixel-identical screenshots at every step. Tests also cover pausing 1 ms before submission, rerouting while browsing files, rejecting stale drafts, retrying after timeouts, invalid seal codes, and archiving order.

> [!IMPORTANT]
> These results verify only task solvability, reproducibility, and interruption mechanics. The reference script relies on page elements and is not part of model evaluation; existing small-grid policies have not been trained or tested on this desktop. The on-screen checklist provides visible hints, automatic distractors trigger at fixed timestamps, and the four sample trajectories share a single seed—none of this demonstrates model generalization.

## Screen and Action Interface

```python
from openskydive.desktop.env import Desktop

with Desktop() as env:
    rgb = env.reset("split", 4217)
    env.perform(["key", "2"])
    env.perform(["wait", 200])
    rgb = env.screen()
    env.signal("reroute")  # Injected only by the environment or evaluator
    updated = env.screen()
    print(env.score())     # For evaluation only
```

The policy side receives only 1440 × 900 RGB frames as `uint8` arrays of shape `(900, 1440, 3)`. The action allowlist consists of `click`, `drag`, `scroll`, `key`, `type_text`, and `wait`, with pixel coordinates anchored at the top-left origin. During evaluation, the host calls `perform` and returns the updated frame without passing the environment object, DOM elements, score, or seed to the model. This interface convention does not provide process isolation for untrusted code.

The manual browser page advances in wall-clock time. Python evaluation uses a virtual clock advanced solely by `wait`, allowing segmented sampling during in-flight dispatch (for example, waiting 819 ms followed by 1 ms). Model compute time is not automatically added to simulated time, so real-time latency must be timed separately. Supported external signals are `pause`, `resume`, and `reroute`.

## Local Reproduction

Run the commands below in PowerShell from the project root. The interactive page opens standalone; Python tests use local Edge and the optional Playwright extra.

```powershell
uv sync --locked --inexact --extra desktop
.\.venv\Scripts\python.exe -m openskydive.desktop.build
.\.venv\Scripts\python.exe -m pytest tests/test_desktop.py -q
.\.venv\Scripts\python.exe -m openskydive.desktop.evaluate
.\.venv\Scripts\python.exe -m openskydive.desktop.collect
```

Re-run `build` after editing `world.js`, `ui.js`, `control.js`, or `shell.html`. `evaluate` updates per-run results and writes the four trajectories for seed 4217 under `artifacts/desktop`. `collect` replays those actions, verifies final states, and exports 151 PNG frames and 147 transition records (about 59 MiB). Each task directory's `steps.jsonl` records only the previous frame filename, action, and next frame filename. The replay page overlays the next click location while raw screenshots remain unmarked; playback speed is only for inspection, with actual simulated waits shown on the action labels.

The replay page and sample artifacts (`artifacts/desktop/demos/index.html`) live in the local build directory. If you copy only the source tree, rebuild them with the commands above.
