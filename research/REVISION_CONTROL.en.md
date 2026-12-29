# Changing the destination during a drag

[中文](REVISION_CONTROL.md) · [Design](REVISION_DESIGN.en.md) · [Initial registration](REVISION_CONTROL_REGISTER.zh-CN.md) · [Frozen seeds](REVISION_CONTROL_LOCK.zh-CN.md) · [Additional ablation](REVISION_CONTROL_DOUBLE.zh-CN.md)

**Development result.** With a fixed FIFO delay, tracking the commands already issued was sufficient to finish every development branch when the reader supplied the correct history. Keeping recurrent state helped when explicit movement history was unavailable. A visual rule also solved the task. These results concern a synthetic editor.

## What is learned

The [controller](../openskydive/revision_memory/control.py) forms uniform color, channel-difference, max and mean features across each RGB image. From a 48-dimensional representation of the initial frame, the current one and their absolute difference, it predicts whether the cards have swapped, whether release is allowed and which of eleven positions the handle occupies. Those auxiliary labels are available during training only. The controller combines its estimates with the previous command, cumulative movement clipped to ±5, the terminal-command flag and elapsed time. A 40-dimensional GRU and a direct path feed four action heads. Each neural controller has 90,577 parameters.

Each head predicts wait, left, right, release or cancel. Heads correspond to the original left and right identities, holding and cancellation. The historical reader supplies two direction estimates once. A revision changes which estimate is used, retaining the original visual reference, recurrent state and input record. The policy never reads the real queue or lag. The initial visual reference, 40 recurrent floats, four readout scores and command record start at the fork. They carry no information from earlier screens beyond the two stored images and their times.

The guard enforces holding, cancellation, suppression of unintended cancellation during placement, and silence after a terminal command. The network chooses where to move and when to release. Select `mode="raw"` to execute the proposals directly. The recurrence ablation still retains the first visual representation and the terminal flag. The compensation ablation removes the previous command and accumulated movement while keeping the terminal flag. The 50 ms simulation tick provides little evidence about timing under different rates.

## Data and reproducibility

There are 192 training seeds, 1,152 trajectories and 18,432 observations, including 1,593 exploratory sends. Every state receives both placement targets and protocol labels for hold and cancel. The demonstration and exploration paths start left versus right in a 1 to 3 ratio. Revisions start in a 1 to 1 ratio. Each variant uses a weighted action loss with auxiliary swap, release and pointer-position prediction. Training runs for 800 updates with batches of 40 trajectories. The final weights from seeds 731229, 731230 and 731231 pair with the memory runs in that order.

After the judge was updated to drain pending commands, the original training run on scenario version `f5eca89f` was repeated on `bbaad009`. All four tensor digests, the first and final loss summaries, weights, checkpoint bytes and development counts matched. Five neural inference modes across three seeds also produced matching individual and batch proposals and commands over 90 trajectories and 1,440 steps. Each single run called the reader once.

## Conditional diagnostics

**These neural runs receive the correct original directions.** A separate pixel reference reads the actual images. Each seed covers 16 development scenes with and without a swap. Cross the four cue histories with all four requests for each scene and layout. Additional cases switch from the first event to the second, hold, or cancellation at tick 2 or 4, using histories in which the cards differ. Results are in training seed order. The deterministic reference is run once.

| Control | Base /512 | All four /128 | All sixteen /32 | Revisions /384 | Change to second /128 |
|---|---|---|---|---|---|
| Full, guarded | 512·512·512 | 128·128·128 | 32·32·32 | 384·384·384 | 128·128·128 |
| Reset recurrent state | 512·512·512 | 128·128·128 | 32·32·32 | 384·384·384 | 128·128·128 |
| Remove movement history | 508·496·484 | 125·116·107 | 31·28·25 | 330·338·333 | 74·82·77 |
| Remove both | 352·328·364 | 34·28·37 | 5·5·5 | 314·298·312 | 58·42·56 |
| Full, raw | 512·512·512 | 128·128·128 | 32·32·32 | 384·384·384 | 128·128·128 |
| Visual rule | 512 | 128 | 32 | 384 | 128 |

- Without movement history, correct base placements on the original left card numbered 124, 116 and 108 out of 128. Right placements numbered 128, 124 and 120. No experiment isolates training imbalance as the cause. The guard modified 128 proposals per seed after cancellation. It never changed a full-model decision in this diagnostic.
- In the full controller, every revision followed a movement command. For 60 of the 192 tick-2 cases, a move had already taken effect strictly before the request. Including moves due at arrival raises this to 168. All 192 tick-4 cases already had a visible effect. Another 312 old movement commands took effect after receipt across the cases per seed. Each seed passed all 128 holds and 128 cancellations without further incorrect movement or release.
- The action set cannot alter the original or the blue annotation. Their preservation is a simulator invariant. With reliable ordered delivery and fixed gain, the accumulated sends predict movement exactly. Loss, changing gain and occlusion remain outside this test.

## Running locally

Start in a fresh checkout with the project's Python 3.12 environment. These commands use new output directories. Keep any previous experiment intact. The training and validation commands are limited to the training and development splits respectively.

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($seed in 731229,731230,731231) {
  & $py -m openskydive.revision_memory.train_control --seed $seed --out "artifacts/control/locked_$seed"
}
& $py -m openskydive.revision_memory.control_double --runs artifacts/control/locked_731229 artifacts/control/locked_731230 artifacts/control/locked_731231
& $py -m openskydive.revision_memory.control_validate --root artifacts/control
& $py -m pytest -q tests/test_revision_control.py
```

Call `load_controller(path, memory=reader)`, then `factory(cache_rgb, cache_times_ms, request)` with two pre-fork timestamps relative to the fork. At each step call `controller(rgb, t_ms, prev_action)`, applying `controller.revise(request)` first if a new request has arrived. Feed back the actual command, including `WAIT` when motion is deferred. Inspect `last_proposal`, `last_action` and `last_guard`. The [double ablation](../openskydive/revision_memory/control_double.py) has a separate loader.
