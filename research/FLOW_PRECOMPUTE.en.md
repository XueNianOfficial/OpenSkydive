# Flow · Can the policy prepare an action while it waits for video?

[简体中文](FLOW_PRECOMPUTE.md) · [Prior budget study](FLOW_BUDGET.en.md) · [Model](../openskydive/flow/precompute_model.py) · [Scheduler](../openskydive/flow/precompute_gate.py) · [Replay](../openskydive/flow/precompute.py) · [Archive](flow/precompute.json.gz)

On a synthetic four-button task, moving simulated work to command arrival increased correct dispatches from 941 to 1,055 and actions while the target was unavailable from 172 to 188. Only 125 dispatches met the 30 ms deadline from first availability, or 9.1% of 1,371 opportunities. **Computation overlapped the wait for video.** All 1,273 proposals matched the zero-cost recurrent baseline exactly. The default policy is unchanged.

## Two concurrent paths

- **Commands.** Reuse the GRUs trained with visibility augmentation. Bind, interrupt and revise read focus at that event. Interrupt saves the parent's slow state. Resume pops it without seeing current focus. Run one fast GRU step from zero for each of the 16 possible four-bit masks to produce an action table. The compiler never consumes actual pictures, future commands or task labels. The flat ablation disables the stack with the same weights.
- **Video.** Use the earlier isolated canvas capture and Reader timing traces, independently simulated tasks and four visual bits from the visual model. Query the latest delivered picture at table readiness. After that, only a newer source triggers a query. Evidence must originate at or after resume and show the chosen button as available. Each resume allows one proposal. Scoring reads task labels only after proposals are frozen.

One FIFO worker handles all commands. Superseded commands still occupy the worker. New commands invalidate old tables immediately. Simultaneous pictures precede timer callbacks. The primary condition charges 16 ms per command, zero additional lookup delay and 8 ms to dispatch. A command or the horizon exactly at dispatch cancels the proposal. Lookup sensitivity adds a fixed delay after selecting evidence, without a lookup queue or subsequent correction. The comparator charges 16 ms per visual or command update and coalesces adjacent waiting pictures. These workloads differ.

## Fixed-trace replay

We reuse three worlds and three timing schedules with 32 pairs of histories per group. The 1,566 resume windows include 1,371 with an opportunity. Seeds 5191, 5192 and 5193 gave identical per-group outputs and count once. Reused clocks and histories preclude treating these as independent trials. The simulated deadlines do not measure model runtime, OS input or action completion.

|Policy and service|Proposed|Cancelled|Correct|Unavailable|Wrong target|Misses|Correct ≤30 ms|Correct ≤60 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Recurrent coalescing 16 ms|1164|51|941|172|0|430|0|370|
|Zero-cost recurrent / precompute 0 or 16 ms|1273|30|1055|188|0|316|125|885|
|Precompute 32 ms|1273|30|1055|188|0|316|123|885|
|Precompute 64 ms|1273|31|1049|193|0|322|119|847|
|Precompute 256 ms|45|1|29|15|0|1342|0|3|
|Flat precompute 16 ms|1236|32|0|327|877|1371|0|0|

At 16 ms, none of 6,768 commands queued. Every proposal came from a new picture. At 256 ms, 5,796 commands queued and 1,512 tables expired before use. Removing the stack lost the suspended target on this suite, where interruptions deliberately select a different target. This inference-time ablation says little about models trained without a stack.

**Deadline sensitivity.** With 16 ms command service, charging 1 or 4 ms for lookup reduced 30 ms successes to 100 and 6, with 1,050 and 1,020 correct overall. Delaying publication alone by 4 ms also left 6 within 30 ms. The two 4 ms interventions generated different proposal counts, 1,273 and 1,251 respectively.

**Errors despite earlier decisions.** In 132 of 188 false actions the target was available at source time and unavailable by lookup. In the other 56 it became unavailable during dispatch lag. Of the previously correct windows, 87 became false actions, while 105 previously false actions became correct. In zero-based episode 2 of `rapid/one`, a resume at 624 ms used evidence from 690.900 ms at 729.701 ms. The target was unavailable at dispatch at 737.701 ms. The baseline dispatched on that evidence 16 ms later when the target was available again. This example cannot justify adding a universal delay.

**Exploratory structure check.** Across all 16 entries of each of 174 tables per seed, the same output could be obtained by predicting a single target under full visibility and testing its bit. This suggests a single-target head with independent visual confirmation. Generalization beyond these four bits remains open. Exhaustive enumeration scales exponentially with the number of buttons.

## Reproduction

Each seed stores a command digest, two sets of tables, proposals, timing and scores. Tables are hex in episode and resume order with 16 bytes per table. Bit zero represents the first button. Proposal fields are episode, resume time, lookup time, source time and action ID. Times are in microseconds. The first command replays scheduling and scoring. The second also retrains on one CPU thread and verifies all table entries.

```sh
python -B -m openskydive.flow.precompute --verify research/flow/precompute.json.gz
python -B -m openskydive.flow.precompute --verify research/flow/precompute.json.gz --refit
```
