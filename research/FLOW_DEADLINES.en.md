# Flow · Can a resumed task act before its next command?

[Next experiment · Revising a pending action](FLOW_REVISIONS.en.md)

[简体中文](FLOW_DEADLINES.md) · [Prior delivery experiment](FLOW_DELIVERY.en.md) · [Scheduler](../openskydive/flow/deadline_stream.py) · [Forecast gate](../openskydive/flow/deadline_gate.py) · [Scoring](../openskydive/flow/deadline_score.py) · [Replay](../openskydive/flow/deadlines.py) · [Archived decisions](flow/deadlines.json.gz)

**Reacting to arrivals improved correct dispatch counts in all nine conditions at 8 ms of simulated dispatch lag.** With variable occlusion and four Reader threads, it raised successes from 109 to 116 of 132 opportunities. Only 18 met the 30 ms deadline. Requiring confirmation cut false actions from eight to five and eliminated every 30 ms hit. A learned forecast gate never exceeded the ungated arrival policy in success count at this lag.

## One attempt per resume

Each world reuses 32 pairs of synthetic 128-slot histories, with 16 ms per slot and 174 resume commands. The two members differ in initial focus. Rapid resamples object availability between scripted events. Persistent redraws less often. Both hide objects for three slots at resume. Variable uses persistent dynamics with zero to seven hidden slots. The task supplies command and focus signals directly. Four object availability bits come from [archived visual predictions](flow/reconfirm.json.gz). Only the delivery clocks come from measured video runs, with eight traces each for one and four CPU Reader threads. The reordered condition adds 80 ms to every fifth four-thread delivery and duplicates every seventh at its original arrival plus 120 ms.

Each resume opens a window that ends at the next command or episode end. The policy can propose once using a visible target from a source drawn at or after the resume. Dispatch at or beyond the window end is cancelled, even if the next command requests the same target. The simulator checks availability at **proposal time plus lag**. A window counts as an opportunity if the intended target is ever available. A miss is any opportunity without a correct dispatch. False actions occur when the target is unavailable at dispatch. No issued action selected the wrong target while the intended one was available.

- **Periodic** runs at the final microsecond of each slot. Its raw actions reproduce the [previous boundary control](flow/delivery.json.gz).
- **Arrival** runs at command onset and whenever a delivery advances the newest source timestamp. Simultaneous events share one decision. Stale and duplicate sources cannot roll back the state.
- **Confirm** waits for the same positive action on a second, strictly newer source. A negative observation clears the pending confirmation.
- **Forecast** gates Arrival with a 12-unit GRU shared across objects. It sees each bit, mean availability, evidence validity, source age, decision interval and resume pulse. It requires a predicted probability of at least 0.8 that the object will remain available at dispatch. Training uses 384 independent synthetic pairs, simulated clocks and 320 updates. Only observed positives with an in-range 8 ms target contribute to training.

## Results at 8 ms

Each pair of numbers gives **correct / false** dispatches. The deadline column counts correct Arrival dispatches within 30 ms of the first actual target availability in the resume window. The three Forecast columns follow training seeds 5191, 5192 and 5193 on the same histories. All other columns agree across seeds.

| World and clock | Opportunities | Periodic | Arrival | Confirm | Forecast 5191 | Forecast 5192 | Forecast 5193 | Arrival ≤30 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rapid · one | 174 | 109/36 | 110/38 | 85/28 | 60/20 | 8/1 | 33/12 | 0 |
| Rapid · four | 174 | 109/50 | 120/50 | 115/36 | 34/16 | 4/1 | 13/5 | 24 |
| Rapid · reordered | 174 | 112/48 | 117/47 | 109/37 | 37/10 | 1/0 | 25/5 | 18 |
| Persistent · one | 151 | 109/12 | 112/11 | 90/9 | 112/11 | 107/11 | 107/11 | 0 |
| Persistent · four | 151 | 126/10 | 136/10 | 121/7 | 135/10 | 136/10 | 128/9 | 27 |
| Persistent · reordered | 151 | 125/10 | 130/8 | 117/7 | 128/8 | 130/8 | 125/8 | 22 |
| Variable · one | 132 | 95/11 | 98/9 | 81/7 | 96/9 | 96/8 | 88/8 | 0 |
| Variable · four | 132 | 109/10 | 116/8 | 108/5 | 114/7 | 116/8 | 99/8 | 18 |
| Variable · reordered | 132 | 109/9 | 116/7 | 107/6 | 114/7 | 116/7 | 105/7 | 16 |

Periodic and Confirm registered zero 30 ms hits across all conditions at 8 ms. Arrival also increased false actions on rapid one-thread traces. In the rapid reordered condition, Forecast seed 5192 achieved zero false actions by proposing just once in 174 opportunities.

The preferred trade-off depends on error costs. Applying the earlier illustrative penalty of four per false action and one per missed window gives **48 for Arrival and 44 for Confirm** on variable four-thread traces. On persistent four-thread traces the order reverses to 55 and 58. On rapid four-thread traces both cost more than waiting throughout, at 254 and 203 against 174. A premature false action can also consume the only attempt and incur a miss.

## Dispatch lag and computation

The simulation cancels a queued action on a new command. A newer frame alone does not revoke an existing proposal. The forecaster was trained for 8 ms only. The other two lags test the same fixed policy. The visual model assumes an all-available reference obtained during warm-up. The clock alignment error was estimated at up to 0.54 ms.

The same proposals are rescored at 0, 8 and 24 ms. On variable four-thread traces, Arrival proposed in 128 windows and made no proposal in 46. Forty-two of 174 windows had no opportunity.

| Lag | Correct / 132 | False | Cancelled | Within 30 ms | Within 60 ms |
|---|---:|---:|---:|---:|---:|
| 0 ms | 121 | 7 | 0 | 85 | 121 |
| 8 ms | 116 | 8 | 4 | 18 | 116 |
| 24 ms | 103 | 11 | 14 | 0 | 95 |

Latency percentiles include successes only. At 8 ms, Arrival took 35.0/45.1 ms p50/p95 from first availability in this condition, and 97.2/156.7 ms from resume. No method met 30 ms at 24 ms lag in any condition. A longer lag can occasionally land on a newly enabled target, so correct counts need not fall monotonically.

Periodic always used 8,192 policy steps per world and seed. Arrival used 5,176 on one thread, 11,704 on four and 9,528 with reordering. Its four-thread advantage required 43% more recurrent updates. Confirm and Forecast reuse the arrival stream, with extra gate computation for Forecast. The archive records update counts. Wall-clock compute cost remains unmeasured.

This is open-loop simulation. Instrumented page draw times and clock-aligned Reader completions determine when evidence is usable. The replay assumes immediate inference at a scheduled decision and adds a fixed dispatch lag. It does not measure physical display time, real policy compute, OS input latency or action effects. No mouse or keyboard commands were sent.

## Reproduction

Run from the repository root. Verification reconstructs the schedules, proposals and scores from archived predictions. The second command also refits the models on one CPU thread and compares the regenerated report.

```sh
python -B -m openskydive.flow.deadlines --verify research/flow/deadlines.json.gz
python -B -m openskydive.flow.deadlines --verify research/flow/deadlines.json.gz --refit
```

[Further experiment · Finite policy service time](FLOW_BUDGET.en.md)
