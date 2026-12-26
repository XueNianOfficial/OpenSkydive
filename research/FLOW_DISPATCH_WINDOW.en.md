# Flow · When does a target disappear between proposal and dispatch?

[中文](FLOW_DISPATCH_WINDOW.md) · [Paired outcomes](FLOW_RISK_ROUTE.en.md) · [Scorer](../openskydive/flow/dispatch_window.py) · [Frozen proposals](flow/risk_replay.json.gz)

**Of 95 short-age errors in the primary condition, 63 targets were already absent at proposal time and 32 disappeared over the next 8 ms.** No newer source arrived during that interval on the recorded schedules. Checking the same queue again would give no new evidence.

## Fixed proposals

This post hoc analysis counts 1,620 resumption windows once because all three training seeds produced identical records. The primary condition advances delivery by a synthetic 8 ms. GRU outputs, original drawing times and commands stay fixed. Proposal time is the delivery event with no extra model compute time. Simulated dispatch does not measure input execution or completion.

Select short ages once using the original proposal time plus 8 ms minus drawing time, at most 30 ms. Of 910 such proposals, 17 were cancelled at or beyond a command or end boundary. The scorer alone reconstructs the requested identity by making every bit visible on a copy. All 893 remaining proposals chose the intended target and it was visible at the source. Of 798 correct dispatches, 11 targets were absent at proposal time and reappeared by dispatch. Rapid, persistent and variable histories accounted for 77, 9 and 9 of the 95 errors.

Reducing dispatch delay from 8 ms to zero drops short-age errors from 95 to 76. It rescues 32 targets that disappeared after proposal time but loses 11 that reappeared and adds two errors from previously cancelled proposals. Under the original delivery clock, short-age errors rise from 45 to 57 instead.

## Varying only simulated dispatch delay

These counts include older evidence. There are 278 windows without proposals under earlier delivery and 311 under the original clock. All wrong-target counts are zero. Timely hits are included in correct and require dispatch within 30 ms of first visibility.

| Delivery advance ms | Dispatch delay ms | Correct | Absent | Cancelled | Timely |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 1,154 | 155 | 33 | 511 |
| 8 | 6 | 1,168 | 163 | 11 | 582 |
| 8 | 4 | 1,180 | 155 | 7 | 655 |
| 8 | 2 | 1,192 | 148 | 2 | 695 |
| 8 | 0 | 1,209 | 133 | 0 | 763 |
| 0 | 8 | 1,107 | 141 | 61 | 131 |
| 0 | 6 | 1,109 | 156 | 44 | 221 |
| 0 | 4 | 1,130 | 155 | 24 | 309 |
| 0 | 2 | 1,151 | 156 | 2 | 430 |
| 0 | 0 | 1,154 | 155 | 0 | 511 |

## A last look before dispatch

For each uncancelled proposal, look for a strictly newer source delivered after the proposal and up to and including dispatch. Allow zero processing time. The two schedules yield 1,309 and 1,248 eligible proposals, with **zero newer observations in either condition**.

A separate hypothetical intervention adds one independent observation per proposal at the original dispatch time minus a processing budget. The budget covers acquisition, delivery, vision and the irreversible final interval. Reuse the same visual prediction tables and block the action if the selected target appears absent. There is no retry. Command cancellation takes precedence. No real additional capture channel was measured.

| Delivery advance ms | Budget ms | Errors blocked | Correct blocked | Blocked errors sharing dispatch slot |
|---:|---:|---:|---:|---:|
| 8 | 8 | 100 | 29 | 87 |
| 8 | 4 | 135 | 16 | 129 |
| 8 | 2 | 146 | 14 | 142 |
| 0 | 8 | 95 | 56 | 68 |
| 0 | 4 | 118 | 34 | 101 |
| 0 | 2 | 134 | 20 | 125 |

No timely hits were blocked but every condition lost other correct dispatches. **The high count with a 2 ms budget depends on the simulator.** Of 146 blocked errors in the primary condition, 142 share a 16 ms state slot with dispatch. Within that slot, the environment cannot change. Further work needs independently timed continuous changes and measurements of actual acquisition and processing delays. Defaults remain unchanged.

The [continuous monitor study](FLOW_CONTINUOUS_MONITOR.en.md) removes fixed 16 ms environment slots and measures veto costs across two replay clocks.

## Reproduction

```sh
python -m openskydive.flow.dispatch_window
python -m pytest -q tests/test_flow_dispatch_window.py
```

The program verifies the archive digest, checks the supporting observation for each proposal, compares every delay with the original scorer and prints counts by world and age cohort as well as totals.
