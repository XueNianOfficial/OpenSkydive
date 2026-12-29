# Flow · Can disappearance forecasts improve resumption?

[中文](FLOW_RISK_ROUTE.md) · [Decision rule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8094909329) · [Probability model](FLOW_RENEWAL.en.md) · [Routing](../openskydive/flow/risk_route.py) · [Scoring](../openskydive/flow/risk_replay.py) · [Actions and scores](flow/risk_replay.json.gz)

**The gate failed.** Using actual frame gaps improved the mean Brier score for target absence at dispatch. In the primary comparison with delivery shifted 8 ms earlier, this rule removed 21 actions on absent targets relative to direct dispatch but lost 37 correct dispatches. The 3.21% loss exceeded the 1% budget. It gained 17 correct dispatches over fixed gaps at the cost of five additional errors. Defaults remain unchanged.

## Frozen policy on new histories

For each seed, retrain the GRU once under the [previous protocol](FLOW_AGE_CONFIRM.en.md), reproduce every raw action in its new cohort and freeze the model. Seed 85373 generates fresh interruptions and revisions. Seeds 958273 and 958274 generate persistent and variable dynamics. The visual prediction tables, generator and three measured schedules are reused. Only synthetic histories change. Training seeds 5191–5193 yielded identical actions and results across all conditions. Each row describes 1,620 resumption windows per seed. We do not triple the sample count.

Choose once per window, at the first GRU proposal supported by a predicted visible bit and a drawing at or after resumption. Age equals delivery minus draw time plus 8 ms. Up to 30 ms, dispatch immediately. For older observations compare immediate dispatch (direct), unconditional confirmation (age), uniform rate prior (prior), transitions with a fixed 16 ms gap (fixed) and measured drawing gaps (actual). The last three follow age only if risk reaches 0.20, a heuristic based on a cost of four per error and a reward of one per success.

Confirmation accepts a fresh proposal or consecutive distinct sources supporting the same target. An unsupported frame clears confirmation. The rule stays fixed but the GRU can change targets. A command resets pending confirmation. Scene statistics retain strictly newer eligible sources in a 250 ms history within each episode. Synchronous occlusions violate the independent renewal assumption. The forecast receives no environment labels, absolute phase or future clocks.

## Dispatch results

Delivery shifts are synthetic. Timely hits are correct dispatches within 30 ms of first visibility and are included in correct. Held counts windows routed to confirmation. Utility equals correct minus four times errors. All wrong-target counts are zero.

| Shift ms | Arm | Timely | Correct | Absent | Cancelled | No proposal | Held | Utility |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | direct | 511 | 1,154 | 155 | 33 | 278 | 0 | 534 |
| 8 | age | 511 | 1,087 | 126 | 30 | 377 | 432 | 583 |
| 8 | prior | 511 | 1,154 | 155 | 33 | 278 | 0 | 534 |
| 8 | fixed | 511 | 1,100 | 129 | 29 | 362 | 326 | 584 |
| 8 | actual | 511 | 1,117 | 134 | 29 | 340 | 203 | 581 |
| 0 | direct | 131 | 1,107 | 141 | 61 | 311 | 0 | 543 |
| 0 | age | 131 | 1,009 | 127 | 58 | 426 | 698 | 501 |
| 0 | prior | 131 | 1,107 | 141 | 61 | 311 | 0 | 543 |
| 0 | fixed | 131 | 1,026 | 127 | 63 | 404 | 433 | 518 |
| 0 | actual | 131 | 1,042 | 134 | 63 | 381 | 320 | 506 |

For each seed the primary arm had to preserve timely hits, reduce errors and lose at most 1% of correct dispatches against direct, with no more errors and strictly higher utility than fixed. Actual scored 581 against 584 for fixed. Of 203 holds, 141 produced a later proposal and 62 produced none. No target changed. Against fixed, actual removed one error in rapid histories and added four in persistent and two in variable histories.

**Probability scoring uses shared candidates.** With the 8 ms shift, 16 of 432 older direct proposals were cancelled before dispatch. All 416 remaining targets were visible at the source, and 60 disappeared. Brier scores for prior, fixed and actual were 0.123362, 0.126105 and 0.119519. With no shift, 26 of 698 were cancelled, 96 of 672 disappeared and scores were 0.122679, 0.123487 and 0.118914. Predicting absence does not estimate whether waiting will leave time for another useful action. A future test could model this cost on new trajectories.

## Post hoc paired outcomes

The [paired ledger](../openskydive/flow/risk_accounting.py) joins alternatives by resumption window, regenerates the labels and checks the archived scores. The table compares each rule with direct dispatch in the primary condition. A recovery requires a correct dispatch on a window that would have hit an absent target.

| Rule | Held | Absent to correct | Absent to cancelled or missing | Correct to absent | Correct to cancelled or missing |
|---|---:|---:|---:|---:|---:|
| age | 432 | 16 | 33 | 20 | 63 |
| fixed | 326 | 15 | 30 | 19 | 50 |
| actual | 203 | 13 | 21 | 13 | 37 |

**Actual recovered 13 windows but turned 13 other correct dispatches into errors.** The net reduction of 21 errors came entirely from cancellations or missing proposals. Waiting also replaced 37 correct dispatches with cancellations or missing proposals.

Of the 155 direct errors, 95 occurred at ages up to 30 ms where both paths act immediately. Another 11 remained errors under either choice. Even a hindsight selector choosing between the complete direct and age paths must retain at least 106 errors. The corresponding floor without the delivery shift is 45 + 35 = 80 out of 141 direct errors. This bound is specific to the two paths and these histories. Other strategies may change the source, localize again or abstain.

The [dispatch window analysis](FLOW_DISPATCH_WINDOW.en.md) separates targets already absent at proposal time from those that disappear before dispatch.

## Verification

```sh
python -m openskydive.flow.risk_replay --verify research/flow/risk_replay.json.gz --refit
python -m openskydive.flow.risk_accounting
python -m pytest -q tests/test_flow_risk_route.py tests/test_flow_risk_accounting.py
```

Omitting `--refit` replays the archived actions and verifies proposals, common candidate statistics and scores. This simulation sends no real inputs and measures no task completion latency.
