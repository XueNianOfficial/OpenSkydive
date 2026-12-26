# Flow · Memory and one retry after a target disappears

[中文](FLOW_ABSENCE.md) · [Decision rule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8095810863) · [Previous monitor](FLOW_CONTINUOUS_MONITOR.en.md) · [Recurrent memory](../openskydive/flow/absence_memory.py) · [Replay](../openskydive/flow/absence_replay.py) · [Records](flow/absence_replay.json.gz)

**The primary arm passed against direct dispatch but lost to fixed gaps.** It intervened in just three of 1,128 windows, all on the one clock with 192 ms mean renewal intervals. One would-be error was cancelled by a new command and one timed out. The only dispatched retry preserved an already correct action after another 27.964 ms. No error became a correct dispatch. These results do not establish an advantage for measured-gap memory. Defaults remain unchanged.

## From mistaken vetoes to a retry

First, the [previous monitor](FLOW_CONTINUOUS_MONITOR.en.md) saw 786 updated target bits, all correctly recognized at drawing time. Of 69 vetoes, 29 targets were visible again at simulated dispatch, including 25 that were visible when the auxiliary observation arrived. [Tests](../tests/test_flow_absence.py) reconstruct occlusions, requested identities and continuous event times.

Seed 85421 generates new histories. The frozen GRU proposes using only the main stream. The monitor combines delivered predictions from both cameras, accepting strictly newer drawing times and coalescing simultaneous arrivals. It stores 15 log likelihoods and the previous observation per scene. All four bits share one rate. Each update discounts previous evidence with a 500 ms half-life in source time. A pair crossing a command boundary applies decay without counting a transition. Offline verification replays prefixes on demand. No real-time overhead was measured.

Nominal dispatch follows the proposal by 8 ms. Stop reading evidence 2 ms before dispatch. Intervention requires a newer drawing with a negative prediction for the proposed target. For renewal rate r, the probability of absence after elapsed time d given an absent start is 0.28 + 0.72 × exp(−rd). Use evidence age at dispatch for d and average over the posterior on 15 rates. The true rate stays hidden. This predicts the endpoint and allows intervening changes.

- Direct always issues eligible actions. Always blocks on any qualifying absence. Prior uses uniform rate weights. Fixed replaces only the transition likelihood gap with 16 ms. Actual uses the measured gap. The last three use a threshold of 0.80. Decay and forecast horizons use measured intervals.
- Retry arms wait once for the same target. Require a supporting drawing taken at or after nominal dispatch and delivered within another 22 ms. A retry costs 8 ms. A newer negative observation up to 2 ms before the second dispatch blocks it. A command or end boundary cancels on ties even if the target is unchanged.

## Paired results

The one and four main clocks each cover three renewal rates, reusing historical timing records and visual prediction tables. There were 169 missing proposals and 17 initial cancellations. Of 942 eligible proposals, 650 received newer evidence and 52 showed an absent target. Each arm had 46 timely hits and no wrong-target actions. Utility equals correct minus four times errors. Cancellations include interrupted retries. Abstentions include no retry and timeouts. There were no second vetoes.

| Arm | Held | Retried | Correct | Absent | Cancelled | Abstained | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0 | 0 | 785 | 157 | 17 | 0 | 157 |
| always | 52 | 0 | 761 | 129 | 17 | 52 | 245 |
| always_retry | 52 | 3 | 764 | 129 | 21 | 45 | 248 |
| prior | 0 | 0 | 785 | 157 | 17 | 0 | 157 |
| prior_retry | 0 | 0 | 785 | 157 | 17 | 0 | 157 |
| fixed | 5 | 0 | 784 | 153 | 17 | 5 | 172 |
| fixed_retry | 5 | 1 | 785 | 153 | 18 | 3 | 173 |
| actual | 3 | 0 | 784 | 155 | 17 | 3 | 164 |
| actual_retry | 3 | 1 | 785 | 155 | 18 | 1 | 165 |

The primary actual_retry arm retained at least 99% of correct dispatches, preserved timely hits, strictly reduced errors and improved utility relative to direct. However, fixed_retry prevented two more errors and scored eight points higher. Always_retry had the highest utility but lost 21 correct dispatches, exceeding the 1% limit. This simulation cannot establish device throughput, completion latency or real-world retry safety.

The [on-demand follow-up](FLOW_TARGET_PROBE.en.md) traces all 157 empty dispatches and compares earlier delivery with new on-demand samples.

## Verification

```sh
python -m openskydive.flow.absence_replay --verify research/flow/absence_replay.json.gz --refit
python -m pytest -q tests/test_flow_absence.py
```

Each training seed reproduced all previous actions first. The three complete runs matched on the new histories and are counted once. Omitting `--refit` recomputes decisions and outcomes from archived actions. No real input was issued.
