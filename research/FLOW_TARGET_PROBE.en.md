# Flow · Checking a target on demand before dispatch

[中文](FLOW_TARGET_PROBE.md) · [Protocol](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8096060166) · [Previous study](FLOW_ABSENCE.en.md) · [Attribution](../openskydive/flow/absence_attribution.py) · [Request logic](../openskydive/flow/target_probe.py) · [Paired replay](../openskydive/flow/probe_replay.py) · [Per-window records](flow/probe_replay.json.gz)

**On-demand checks reduced empty dispatches but failed the timing requirement.** In 1,152 simulated windows, assuming a selected visibility bit can arrive in 4 ms, correct dispatches rose from 819 to 847 and empty dispatches fell from 152 to 51. Timely hits fell from 51 to 50. No historical full-frame delivery met the 4 ms assumption. Defaults remain unchanged.

## Which errors had usable evidence?

For the 157 empty direct dispatches from seed 85421, the scorer reconstructed both original camera clocks. D is simulated dispatch and C = D − 2 ms. The scorer found the onset of the last uninterrupted absence ending at D, including occlusions and ignoring redraws that preserved state. It verified goal identity, selected-bit predictions at draw time and the newest delivered source. Columns 4–7 partition the errors.

| Mean interval | Empty | Newer evidence | Negative | Late | No recorded draw | Final 2 ms | Correct actions a veto would block |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 ms | 104 | 81 | 17 | 58 | 15 | 14 | 22 |
| 48 ms | 42 | 30 | 8 | 25 | 6 | 3 | 1 |
| 192 ms | 11 | 9 | 3 | 3 | 5 | 0 | 1 |
| Total | 157 | 120 | 28 | 86 | 26 | 17 | 24 |

A negative from the latest source available by C takes precedence. In 11 of those cases the target reappeared and disappeared again. Otherwise, if the final absence began after C, the error belongs to the last 2 ms. For the remainder, a draw between onset and C arriving after C counts as late. In the other cases neither original clock recorded a draw in that interval. Faster delivery might only help a subset of the 86 late cases. This diagnostic uses hidden state only for retrospective scoring.

## Two independent interventions

Seed 85457 supplies fresh scenes at the same three rates and two clock settings. The primary GRU path, visual prediction tables, first proposal and selected target are shared across arms. The proposal at t is due at D = t + 8 ms. Commands win ties. All monitoring arms defer once if the latest evidence available by C reports the selected target absent.

- native uses both existing feeds. early adds a message for every recorded source on the monitor path alone, capping delivery at 4 ms after drawing and preserving earlier native arrivals.
- ask requests the selected bit at t + 2 ms. It assumes immediate drawing and a reply 4 ms later, exactly at C. After a deferral it requests again at D, D + 8 ms and D + 16 ms until a candidate or interruption. both enables early and ask.
- All monitoring arms allow one same-target retry from the first supporting frame drawn at or after D and delivered by D + 22 ms. It incurs another 8 ms, with a final veto opportunity up to 2 ms before retry dispatch. The policy reads the selected bit at delivery and ignores out-of-order older sources.

## Paired results

Each arm has 152 windows with no proposal and 29 pre-dispatch cancellations, leaving 971 eligible proposals. Correct includes timely hits within 30 ms of first visibility. Saved and lost refer to paired transitions relative to direct. Utility is correct minus four times errors. Every proposed identity matched its goal.

| Arm | Held | Retried | Correct | Timely | Empty | Saved | Lost | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0 | 0 | 819 | 51 | 152 | 0 | 0 | 211 |
| native | 66 | 6 | 781 | 51 | 130 | 0 | 38 | 261 |
| early | 126 | 62 | 834 | 50 | 73 | 28 | 13 | 542 |
| ask | 137 | 64 | 847 | 50 | 51 | 33 | 5 | 643 |
| both | 137 | 61 | 846 | 50 | 49 | 34 | 7 | 650 |

Of the 152 original errors, ask converted 33 to correct actions, timed out on 62, cancelled 9 and still missed 48. Three originally correct actions became empty and two were cancelled. The 64 actual retries added a mean 18.25 ms and median 20 ms relative to the original due time. The 1,311 on-demand requests include 20 from proposals cancelled before original dispatch. These counts exclude continuous feed traffic and cannot establish total compute cost.

Only one window crossed the 30 ms threshold, in 12 ms / four, zero-based row 54, resume at 961362 µs. The target first appeared at 978688 µs. The on-demand draw at 1001644 µs correctly reported absence. The target returned around 1002789 µs, before delivery. The retry still hit but took 40.956 ms instead of 28.956 ms. The primary arm exceeded both controls in utility and met the 99% retention, lower error and higher utility requirements. Timely hits declined.

The [timing follow-up](FLOW_PROBE_TIMING.en.md) tests late replies and separately measures a single-target check on resident RGB.

## Verification and scope

```sh
python -m openskydive.flow.absence_attribution
python -m openskydive.flow.probe_replay --verify research/flow/probe_replay.json.gz --refit
python -m pytest -q tests/test_flow_absence_attribution.py tests/test_flow_target_probe.py tests/test_flow_probe_replay.py
```

All three training seeds reproduced the previous actions and controls first. New per-window results match across seeds and are counted once. Omit `--refit` to reuse archived actions. The simulator looks up visual predictions at arbitrary synthetic draw times. Historical full-frame delivery took at least 31.927 ms across 562 one records and 15.005 ms across 1,383 four records. There is no scheduling margin for the first request. The next check should measure a separate region reader and its tail latency. These simulations did not measure live capture, model runtime, real input or task completion latency.
