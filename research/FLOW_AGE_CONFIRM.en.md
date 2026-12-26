# Flow · Should older evidence require confirmation?

[中文](FLOW_AGE_CONFIRM.md) · [Decision rule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8094283572) · [Timing study](FLOW_RENEW.en.md) · [Implementation](../openskydive/flow/age_confirm.py) · [Actions and scores](flow/age_confirm.json.gz)

**The primary arm failed its gate.** On new histories with delivery shifted 8 ms earlier, confirmation based on expected age retained all 515 timely hits and removed 9 actions on absent targets. It lost 91 correct dispatches, a 7.95% decline. The predeclared gate required no loss in timely hits, strictly fewer absent plus wrong targets and no more than 1% loss in all correct dispatches for each of three seeds. Defaults remain unchanged.

## Design

Exploration on old histories preceded the public decision rule. New histories were generated afterwards. The experiment reuses the [earlier](https://github.com/XueNianOfficial/OpenSkydive/tree/488dfb2514d57ee35c925baebcec20d1cf59ac49) isolated page draw and mapped Reader completion clocks. Seed 85364 generates a new occluded task set with interruptions, revisions and returns. Seeds 958264 and 958265 give persistent and variable occlusion dynamics. Each world has 32 pairs under three recorded schedules. Layouts, visual prediction tables and the simulator are reused. The tables are per training seed and identical across 5191, 5192 and 5193.

The gate sees only delivered events, timestamps, four predicted visibility bits and policy outputs. A new command clears confirmations. Drawings before resumption cannot qualify. Repeated sources cannot confirm. Each resume permits one proposal. Dispatch follows delivery by 8 ms. A new command or end of the history cancels on ties. Only offline scoring sees world truth. Timely means correct within 30 ms of first visibility.

- Direct proposes when the model predicts a nonzero target supported by the corresponding visibility bit.
- Age follows direct if estimated evidence age at dispatch is at most 30 ms. Older evidence requires consecutive distinct sources supporting the same target. An intervening negative observation clears confirmation. The gate uses delivery minus source plus 8 ms and never sees first visibility.
- Double always requires confirmation. Drop ignores old observations but can act on a later fresh one.
- Rebuild and run the GRU for both clocks. Earlier deliveries are clamped to the source. Old direct actions, proposals and scores must exactly reproduce the reference. Direct and double proposals are also checked against existing independent implementations.

## New histories

Each setting has 1,692 resumes with 1,425 opportunities. No actions target other objects. Absent means the target is unavailable at dispatch. No proposal includes windows with no opportunity.

| Assumed shift in ms | Arm | Correct | Absent | Canceled | No proposal | Timely |
|---|---|---:|---:|---:|---:|---:|
| 0 | direct | 1,079 | 187 | 48 | 378 | 111 |
| 0 | age | 930 | 175 | 85 | 502 | 111 |
| 0 | double | 885 | 171 | 48 | 588 | 0 |
| 0 | drop | 662 | 112 | 37 | 881 | 111 |
| 8 | direct | 1,145 | 169 | 35 | 343 | 515 |
| 8 | age | 1,054 | 160 | 28 | 450 | 515 |
| 8 | double | 951 | 189 | 41 | 511 | 18 |
| 8 | drop | 811 | 105 | 16 | 760 | 515 |

On old histories, direct changes from 1,055 correct and 188 absent to 1,071 correct and 202 absent. On new histories the direction for absent actions reverses. In the old shifted condition the age rule only reduces absent actions from 202 to 199 at a cost of 65 correct dispatches. Age alone does not determine whether the target will disappear. Future measurements should track visual dynamics, first incorrect proposals and final effects separately. No new capture, measured speedup or real input is involved.

## Reproduce

```sh
python -m openskydive.flow.age_confirm --verify research/flow/age_confirm.json.gz
python -m openskydive.flow.age_confirm --verify research/flow/age_confirm.json.gz --refit
python -m pytest -q tests/test_flow_age_confirm.py
```

The first command rescores recorded actions. The second also retrains and verifies raw predictions. Use `--output` with a new path to regenerate.
