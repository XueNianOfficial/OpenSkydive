# Flow · Does sampling cadence help predict disappearance?

[中文](FLOW_RENEWAL.md) · [Previous age rule](FLOW_AGE_CONFIRM.en.md) · [Estimator](../openskydive/flow/renewal.py) · [Generator and scoring](../openskydive/flow/renewal_calibration.py) · [All 45 conditions](flow/renewal_calibration.json)

**With six observations and a fixed 48 ms horizon, using measured drawing gaps reduced the mean Brier score from 0.14922 to 0.14822.** The difference was small. Observed scores got worse in five of nine conditions. This synthetic development study evaluates probability forecasts only. It runs no GRU, reads no real pixels and issues no actions. The previous 7.95% loss in correct dispatches remains unresolved.

## Comparison

A target can change between observations because the world changes quickly or because samples are far apart. Separate clocks let us vary these factors independently.

- Four bits refresh as independent Poisson processes. The common mean interval is 12, 48 or 192 ms per trajectory. Each bit is visible with probability 0.72 at initialization and on every redraw. The correct target and exact visible bits are given.
- Drawings are 7, 17 or 31 ms apart with uniform ±25% jitter. Delivery takes another 8–12 or 23–35 ms. Process arrivals in delivery order, breaking ties by draw time. Only strictly newer sources count. At 360 ms, predict absence at 368 ms conditional on visibility in the latest observation. History spans 250 ms back from the latest drawing.
- Both estimators use the real age at the forecast horizon, the same history and the same 15 candidate renewal rates. Mean intervals are 5 × 2^(k/2) ms for k from 0 through 14, initially equally weighted. For rate r the probability of no renewal is exp(−r × gap). A renewal redraws the bit from its prior. Update the weights by multiplying transition likelihoods across all four bits. The fixed arm replaces only this gap by 16 ms. The prior arm uses age and ignores transitions.
- The scorer knows the true rate. Given visibility, the probability of absence after time d is q = 0.28 × (1 − exp(−r d)). The sampled Brier score is the squared difference between forecast and binary outcome. The expected difference uses squared errors against q since q(1−q) cancels. Only delivered observations, times and target index enter the estimator.

## Development results

Eligible trials receive equal weight. Lower scores are better. Differences are measured-gap minus fixed-gap. Half-widths are 1.96 standard errors clustered over 512 paired seeds. Rows share trajectories and seeds.

| Condition | Eligible / candidates | Absent | Prior | Fixed 16 ms | Measured | Sampled difference ± half-width | Expected difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 6,591 / 9,216 | 1,119 | 0.141102 | 0.135260 | 0.133930 | −0.001330 ± 0.000526 | −0.001249 |
| Full >30 ms | 4,318 / 6,591 | 806 | 0.152757 | 0.145869 | 0.145265 | −0.000604 ± 0.000504 | −0.001071 |
| Missing | 6,638 / 9,216 | 1,404 | 0.167557 | 0.163726 | 0.162483 | −0.001243 ± 0.000453 | −0.001014 |
| Six | 3,339 / 4,608 | 624 | 0.152740 | 0.149223 | 0.148217 | −0.001006 ± 0.000393 | −0.000961 |

Full uses ordinary delivery. Its subset requires the forecast horizon minus the latest drawing time to exceed 30 ms. Missing removes all frames drawn at or after 300 ms. Both delivery ranges are shorter than the blackout, so their latest sources coincide even if reordering changes the history.

The prior, age subset and Six control were added during development. Six samples five gaps backwards from 320 ms with instant delivery. Final drawing, target, outcome and forecast horizon match across cadences. Cell mean predictions span 0.234–0.252 for a 12 ms renewal mean and 0.080–0.100 for a 192 ms mean. The latter still exceeds the true risk of about 0.062.

Measured gaps worsen **expected** scores in 7/18, 10/18 and 4/9 cells for Full, Missing and Six respectively. The **sampled** counts are 8/18, 8/18 and 5/9. Mean gains concentrate at 7 and 31 ms, with little change around 17 ms. The next test should use a frozen policy on independent trajectories and measure timely hits, absent targets, wrong targets and all correct dispatches. Defaults remain unchanged.

## Reproduction

```sh
python -B -S -m openskydive.flow.renewal_calibration --verify research/flow/renewal_calibration.json
python -m pytest -q tests/test_flow_renewal.py
```

Generation and verification require only the Python 3.12 standard library. Use `--output` with a new path to save a report. Seeds range from 0 through 511. Values are rounded to nine decimal places. Recompute the age subset and clustered intervals by rerunning the generator.
