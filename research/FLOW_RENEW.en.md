# Flow · Can one more observation rescue a resumed action?

[中文](FLOW_RENEW.md) · [First response](FLOW_ACTIVATION.en.md) · [One extra check](../openskydive/flow/renew.py) · [Latency sensitivity](../openskydive/flow/renew_latency.py) · [Replay](flow/renew.json.gz) · [Retimed events and actions](flow/renew_latency.json.gz)

**One more prediction recovers actions but rarely meets the 30 ms target.** Among 1,371 resume windows with at least one opportunity, the first eligible frame yields 46 correct dispatches. Waiting for one newer source raises this to 156 and increases actions on absent targets from 3 to 20. Only 2 and 3 respectively are correct within 30 ms of first visibility. Continuous listening achieves 125 timely hits. Those cover all feasible windows on these clocks under a rule requiring visibility at both source and dispatch.

## Setup

Three synthetic environments × one-reader, four-reader and reordered clocks × 32 pairs give 1,566 resume windows per seed. Results are identical for 5191, 5192 and 5193 on the same histories and clocks. Tables report one seed. Use [frozen full actions](flow/activation.json.gz), four predicted visibility bits, explicit focus and commands. The gate has no access to world labels. Extra checks count opportunities to consider predictions of the continuously running policy. No extra visual encoding was performed.

The [source clock](../openskydive/flow/delivery_trace.py) records isolated page draws. Delivery is Reader completion mapped to the page clock. These times do not determine the start of OS capture or physical presentation. The simulated world advances in 16 ms slots. Each resume allows at most one proposal with a nonzero action and a matching visible bit. Dispatch follows 8 ms later. The next command or episode end cancels on ties. Score against world truth at dispatch. The 30 ms deadline starts at first visibility. Application response and task completion are outside scope.

## Cost of one extra check

The initial source must be at least as recent as the resume command. If there is no initial proposal, next takes the first strictly newer source. Post additionally requires a draw at or after initial delivery. Limits of 16 or 32 ms are inclusive and measured from initial delivery. Unbounded arms still stop at the next command or episode end. Continuous listens until its first qualifying proposal. Reusing the same cached output cannot change the initial choice.

| Arm | Extra checks | Of which drawn before initial delivery | Correct at arrival | Correct at dispatch | Absent target | Canceled | No proposal | Timely hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| first | 0 | 0 | 47 | 46 | 3 | 0 | 1,517 | 2 |
| next16 | 869 | 869 | 61 | 59 | 7 | 0 | 1,500 | 2 |
| next32 | 1,460 | 1,380 | 152 | 149 | 19 | 4 | 1,394 | 3 |
| next | 1,487 | 1,407 | 158 | 156 | 20 | 4 | 1,386 | 3 |
| post16 | 0 | 0 | 47 | 46 | 3 | 0 | 1,517 | 2 |
| post32 | 744 | 0 | 89 | 87 | 14 | 0 | 1,465 | 5 |
| post | 1,437 | 0 | 357 | 350 | 68 | 6 | 1,142 | 9 |
| continuous | 6,433 | 1,595 | 1,071 | 1,055 | 188 | 30 | 293 | 125 |

Wrong-target counts are zero. Absent means the requested target was unavailable at dispatch. Arrival uses the same proposals and zero lag. Continuous exactly matches the prior proposals. All 869 extra checks in next16 use drawings made before the first delivery. Another arrival alone cannot confirm a change made after the wait began.

## Timing feasibility

For each window, enumerate all raw arrivals offline, including reordered ones. Require a draw at or after first visibility, delivery plus 8 ms before the next command or end and at most 30 ms after first visibility. The target must be available at draw and dispatch. Assume immediate proposal on delivery. Only the scorer sees world labels.

For sensitivity analysis, keep draws fixed and shift each delivery earlier by the same amount, clamped at its draw. Sort, coalesce ties, discard obsolete sources and run the GRU again on the new sequence. Check the first pair per group against the online API. A zero shift must reproduce the original proposals and scores. Each timely hit is checked against its own source record and source and dispatch labels. In every combination of seed, scene, clock and shift, the timely hit windows coincide with the feasible set above.

| Assumed reduction in ms | No timely source | No match at both times | Timely hits | All correct | Absent target | Canceled | No proposal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,223 | 23 | 125 | 1,055 | 188 | 30 | 293 |
| 4 | 1,040 | 51 | 280 | 1,063 | 188 | 43 | 272 |
| 8 | 779 | 104 | 488 | 1,071 | 202 | 26 | 267 |
| 12 | 636 | 117 | 618 | 1,102 | 192 | 22 | 250 |
| 16 | 543 | 120 | 708 | 1,135 | 164 | 34 | 233 |

**Earlier delivery can increase errors.** With an 8 ms reduction in the rapid world, all correct drops from 347 to 336 and absent-target actions rise from 135 to 155. The single-reader clock gets zero timely hits through a 12 ms reduction. At 16 ms, 16 timely hits use an idealized zero delivery delay. Clock-only controls imposing minimum delays of 1, 4 and 8 ms yield 708, 703 and 629 feasible windows. Shifting the original clock 0.54 ms earlier or later gives 147 and 110 feasible windows. These are sensitivity checks, not confidence intervals.

These results apply only to the synthetic histories, recorded draws, source requirements and fixed lag. A hypothetical reduction cannot establish a real capture speedup. Next measure draw-to-delivery stages and first incorrect proposals on isolated pages, keeping cancellations and final outcomes separate. Defaults remain unchanged.

## Reproduce

```sh
python -m openskydive.flow.renew --verify research/flow/renew.json.gz
python -m openskydive.flow.renew_latency --verify research/flow/renew_latency.json.gz --refit
python -m pytest -q tests/test_flow_renew.py
```

Omit `--refit` to recompute proposals and scores from recorded actions. Refit to verify raw actions. Each runner accepts `--output` with a new path for regeneration.
