# Flow · When does another correction pay off?

[简体中文](FLOW_REACQUIRE.md) · [Previous study](FLOW_SERVO.en.md) · [Routing](../openskydive/flow/reacquire_control.py) · [Expert](../openskydive/flow/reacquire_expert.py) · [Simulation](../openskydive/flow/reacquire.py) · [Replay](flow/reacquire.json.gz)

**One fresh observation and a second correction recovered many abstentions.** On 96 dropped-frame episodes, retrying with unit gain hit 65 targets. Least squares and a neural expert each hit 96. The retry click took 48 ms longer. Skipping some expert calls did little for median routing latency. When a target disappeared after the last observation, more accurate corrections caused more misclicks. This study stays on a research branch with no change to the default executor.

## A single retry

Starting from main `2d5ffe5` and [the earlier study `1a9d089`](FLOW_SERVO.en.md), replay the 576 frozen guard trajectories. Check the three commands, source frames, landings and first click decision. Each initial state adds two controls derived from the turn trajectory, for 96 groups and 768 cases. All policies and three training seeds share the same test trajectories. This experiment uses synthetic images without Qwen, physical devices or open desktop perception.

| Simulated time | Event |
|---|---|
| 108 ms | Scheduled delivery of frame 6. An accepted click dispatches at 116 ms and ends the episode, even on a miss. |
| 124 ms | After abstaining, wait for frame 7. Stop if the target or hotspot is missing. Predict frame 10 from the last two target observations and their separation. Subtract the hotspot to obtain the residual. |
| 132 ms | Apply one relative movement. Frame 8 captured at 128 ms still shows the prior pointer. |
| 156 ms | Frame 9 arrives. Forecast again from frames 8 and 9. Click only if the new pointer is within 2 pixels per axis of the forecast. |
| 164 ms | Score against the actual target in frame 10. The simulated clock excludes compute. There is no receipt or task completion measurement. |

After frame 7 the world continues at the last velocity, clipping the center to keep a 5×5 button visible. Absent targets remain absent. The controller leaves forecasts unclipped. Three measured displacements come from visible hotspots aligned to commands by capture time. Even with dropped frames, frames 5 and 7 show the second and third landings. The expert sees no scenario name, actual gain, future coordinates or scores.

## Policies

- `guard` stops after abstaining. `unit` sends the residual directly. `analytic` divides the squared command norm by the dot product with observed displacement over the last two moves, clipping inverse gain to 0.8–4/3. The first move carries an extra disturbance and is excluded.
- `dense` calls a small expert on every retry. Four features summarize projected displacement error and magnitude separately for the first move and the remaining two. The 64 tanh hidden units have 320 fixed random parameters and a ridge-fitted readout of 64 weights. Each seed generates 16,384 training sequences with continuous gain in 0.75–1.25. No complete three-move training history matched any of the 181 distinct test histories across the three seeds.
- `routed` passes the residual through unchanged if both absolute coordinates are ≤8 pixels and calls the same expert otherwise. A gain error bounded by 25% gives at most two pixels of error per axis for a fixed in-bounds aim. An offscreen forecast or moving target breaks this argument. Drop case 514 aimed at (59,69), landed at (59,63) and saw a revised target of (59,61). Every retry requires rechecking.
- `masked` always evaluates the expert and discards its output under the same condition. Its commands, landings and clicks match `routed` exactly. The gain envelope defines the threshold. There is no learned gate or change to Qwen.

## Hits / misclicks per 96, with the rest abstaining

Training seed 6131. The final column counts routed expert calls / retries, with 0 for no retries.

| Scene | guard | unit | analytic | dense | routed | Calls |
|---|---:|---:|---:|---:|---:|---:|
| exact | 96/0 | 96/0 | 96/0 | 96/0 | 96/0 | 0 |
| static | 96/0 | 96/0 | 96/0 | 96/0 | 96/0 | 0 |
| motion | 84/0 | 88/0 | 96/0 | 96/0 | 96/0 | 11/12 |
| turn | 0/0 | 37/0 | 96/0 | 96/0 | 96/0 | 82/96 |
| drop | 0/0 | 65/0 | 96/0 | 96/0 | 96/0 | 53/96 |
| vanish | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0 |
| late | 0/0 | 0/37 | 0/96 | 0/96 | 0/96 | 82/96 |
| drift | 0/0 | 37/0 | 8/0 | 13/0 | 21/0 | 82/96 |

- The calibrated and perturbed static, motion, turn and drop cases carry over. Initial clicks yielded 276 hits and 84 misses. Of 408 abstentions, 396 became retries. The other 12 lost their target in the vanish group.
- `late` removes the turn target only at frame 10. Every paired correction and click is identical. A visible cursor cannot reveal a change during the final 8 ms dispatch wait.
- `drift` changes only the retry gain from g to 2−g. Least squares hits 8 and unit gain hits 37. Across seeds 6131, 6132 and 6133, dense hits 13, 13 and 11 and routed hits 21, 20 and 19. Hit and miss counts elsewhere are unchanged across seeds. The winning policy depends on the actuator dynamics.

## Activation and latency

[Single-thread CPU timing](../openskydive/flow/reacquire_timing.py) includes one routing call and its feature computation. It excludes rendering, target reading, retry waiting and dispatch. Windows, Python 3.12.13, NumPy 2.5.5, below-normal process priority. The first seed uses all 396 retries for warm-up, then four rounds balancing position and adjacent order. All [samples](flow/reacquire_timing.json.gz) are retained, including one zero reading below timer resolution.

| Policy | Expert calls | Per-call P50 / P95, µs | Total for 1,584 calls, ms |
|---|---:|---:|---:|
| unit | 0 | 0.1 / 0.2 | 0.2210 |
| analytic | 0 | 0.8 / 1.2 | 1.3125 |
| dense | 1,584 | 19.6 / 30.6 | 33.5290 |
| routed | 1,240 | 19.7 / 30.3 | 26.4036 |

Routed activates the expert on 310 of 396 retries, averaging about 301 expert parameters per retry. Relative to dense it saves 4.50 µs on average, yet wins only 512 of 1,584 pairs. Median paired difference is **+0.20 µs**. Least squares is cheaper here and also hits every stable-gain turn and drop target.

**Post hoc matched-action comparison.** Only 204 history/residual pairs are distinct. A [second four-round run](flow/reacquire_matched.json.gz) deduplicates them and replaces dense with masked, requiring identical commands. Routed uses 146 expert calls per round and wins 485 of 816 pairs. Median paired difference is −0.20 µs. Both the input mix and comparator changed. Neither measurement establishes a corresponding gain in large-model inference or end-to-end click latency.

## Replay

Use a single CPU thread. The first two commands refit all three experts, check uncompressed trajectory bytes, and verify timing inputs, output digests, order and invocation flags. The third collects fresh timings, which will vary, into new files. No weights are published.

~~~sh
python -B -m openskydive.flow.reacquire --verify research/flow/reacquire.json.gz --report research/flow/reacquire_timing.json.gz
python -B -m openskydive.flow.reacquire --verify research/flow/reacquire.json.gz --matched --report research/flow/reacquire_matched.json.gz
python -B -m openskydive.flow.reacquire --output retry-new.json.gz --measure time-new.json.gz
python -B -m pytest -q tests/test_flow_reacquire.py tests/test_flow_reacquire_timing.py tests/test_flow_reacquire_expert.py
~~~
