# Flow · Learning when to act

[简体中文](./FLOW_TIME.md) · [Model and generator](../openskydive/flow/time_policy.py) · [Tests](../tests/test_flow_time.py)

**Learning target selection and timing it with an explicit integer clock yielded exact decisions on observed events in this experiment.** At 399 versus 400 ms the GRU with an integer clock passed all 128 pairs. The GRU trained to predict actions from intervals passed only 0–1 pairs. The new method needs extra target supervision, a known threshold and reset rules. With dropped frames, checking against the full history reduced the result to 108/128 trajectories. This CPU experiment uses synthetic visibility events. It runs no video decoder, desktop actions or language model.

## Task and models

Each frame has four bits indicating whether objects A and B are visible and whether the user just selected A or B. A new instruction lasts one frame. Training allows at most one target change. Each output is wait, select A or select B. The clock starts at the first sighting of the requested object and permits action at the first sample at or beyond the default threshold of 400 ms. A disappearance or a new request resets it. A target already visible before a revision receives no time credit.

- **GRU** and **GRU with intervals** use the same initialization, 24 hidden units and minibatches. The fifth input is zero or the adjacent sampling interval divided by 100 ms. The first interval is zero.
- **Gated clock** uses a 24-unit GRU to predict two continuous gates from the four event bits. Each of two built-in accumulators updates as `z[t] = g[t] · (z[t-1] + g[t-1] · Δt/100)`. Framewise cross-entropy trains the gates, threshold and scale.
- **GRU with integer clock** uses the same training trajectories, network and optimizer as the plain GRU. Additional framewise supervision teaches the GRU to predict the visible requested object A, B or neither. The clock adds integer milliseconds only if both adjacent predictions are the same nonempty target and there is no new instruction. The program supplies the threshold and reset conditions. This extra supervision and prior knowledge preclude attributing timing to the GRU alone.
- **Rule clock** tracks the requested object and uses the known 400 ms threshold. It independently implements the scoring rule online. Its perfect score checks consistency with that rule.

Learned models receive no labels, cumulative duration, frame index or total frame count. They use current and past observations, instruction pulses and the timing allowed for their arm. Each seed generates 4,096 training trajectories of 24 frames with integer gaps sampled uniformly from 30 to 90 ms. Each model trains for 500 Adam steps with batches of 96. The original evaluation suites use seed 94117. The generator rejects exact matches with held-out four-bit observation histories even if the timings differ.

## Changing the threshold with frozen visibility predictions

The same GRU predictions drive 400, 250 and 650 ms thresholds without retraining. Two stress suites use seed 94121, each with 64 trajectories of 64 frames. Instructions arrive on frames 1, 16, 32 and 47. One suite repeats a single target four times and the other alternates between targets. They share images and timing. Both objects stay visible throughout half the trajectories. In the rest each object is absent with probability 8% per frame. Passing a trajectory requires all four requests to fire correctly or stay silent as appropriate.

Every seed matched the rule clock frame by frame across the nine conditions below. The table counts requests requiring an action. All other requests require silence. At each threshold the regular suite passed 128/128 trajectories and each stress suite passed 64/64, including 192/192 follow-up instructions per stress suite. The 250 and 650 ms limits are supplied directly without retraining. Extracting a duration from language remains untested.

| Suite | Requests | Fire at 250 ms | Fire at 400 ms | Fire at 650 ms |
| --- | ---: | ---: | ---: | ---: |
| Regular | 226 | 140 | 93 | 42 |
| Reissue | 256 | 253 | 234 | 191 |
| Alternate | 256 | 253 | 233 | 188 |

## Same observations, different timing

Each suite has 128 pairs. One trajectory in each pair should always wait and the other reaches the threshold. Both have identical observations, instructions, frame count, total duration and interval multiset. Swapping earlier intervals with intervals during the target dwell changes the answer. Half the pairs switch to an object that is already visible.

Triples follow seeds 4121, 4122 and 4123. The deterministic rule runs once. A pair passes only if both final decisions match the target or wait label. A deterministic model without time sees identical inputs and can get at most one trajectory in each pair right.

### Randomized permutations and threshold probes

Three independent held-out suites use seeds 94118, 94119 and 94120. Each pair keeps the first and last three actual gaps identical and permutes intervals at three random interior positions. We counterbalance two pairs at a time, one with an early dwell onset and the other with a later onset. Moving from short to long changes the later pair's three intervals by `+d, −2d, +d`. Only the last change counts toward its dwell. The earlier pair uses the opposite permutation and includes the last two changes. Both dwells grow by `d`, while the gap distribution at every fixed position remains exactly balanced across classes. Only the final sample of the positive trajectory qualifies for action in all three suites.

The single-gap baseline predicts fire or wait. At each of the 23 actual gap positions we fit a majority lookup for every exact millisecond value on the same evaluation rows. Even this upper bound scores 128/256 at every position in all three suites. The first-gap rule below 55 ms also scores 128/256 throughout. This check leaves open combinations of gaps and cues that depend on when the target appears.

| Method, both final decisions correct out of 128 pairs | 387 vs 413 ms | 399 vs 400 ms | 399 vs 401 ms |
| --- | ---: | ---: | ---: |
| GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| GRU with intervals | 20 / 6 / 10 | 0 / 0 / 1 | 1 / 1 / 1 |
| Gated clock | 8 / 14 / 17 | 1 / 0 / 0 | 0 / 2 / 0 |
| GRU with integer clock | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Rule clock | 128 | 128 | 128 |

On individual final decisions at 387 versus 413 ms, the GRU with intervals scored 144, 134 and 136 out of 256. The gated clock scored 109, 123 and 116. All three probes stay within the 30–90 ms training interval range. They also narrow the timing margin relative to the original controls, so the drop cannot be attributed solely to the original cue.

### A shortcut in the original controls

In the original swap suite the last interval alone distinguishes fast from slow. The shared-tail control moves the last two gaps before the dwell and sets both final intervals to 50 ms. **In both suites, firing when the first interval is below 55 ms still classifies every final fire/wait decision correctly, 256/256.** This baseline ignores target identity. We retain the original results as diagnostics. They cannot establish that the model accumulates duration. The suites reuse observations and cannot be pooled as independent samples.

| Method | Swap, both final decisions / 128 pairs | Shared tail, both final decisions / 128 pairs | Shared tail, exact first firing / 128 |
| --- | ---: | ---: | ---: |
| GRU | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 10 |
| GRU with intervals | 118 / 123 / 124 | 112 / 115 / 118 | 64 / 78 / 67 |
| Gated clock | 128 / 128 / 128 | 103 / 105 / 110 | 13 / 22 / 26 |
| GRU with integer clock | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 |
| Rule clock | 128 | 128 | 128 |

Exact first firing requires the correct target and sample on requests that should trigger an action. On the shared-tail control the gated clock fired late 90, 83 and 85 times. The GRU with intervals fired late 47, 47 and 51 times.

## Rate changes, dropped frames and revisions

The regular suite has 128 trajectories, 98 with revisions. The rate-change suite reuses the observations and switches between 17 ms and 125 ms gaps halfway through, equally often in each direction. The dropped suite keeps 12 frames per regular trajectory, including every instruction and both endpoints. Gaps reflect the retained timestamps. A trajectory passes if every request has the correct first firing, including silence when required. The last column scores only the replacement request.

| Method | Regular / 128 | Rate change / 128 | Dropped / 128 | Rate-change revisions / 98 |
| --- | ---: | ---: | ---: | ---: |
| GRU | 62 / 59 / 58 | 22 / 22 / 23 | 48 / 49 / 48 | 43 / 43 / 43 |
| GRU with intervals | 101 / 98 / 81 | 87 / 84 / 91 | 66 / 63 / 73 | 80 / 75 / 81 |
| Gated clock | 93 / 97 / 99 | 83 / 108 / 107 | 69 / 72 / 72 | 81 / 85 / 88 |
| GRU with integer clock | 128 / 128 / 128 | 128 / 128 / 128 | 128 / 128 / 128 | 98 / 98 / 98 |
| Rule clock | 128 | 128 | 128 | 98 |

**Two endpoints cannot reveal what happened inside the gap.** Dropped-frame scoring restarts from the retained observations and assumes continuous presence between adjacent visible sightings. Comparing those labels with the original labels at the retained timestamps yields differences in 22/128 trajectories and 39/1,536 frames. An object visible at 0 and 400 ms may have disappeared at 200 ms. A video integration should separately test pausing or reconfirming after long gaps.

Against the full history at retained timestamps, every seed of the GRU with integer clock passed just 108/128 trajectories and 88/98 revised requests. Of the 83 requests requiring action, 71 fired correctly, one fired early, nine fired late and two were missed. Eight of 143 requests requiring silence triggered a false action. The rule clock produced identical outputs. Even perfect target predictions on visible frames leave gaps unresolved.

`explicit_clock.stress` holds the stress observations, intervals and 400 ms labels. `explicit_clock.runs` stores predicted target streams, gate errors and action outputs and counts per threshold. The dropped-frame check against full history is stored in `against_full_at_kept`.

## Reproduce

Run in the project environment from the repository root. The experiment uses one CPU thread.

Training and archive reproduction use a single CPU thread. The regression suite also runs with the machine's default thread count. The no-time GRU test swaps each pair's intervals while keeping observations at the same batch positions, requires exact logit equality across the two passes, and separately requires identical actions for the two rows at every step. This isolates the effect of the time input from cross-row rounding. On the local 24-thread run with seed 4121, the old cross-row comparison showed a maximum absolute difference of about `5.96e-8` with no action changes across the five suites.

```powershell
python -B -m pytest -q tests/test_flow_time.py
python -B -m openskydive.flow.time_policy
```

The local file `artifacts/flow/time.json` contains each test trajectory, framewise predictions per seed, error counts, training input digests and retained frame indices. The `single_interval` field records the gap baselines. The three new suites are `balanced`, `boundary400` and `boundary401` in table order. Rerunning overwrites the file. Each hex digit encodes a frame, from least significant bit to most significant bit in the order A visible, B visible, new A request, new B request. `dt_ms` stores adjacent intervals. In `truth` and `outputs`, `.` means wait and `A` or `B` identifies the target. In the paired suites consecutive rows form pairs in short-then-long order. All seeds use the same test data, so between-seed variation describes this experiment only.
