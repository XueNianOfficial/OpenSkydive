# Flow · Does a visible pointer improve clicks?

[简体中文](FLOW_SERVO.md) · [Pixels](../openskydive/flow/servo_pixels.py) · [Controller](../openskydive/flow/servo_control.py) · [Simulation](../openskydive/flow/servo.py) · [Trajectories](flow/servo.json.gz) · [Timing](flow/servo_timing.json.gz)

**Pointer feedback corrects movement error. A moving target also requires an estimate of its position at click time.** With uncalibrated motion and a static target, the command history control hit 10 of 96 targets, an embedded arrow hit 83, and a separate hotspot hit 96. Each hit just one constant-velocity target. Adding velocity prediction to the separate hotspot recovered 84 hits. The same policy misclicked 84 times when the target disappeared after identical observations. The study stays on a research branch. Defaults are unchanged.

## Inputs and timing

Seed 5191 produces 96 initial configurations, six scenarios and eight policies per configuration, or 4,608 paired runs. A 96×64 synthetic screen contains a 5×5 target and two distractors. The reader knows the target color and dimensions. Requested relative movements are multiplied by a hidden gain of 0.75, 0.85, 1.15 or 1.25, rounded to nearest with ties to even, and clipped to the screen. A disturbance of −6 to 6 pixels per axis affects the first movement before clipping. In the calibrated static control, gain is 1 and disturbance is zero. All eight policies hit 96 times.

- A frame is sampled every 16 ms and delivered 12 ms later. Movement decisions at the scheduled delivery times of frames 0, 2 and 4 take effect after 8 ms at 20, 52 and 84 ms. The click decision at the scheduled delivery of frame 6 is scored at 116 ms on frame 7. A hit requires both absolute axis errors to be at most 2 pixels. Computation, receipts and completion are outside the simulated clock. Frame 1 arrives after the first move but was sampled before it.
- The moving target travels 1–3 pixels per frame on one axis and 0 or ±1 on the other. The turn scenario reverses direction after frame 4. The drop scenario loses frames 3, 4 and 6 and reverses after frame 5 in half the trials. The vanish scenario matches motion through frame 6, then removes the target at 112 ms.
- `hidden` receives the starting position and tracks its own commands. `overlay` reads the top left of an opaque 7×9 arrow template on the RGB image. `hotspot` reads a single marked pixel in channel four, leaving RGB intact. All three locate the target from pixels. The reader rejects a square if a whole edge is occluded. Older pointer observations are adjusted only for movements issued after capture.
- The first three arms aim at the latest observation. The three `lead` variants extrapolate from the last two valid positions and their frame indices. They aim for the arrival of the first two moves, then for frame 7 on both the final move and the click. Plain `lead` uses the separate hotspot. `guard` also requires frame 6 before clicking. `local` adds a 17×17 target search around the previous detection and falls back to a full scan on failure. All clicks require the estimated pointer to lie inside the estimated target.

## Hits / misclicks out of 96, with the rest abstaining

| Policy | Static with error | Motion | Turn | Drop | Vanish |
|---|---:|---:|---:|---:|---:|
| hidden | 10/86 | 1/32 | 0/33 | 0/0 | 0/33 |
| overlay | 83/0 | 1/15 | 8/17 | 3/5 | 0/16 |
| hotspot | 96/0 | 1/28 | 1/31 | 4/4 | 0/29 |
| hidden_lead | 10/86 | 7/89 | 0/0 | 6/90 | 0/96 |
| overlay_lead | 83/0 | 71/0 | 2/0 | 13/36 | 0/71 |
| lead | 96/0 | 84/0 | 0/0 | 21/47 | 0/84 |
| guard / local | 96/0 | 84/0 | 0/0 | 0/0 | 0/84 |

Under static miscalibration the actual first landings were identical, with mean maximum absolute axis error of 7.55 pixels. The final errors for the first three policies were 7.55, 0.61 and 0.19 pixels. The arrow landed inside the target 87 times, including four abstentions. On dropped frames, the freshness check avoided 47 misclicks at the cost of 21 hits. In the turn scenario the direction changes after the final move has been requested. Only clicking or abstaining remains possible.

**Observation limit.** All 768 motion/vanish pairs had identical pre-decision images, moves and click choices. Vision alone cannot distinguish the outcomes under this clock. A follow-up should quantify recovery and extra latency when waiting for another frame and correcting after abstention. It should retain paired changes after the last observation.

## Conditional search costs

`local` matched `guard` on all 576 action sequences, reducing full target scans from 3,744 to 605 with 3,168 additional local searches. Hotspot extraction still scans the full frame. This hand-coded conditional search uses no learned router and leaves Qwen parameters untouched.

[Paired timing](../openskydive/flow/servo_timing.py) used Windows, Python 3.12.13, NumPy 2.5.5 and a single CPU thread at below-normal process priority. Both arms see identical pre-rendered images, with a full warm-up pass and AB/BA order alternating per episode and reversing each round. Each arm has 3,936 timed events per round, including 3,744 image observations with any due decisions and 192 decisions alone. Timing includes pointer reads and excludes rendering, transport, neural inference and dispatch. Both arms slowed in the final round. All samples were retained. Local search was faster on 2,231 of 2,304 pairs, with median paired total compute difference of −80.8 µs per episode.

| Round | Full event P50 / P95, µs | Local event P50 / P95, µs | Median paired local minus full per episode, µs |
|---|---:|---:|---:|
| 1 | 34.9 / 38.4 | 21.7 / 35.7 | −79.50 |
| 2 | 34.9 / 38.7 | 21.7 / 35.7 | −80.40 |
| 3 | 34.8 / 37.9 | 21.7 / 35.7 | −79.50 |
| 4 | 66.6 / 89.6 | 47.1 / 74.7 | −110.95 |

## Replay

The uncompressed trajectory JSON is checked byte for byte. Timing samples are nanosecond arrays in round, case and execution order. The report command reconstructs statistics. Fresh measurements will vary. No display, input device, weights or GPU are required.

~~~sh
python -B -m openskydive.flow.servo --verify research/flow/servo.json.gz
python -B -m openskydive.flow.servo_timing --report research/flow/servo_timing.json.gz
python -B -m openskydive.flow.servo_timing --output timing-new.json.gz
python -B -m pytest -q tests/test_flow_servo.py tests/test_flow_servo_pixels.py
~~~
