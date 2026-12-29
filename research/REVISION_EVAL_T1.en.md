# T1 · Can playback timestamps change the target when every frame is identical?

[中文](REVISION_EVAL_T1.zh-CN.md) · [Design](REVISION_TIME_DESIGN.md) · [Independent scoring](REVISION_EVAL_CLOCK.zh-CN.md) · [Counts](revision_evidence/clock/rates.csv) · [Paired results](revision_evidence/clock/results.json) · [Three-clock check](REVISION_EVAL_T1B.en.md)

**The learned gate solved both clocks in 211 of 384 pairs, versus 155 for the nearest saved frame time.** Requiring all 16 branches of a sentence to succeed leaves only 3 of 48 sentences for the learned gate. Two separate questions matter. Can the system identify the event onset from two saved images? Can the in-progress drag still finish correctly once the answer arrives?

## From first illumination to release

Two cards light up in succession over 24 historical RGB frames. M5 full_aug 79501 retains two images online. The drag reaches the center at time zero, initially aimed at the first card. A typed Chinese message at 100 or 200 ms now refers to the card whose illumination began about one second before the request. We use **text receipt time** as the utterance time. Ground truth is the closer of the two true onset timestamps to −900 or −800 ms. No speech was recorded or recognized.

A clock pair has identical pixels, prior commands, physical state and endpoint timestamps. Only intermediate timestamps change. The midpoint between onsets falls before −900 on one clock and after −800 on the other, requiring opposite targets. One entire event keeps identical timestamps within each pair. It is the first event for 24 timed scenes and the second for 24. A deterministic policy that sees only the times of one fixed event, with no other clock information, can solve at most half of the pairs and three quarters of individual branches. The largest interval between historical frames is 1,364 ms. These are deliberately irregular schedules.

Each of 96 original synthetic sentences maps to a fresh scene. There are 48 time requests, 32 explicit requests split evenly across first, second, hold and cancel, and 16 ambiguous requests. Hashes of 192 complete formal RGB histories had no matches among 544 training and development histories. Each sentence has left–right and right–left histories, two swap conditions, two arrival times and two clocks. Each pair holds all but the clock fixed. Eight pairs per timed sentence give 384 pairs. **The independent units are the 48 timed scenes.**

One measured Qwen3.5-4B classification per sentence is shared by all policies. All send WAIT pending the reply and apply it at the next available grid step. The controller is frozen 731229. The learned gate averages three training initializations. The uniform control interpolates retained frame indices between the same endpoints and applies the gate. The reply-time arm shifts the reference by the actual background inference delay. The four arms ran 6,144 closed-loop trajectories in a synthetic editor. A further 768 offline trajectories supplied the correct ordinal at the original admission step, retaining the original wait, visual reader and controller.

| Selection | Single /768 | Both /384 | All 16 /48 | 100 ms /192 pairs | 200 ms /192 pairs | Wrong drop | Late | Unfinished |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learned gate | 588 | 211 | 3 | 154 | 57 | 45 | 19 | 116 |
| Nearest saved time | 536 | 155 | 2 | 94 | 61 | 104 | 21 | 108 |
| Uniform timing with gate | 299 | 0 | 0 | 0 | 0 | 305 | 12 | 158 |
| Reply-time anchor | 376 | 76 | 0 | 74 | 2 | 220 | 12 | 164 |
| Offline true ordinal | 638 | 254 | 4 | 192 | 62 | 0 | 20 | 110 |

The learned gate gained 56 pairs over direct nearest, +14.58 percentage points, with a 95% interval of +9.90 to +19.53. It won 26 scenes, tied 19 and lost 3. The gains over uniform timing and reply anchoring were +54.95 and +35.16 points, with intervals of +48.18 to +61.46 and +25.78 to +44.01. Percentile intervals use 10,000 paired resamples of whole scenes with seed 29122026 and no multiplicity correction.

The gain was concentrated at early receipt. The learned gate actually lost four pairs to nearest at late receipt. Giving the correct ordinal at the actual admission step still solved just 62 of 192 late pairs. This reference changes one input and does not enumerate physically feasible alternative actions.

## Selection versus execution

Future swaps do not affect the earlier selection. Deduplicating them leaves 384 decisions and 192 pairs. Both events were retained and both directions read correctly for all 192 timed streams. Of 384 retained timestamps, 206 were later than the event onset. The median error was 14.5 ms, P95 was 176.7 ms and the maximum was 220 ms. A good picture of an event may lose the time when it began.

| Selector | Correct /384 | Both clocks /192 |
|---|---:|---:|
| Learned gate | 358 | 166 |
| Nearest | 331 | 139 |
| Uniform | 192 | 0 |
| Reply time | 234 | 42 |
| Nearest with reference shifted +32 ms | 359 | 167 |

The [constant calibration](REVISION_TIME_OFFSET.md) was registered after development and before formal evaluation. It was fitted to 1,920 training rows only. Learned minus calibrated was −1 pair, or −0.52 points, with an interval of −2.60 to +1.56. Calibration did not drive actions. [Selection counts](revision_evidence/clock/heads.csv) include individual seeds and a control without timestamps. T1's two arrival times have identical targets on a given clock. [T1b](REVISION_EVAL_T1B.en.md) tests sensitivity to arrival time.

## Language, latency and audit limits

- Qwen classified 48/48 time requests and 31/32 other explicit requests correctly. One first-card instruction was classified as time. The four arms solved 453, 456, 448 and 448 of 512 non-time explicit branches. Each solved all branches on 19/32 sentences. Hold and cancel had no new prohibited commands.
- Of 16 ambiguous requests, 7 were classified as unsure, 5 as time, 2 as first and 2 as hold. Each arm issued 100 releases over 7 sentences. This is an exposure count with no success score.
- [Per-call records](revision_evidence/clock/calls.csv) give median, P95 and maximum background answer availability of 161.89, 193.09 and 217.80 ms. Writing four streams of 24 images in a batch took 102.98, 116.98 and 122.03 ms. Foreground work peaked at 42.93 ms per 50 ms grid step, with no recorded overruns. These figures cover one local batched run and do not measure desktop capture or live desktop latency.
- The runner required a shorter background than the original bundle. The first attempt stopped before model startup with zero sentences and zero calls. The sole inference run used the [adapted copy](revision_evidence/clock_transport/inputs.json) with the short background describing an unreleased drag toward the first highlighted card. All 96 sentence bodies, identifiers and ordering match the [original](revision_evidence/clock_inputs/inputs.json) byte for byte. See the [transport record](REVISION_EVAL_CLOCK_TRANSPORT.zh-CN.md).
- The [pre-run numeric rule](REVISION_EVAL_CLOCK_NUMERIC.zh-CN.md) allows at most 0.00002 absolute deviation only for paired continuous direction scores at different batch positions. The largest observed difference was 0.00000429. Pixels, discrete directions, uniform-clock command pairs and matching-layout replay were required to agree exactly. All executed and supplementary trajectories were independently checked.

At repository root run `python -m openskydive.revision_memory.clock_audit_report` with the standard library to check [hashes](revision_evidence/clock/verified.json) and recalculate from anonymous tables. The tables omit raw inference logs and cannot independently recreate the GPU timing.
