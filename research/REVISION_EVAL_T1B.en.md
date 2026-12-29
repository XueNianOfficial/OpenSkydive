# T1b · Does a 100 ms change in message timing switch the target?

[中文](REVISION_EVAL_T1B.zh-CN.md) · [Registered test](REVISION_EVAL_CLOCK_B.zh-CN.md) · [T1](REVISION_EVAL_T1.en.md) · [Decisions](revision_evidence/clock_b/decisions.csv) · [Totals](revision_evidence/clock_b/rates.csv)

**The learned gate solved all six queries in 67 of 96 histories. A fixed calibration solved 66.** The difference was +1.04 percentage points, with a paired 95% interval of −4.17 to +6.25 points. This test favors keeping timing information. It offers little evidence for the extra complexity of the learned selector over calibration.

## Why a third playback clock matters

In T1 each endpoint clock has the same correct answer for messages arriving 100 and 200 ms after the drag reached the center. A policy with true onset times and a constant reference of −850 ms could solve both endpoint clocks without using message time.

We kept T1's 48 timed scenes. Each includes a left–right and a right–left history, giving 96 histories. We took the floor of the mean of corresponding frame timestamps to produce a third clock. Halfway between its two event onsets lies a time between −887.5 and −812.5 ms. A request for the event one second ago shifts the reference from −900 to −800 ms as the arrival changes from 100 to 200 ms. The correct target must switch on this third clock. Three clocks and two arrivals make six queries per history.

The time intent is given. All models were frozen, with no language calls, actions or training. M5 selected the same pixels and decoded the same directions on each clock. Both endpoint selections were checked against T1. We registered this test after development and before observing the formal T1 results.

| Selection method | Single /576 | Both on third clock /96 | All six /96 | Both histories, all 12 /48 |
|---|---:|---:|---:|---:|
| Learned gate | 528 | 74 | 67 | 24 |
| Saved frame times, reference +32 ms | 523 | 68 | 66 | 23 |
| Nearest saved frame time | 478 | 51 | 46 | 14 |
| Uniform spacing with the gate | 298 | 10 | 0 | 0 |
| Fixed reference, saved frame times | 448 | 0 | 0 | 0 |
| Fixed reference, true onsets | 480 | 0 | 0 | 0 |
| Actual reference, true onsets | 576 | 96 | 96 | 48 |

Event ordinal and visual direction happened to give the same counts. The two directions are opposite and both were decoded correctly. True onsets are an extra judge signal. The final row checks solvability. The 32 ms calibration moves the reference later and was fitted exclusively to training rows.

The learned gate gained 21/96 histories over direct nearest, or +21.88 points, with a 95% interval of +10.42 to +33.33. Against calibration the gate won 4 scenes, tied 41 and lost 3. Both percentile intervals used 10,000 paired resamples of 48 whole scenes with seed 29122026, preserving both histories within each scene. See [paired results](revision_evidence/clock_b/paired.json).

A deterministic policy that ignores playback time or arrival time cannot solve all six. The two arrival times and one query age still allow a specialized two-case strategy. T1b reuses the T1 scenes and adds no independent scenes or evidence of speech or desktop performance.

## Offline verification

Run `python -m openskydive.revision_memory.clock_audit_interpolate verify` at the repository root. The standard-library verifier derives labels, simple rules, denominators and totals from the recorded decisions and checks [file hashes](revision_evidence/clock_b/verified.json). Rerunning neural predictions requires the checkpoints and the model environment.
