# Flow · When can a resumed task act again?

[Next experiment on delayed and reordered deliveries](FLOW_DELIVERY.en.md)

[Previous experiment](FLOW_AFFORDANCE.en.md) · [Evaluation](../openskydive/flow/reconfirm.py) · [Rendering](../openskydive/flow/reconfirm_bank.py) · [Contrast](../openskydive/flow/reconfirm_scale.py) · [Video gaps](../openskydive/flow/reconfirm_gap.py) · [Reader bank](flow/reconfirm_bank.json) · [Archived decisions](flow/reconfirm.json.gz)

**Local contrast correction recovered all 64 episodes when only the launcher side of the screen changed.** Whole-screen correction recovered none in that condition. Across simulated video gaps, forcing a wait until fresh evidence arrived outperformed both reusing the last observation and requiring two consecutive positives. A disabled first frame and a small spatial shift still caused failures.

## Where to measure contrast

The frozen Relay Reader processed 32 layouts with all 16 combinations of four available launchers. The [original bank](flow/reader_bank.json), [earlier shifts](flow/shift.json) and new bank use the same checkpoint and layouts. For each seed, the paired classifier trained on opaque and 50% overlays from the opposite 16 layouts. All three comparisons use the same fitted head and the same recurrent policy trained with simulated occlusion.

The **paired** baseline compares current patch contrast with a fixed first-frame reference. **Screen** and **band** rescale the current contrast before that comparison. They sample every eighth pixel along both axes, pool RGB channels and measure the 95th minus the 5th percentile. The multiplier is the reference span divided by the current span, clipped to 0.5–2.0. A zero span gives a multiplier of one. Band uses the full height and a strip extending 128 pixels either side of each predicted cell center, clipped at the screen edges. It receives no transform parameters.

Global and local both use a 25% overlay on disabled launchers. After frame zero, global applies `round(0.79 × RGB + 33)` everywhere and local applies it only to the left half. The full frames differ, yet **all 2,048 corresponding launcher patches are identical**, as are the Reader scores and cells. The two conditions isolate how the choice of reference area affects correction. They share the same local evidence.

Each entry counts complete 128-frame episodes out of 64. The 32 pairs differ only in their initial focus. A single number applies to all seeds. Triples follow seeds 5191, 5192 and 5193, which reuse the same histories.

| Appearance | Paired | Screen | Band |
|---|---:|---:|---:|
| Opaque cover | 29/29/31 | 29/29/31 | 29/29/30 |
| 50% overlay | 64 | 64 | 64 |
| 25% overlay | 64 | 64 | 64 |
| Earlier global drift | 0 | 64 | 64 |
| Global | 0 | 64 | 64 |
| Local | 0 | 0 | 64 |
| Light, 12.5% overlay | 62/64/64 | 62/64/64 | 62/64/64 |
| Faint, 12.5% plus displacement | 12 | 12 | 12 |
| Cold start | 0 | 0 | 0 |

Screen missed 5,679 required actions per seed under local change. Light and faint differ by a translation of five pixels right and three down. Band still missed 1,107/1,399/1,362 actions with displacement. In the cold start, all launchers were disabled in the reference frame. Every method proposed an action on the first frame in all 64 episodes. Contrast correction cannot supply a missing enabled reference.

## Simulated gaps at resume

The simulator suppresses visual evidence on each of 174 resume events and the following three frames. Focus and task events continue. These are deliberately timed losses with known missingness. No video transport ran. The underlying task already hides launchers for the first three frames at resume, so the gap also covers their initial return.

Scoring requires wait on all 696 missing frames. The remaining frames contain 1,927 required waits and 5,569 required actions. The first recovery opportunity is the first observed frame with the requested target available before the next task event. Nine resumes had no such opportunity, leaving 165. An exact episode must also wait throughout every gap.

With band correction, the 25%, global and local conditions gave identical counts at every seed.

| Gap rule | False actions during gaps / 696 | Missed observable actions / 5,569 | Correct first recovery / 165 | Exact / 64 |
|---|---:|---:|---:|---:|
| Hold the last four availability bits | 512 | 0 | 165 | 1 |
| Clear the bits during gaps | 0 | 0 | 165 | 64 |
| Require two consecutive positives per object after a gap | 0 | 214 | 0 | 0 |

Confirmation lasts until the next gap. Later negative frames still suppress the object. In the light condition all three rules also produced 26/0/0 false actions on observed frames. Clearing the bits passed 62/64/64 episodes. Confirmation missed 212/214/214 observable actions. Holding stale evidence still produced 512 actions during gaps per seed.

## Scope and reproduction

This is open-loop replay. A simulator supplies focus and event types, selects rendered states and marks missing frames. Proposals never change subsequent observations. The experiment measures neither real frame loss nor closed-loop task success. Reader-only batch-one CPU p50/p95 was 27.01/29.79 ms for global, 26.88/29.99 ms for local and 27.13/30.31 ms for light. Capture, contrast processing, policy and dispatch are outside those timings.

From the repository root, first verify the archived scores and previous paired controls. The second command refits on one CPU thread and writes to `artifacts/flow/reconfirm.json.gz`. Refitting requires identical rendered RGB hashes.

```sh
python -B -m openskydive.flow.reconfirm --extra research/flow/reconfirm_bank.json --verify research/flow/reconfirm.json.gz
python -B -m openskydive.flow.reconfirm --extra research/flow/reconfirm_bank.json
```
