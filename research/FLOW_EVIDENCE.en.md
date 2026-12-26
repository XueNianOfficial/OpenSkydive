# Flow · When should a resumed task wait?

[Next experiment on first-frame object memory](FLOW_AFFORDANCE.en.md)

[Resume experiment](FLOW_RESUME.en.md) · [Training](../openskydive/flow/evidence_policy.py) · [Reader](../openskydive/flow/evidence_reader.py) · [Evaluation](../openskydive/flow/evidence.py) · [Reader scores](flow/reader_bank.json) · [Predictions](flow/evidence.json.gz)

Training the recurrent policy to wait during occlusion brought all three seeds to **64/64 complete episodes** with accurate availability signals. A faint disabled state exposed a separate failure. The frozen Reader treated every disabled launcher as available at its default threshold. Even after calibration, only **2/64** occluded episodes passed per seed.

## What changed

Both arms train the same 7,853-parameter stacked GRU on 768 pairs of 56-frame histories for 600 Adam updates. Seeds 5191, 5192 and 5193 match initialization and minibatch order across arms. The original training set makes all targets available at every event. In the augmented set, each event independently leaves the display unchanged (40%), hides a random nonempty proper subset of A–D (40%) or hides all four (20%). Masks last 1–6 frames, are shared within pairs and use no target labels. A newly hidden requested action becomes a wait.

Each evaluation suite reuses 32 pairs of 128-frame histories across seeds. The 64 episodes differ within each pair only in the first focus cue. An exact episode requires every frame to match. In `occluded`, each resume hides all targets for three frames. There are 174 resumes across 64 episodes per seed. The scorer looks for the first frame with the restored target available, starting at the resume and stopping before the next event. A pair earns first-visible credit only if both members succeed at every such return.

With ideal inputs, the original policy passed 37, 32 and 17 episodes. Its 65, 69 and 126 false actions all occurred on the resume frame. A veto that replaces a proposal with wait when its target lacks current evidence restored 64/64 for each seed. Augmentation alone reached the same result. **Every condition** on this suite scored 174/174 at first visibility and 32/32 paired, including models that acted too early.

## Disabled launchers as hard negatives

The frozen Relay Reader saw 32 layouts × 16 availability masks per appearance. The renderer changed only unavailable tiles, keeping a namesake window open in some cases. An opaque cover removed the tile. A 50% or 25% overlay left increasingly recognizable disabled icons. Each appearance has 1,024 enabled and 1,024 disabled bits. At a threshold of 0.5, the Reader falsely enabled 0, 588 and 1,024 disabled bits respectively, with zero false negatives. Among the 256 disabled cases with a matching open window, it falsely enabled 0, 116 and 256.

Two-fold calibration fit one threshold per held-out half using all masks from the other 16 layouts at 100% and 50% opacity. It minimized bit errors, breaking ties toward fewer false enables. The resulting thresholds were 0.9980945 and 0.9987339. False enables fell to 0, 0 and 692. Each appearance lost eight true positives. The 25% appearance was excluded from fitting.

The table shows augmented policy proposals on `occluded` before any veto. Counts match for all three seeds. False actions count frames with a non-wait prediction among 2,449 required waits, including the 174 resume frames. Misses count waits among 5,743 required actions. These are simulated decisions. A sustained error counts once per frame.

| Evidence | Exact / 64 | False actions | False on resume / 174 | Misses |
|---|---:|---:|---:|---:|
| Ideal or opaque at 0.5 | 64 | 0 | 0 | 0 |
| Opaque calibrated | 62 | 0 | 0 | 50 |
| 50% at 0.5 | 5 | 1,370 | 95 | 0 |
| 50% calibrated | 62 | 0 | 0 | 50 |
| 25% at 0.5 | 0 | 2,449 | 174 | 0 |
| 25% calibrated | 2 | 1,651 | 112 | 50 |

The veto changed no augmented proposals. It relies on the same four bits as the policy, so false enables can pass both checks. The other suites show the same weakness. For `once`, `twice`, `dense` and `nested3`, the augmented policy passed 64/64 each with ideal inputs. Calibrated 50% scores yielded 62, 63, 62 and 62 passes. Calibrated 25% scores yielded 4, 1, 16 and 1.

## Scope and reproduction

The simulator selects a cached observation by layout and availability mask. Only four thresholded Reader bits replace the availability channels. Focus, event types and stack operations remain supplied. The same layouts recur across suites. The policy never receives pixels, and actions cannot change the scene. Reader-only CPU inference took about 26 ms median and 30.5–30.7 ms at p95 for batch size one. This excludes capture, policy and dispatch. The experiment issues no desktop inputs.

From the repository root, verify the archived predictions and counts against the frozen bank and prior baseline, then optionally retrain both arms on one CPU thread.

```sh
python -m openskydive.flow.evidence --bank research/flow/reader_bank.json --verify research/flow/evidence.json.gz
python -m openskydive.flow.evidence --bank research/flow/reader_bank.json
```

To regenerate the visual observations with a local Relay checkpoint, run the following separately. Both commands write to `artifacts/flow/`. The archive binds the full bank by SHA-256 after newline normalization. A new timing measurement changes that digest.

```sh
python -m openskydive.flow.evidence_reader --reader artifacts/relay/observer.pt
python -m openskydive.flow.evidence
```
