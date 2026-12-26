# Flow · Can the first screen tell us which buttons still work?

[Next experiment on contrast and video gaps](FLOW_RECONFIRM.en.md)

[简体中文](FLOW_AFFORDANCE.md) · [Previous availability study](FLOW_EVIDENCE.en.md) · [Local features](../openskydive/flow/affordance_bank.py) · [Models](../openskydive/flow/affordance_model.py) · [Evaluation](../openskydive/flow/affordance.py) · [Decisions](flow/affordance.json.gz)

**A clear first frame helped on a stable display. A change in brightness and contrast erased the gain.** Comparing local contrast to the first frame recovered all 64 episodes under a 25% disabled overlay for all three seeds. A simple pixel-distance rule did just as well. With a global display change, both methods passed 0/64. Starting with every launcher disabled caused every reference-based method to act incorrectly on the very first frame of all 64 episodes.

## What the policy sees

The [original bank](flow/reader_bank.json) contains 32 Relay layouts, each rendered with all 16 combinations of four enabled or disabled launchers. The frozen CPU Reader processes each full frame. For each launcher class, we take its highest-scoring grid cell, even at low confidence. A 96 × 96 RGB patch around that predicted center is edge-padded as needed and averaged down to 24 × 24. A reference and its current patch are matched by class. No simulator coordinates enter the cropper.

Each patch yields 12 contrast features. Within each color channel, sort the 576 intensities and subtract ranks 0, 3, 12 and 58 from rank 546 (zero-based). The three learned heads use identical 24 → 16 → 1 networks with a SiLU activation. Unused inputs are zeroed. Each head trains for 160 full-batch Adam updates on enabled-bit labels from the **other 16 layouts**, using only opaque and 50% overlays. Both halves take a turn as the test set. The reference during training is the fully enabled image. At inference the reference is fixed at frame zero, with no future lookup or refresh.

- **Reader** uses a score threshold of 0.5. **Calibrated** reuses the two-fold scalar threshold procedure.
- **Distance** accepts a patch if its mean absolute RGB difference from the reference is below or equal to a fitted cutoff. Both folds chose zero for every seed.
- **Single** uses current contrast alone. **Paired** uses current contrast and its change from the reference. **Change** uses the difference alone.
- **Fused** requires both Reader and Paired to accept. We added this exploratory rule after inspecting a half-fold pilot on the original appearances. The 25% condition had already been examined in the previous study.

Four resulting availability bits feed the same occlusion-augmented stacked GRU as before. Focus cues and event types are still supplied. The simulator uses availability masks to retrieve rendered observations. Decisions cannot change the page. The study evaluates action proposals without an additional veto.

## Exact episodes out of 64

Each entry gives counts for seeds **5191 / 5192 / 5193**. A single number means all three agree. Each seed reuses the same 32 counterfactual pairs of 128-frame histories. The two members of each pair differ only in the initial focus cue. Every frame must match, including waits.

| Rule | Opaque | 50% | 25% | Drift | Faint + shift | Cold start |
|---|---:|---:|---:|---:|---:|---:|
| Reader | 64 | 5 | 0 | 0 | 0 | 0 |
| Calibrated | 62 | 62 | 2 | 20 | 0 | 2 |
| Distance | 64 | 64 | 64 | 0 | 0 | 0 |
| Single | 2 | 52/49/48 | 41/44/42 | 25/23/21 | 2/2/3 | 41/44/42 |
| Paired | 29/29/31 | 64 | 64 | 0 | 12 | 0 |
| Change | 32/31/30 | 64 | 64 | 1/0/0 | 13 | 0 |
| Fused | 64 | 64 | 64 | 0 | 5/6/7 | 0 |

With opaque removal, the Reader's top cell moved away from its initial cell in **1,022 of 1,024** unavailable cases. Comparing patches by class can then compare different objects. Paired falsely enabled 147/155/153 unavailable bits. Requiring Reader agreement eliminated these errors on the original display. The zero-distance control also solved all three stable-display conditions, so these results establish no advantage over exact patch matching there.

## What breaks the reference

The [shift bank](flow/shift.json) uses the same layouts and masks with [fresh full-frame Reader passes](../openskydive/flow/affordance_shift.py). Neither transformation entered fitting. Both take effect **after** the fully enabled first frame. Each bank contains 1,024 enabled and 1,024 unavailable bits. The policy reuses those observations across many frames, so a single detection error can affect many decisions. The new variants test sensitivity within these layouts and histories. They provide no independent population sample.

- **Drift** applies `round(0.88 × RGB + 24)` to the entire 25% overlay scene. All 2,048 predicted cells stayed in place relative to the original 25% images. Paired rejected 1,008/1,024/1,024 of the 1,024 enabled bits. Its action failures therefore persist even with unchanged grid positions.
- **Faint** reduces the overlay to 12.5% and shifts the full screen five pixels right and three down, replicating edge pixels. Relative to 25%, 324 of 2,048 cell predictions changed, including 152 on enabled tiles. The two changes are confounded. Fusion cut false actions but increased missed actions relative to Paired.
- **Cold** uses the original 25% appearance, with all launchers disabled at frame zero. The instruction remains present and the correct first response is wait. The first frame stays in memory. Single falsely acted on 4/3/3 initial frames, Paired on 64/64/64. The test never substitutes a later enabled image.

| Condition and rule | False actions | Missed actions | False at resume / 174 | Correct at first availability / 174 |
|---|---:|---:|---:|---:|
| 25% Reader | 2,449 | 0 | 174 | 174 |
| 25% Paired | 0 | 0 | 0 | 174 |
| Drift Paired | 0 | 5,587/5,679/5,679 | 0 | 3/0/0 |
| Faint Paired | 451/496/565 | 1,107/1,399/1,362 | 29/30/34 | 156/145/146 |
| Faint Fused | 285/323/364 | 2,276/2,487/2,454 | 14/18/22 | 122/114/115 |
| Cold Paired | 2,513 | 5,065/5,679/4,759 | 174 | 24/0/36 |

False actions count **frames** among 2,449 required waits, and misses count waits among 5,743 required actions. Cold changes those denominators to 2,513 and 5,679. All 174 resumes start with three unavailable frames. The first-availability metric checks only the first eligible frame before the next event. An early action can coexist with a perfect first-availability score. No rule selected a wrong target on an actionable frame.

## Reproduction

From the repository root, check archived decisions, calibration, fusion, prior Reader controls and scoring. This does not retrain the heads.

```sh
python -B -m openskydive.flow.affordance --shift research/flow/shift.json --verify research/flow/affordance.json.gz
```

To refit on one CPU thread, use the first command below. Re-rendering requires the original Relay font and matching RGB digests. The optional second command regenerates the shifted observations with the local checkpoint. It writes new timings, which change the file digest. Both commands default to outputs in `artifacts/flow/`.

```sh
python -B -m openskydive.flow.affordance --shift research/flow/shift.json
python -B -m openskydive.flow.affordance_shift --reader artifacts/relay/observer.pt
```

Reader-only CPU p50/p95 was 25.51/27.88 ms for Drift and 25.50/27.49 ms for Faint. These timings exclude capture, local features, policy and dispatch. No real desktop actions or closed-loop latency were measured.
