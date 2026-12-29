# M3 · Five readers tie on ordinary development scenes

[中文](REVISION_MEMORY_TRAIN_READER.md) · [Preregistered protocol](REVISION_MEMORY_TRAIN_READER_PLAN.md) · [Earlier memory experiments](REVISION_MEMORY_TRAIN.md)

**All five readers solved every ordinary development case.** This split cannot tell us whether the spatial reader generalizes better. The training team did not inspect any formal evaluation split. This report covers training, development checks and the cost of an independent reader.

## Why separate reading from writing?

Saving an image that contains the cue does not guarantee correct interpretation. We froze the existing M2 online writer and ran each reader twice, once with the actual two retained images and once with the first frame of each event supplied by the offline evaluator. Each reader saw the ordered RGB images and the screen at the request boundary. Timestamps served only to check order. No color thresholds, boxes, object locations or ground-truth slot IDs were supplied.

The flat reader uses the earlier CNN, pools its spatial features to 2×5, flattens them and combines them with the current image representation. The spatial reader keeps the 6×10 feature grid, compares the history, current features and their absolute differences at each point, and learns a spatial attention distribution. It predicts left or right from the sign of the weighted mean horizontal coordinate across grid centers from −0.9 to +0.9. The horizontal axis supplies a known prior. The method does not guarantee exact translation equivariance.

Each architecture has a second version trained with augmentation. An entire family shares the same translations of up to two pixels per axis, per-channel gains of 0.94–1.06 and offsets of up to five intensity units. No augmentation was calibrated against formal test results.

## Frozen training and ordinary development

The M2 training partition supplied 240 families and 960 histories of 24 frames. The 4,896 cue frames split evenly between directions. Presence was supervised on all frames and direction only on cue frames. Both losses carried equal weight. Seeds 59301–59303 pair with M2 seeds 49201–49203. The four arms had identical initial convolution weights and sampled batches within a seed. Augmented variants received identical transformed pixels. Each update used six families with all four histories. We kept step 600. Peak PyTorch GPU memory was 888 MiB reserved and about 669.5 MiB allocated.

| Reader | Network parameters | Active direction path | Actual cache, both correct | First frames, both correct | Whole CPU batch of 32, P50 / P95 ms |
|---|---:|---:|---:|---:|---:|
| Shared M2 |59,613|59,514|384/384|384/384|28.07 / 30.85|
| Flat |59,579|59,514|384/384|384/384|27.88 / 29.56|
| Flat with augmentation |59,579|59,514|384/384|384/384|27.97 / 30.05|
| Spatial |59,573|57,498|384/384|384/384|33.65 / 36.12|
| Spatial with augmentation |59,573|57,498|384/384|384/384|34.07 / 35.65|

All three initializations reuse the same 32 development families. Each combination of reader and cache answered both directions for 128/128 histories and solved all four histories for 32/32 families per initialization. Actual retention covered both events in every observation, so this split says little about missing evidence. The primary comparison, augmented spatial minus augmented flat, is zero here. A separate integration check used the first augmented spatial reader, full controller 731229, development scene 0 with left followed by right, a target revision after 100 ms and a position swap. Release took effect 350 ms after revision and succeeded. This is a single interface check.

The original M2 reader shares its network with the writer. An M3 reader adds about 59,600 parameters to that writer. The active direction path excludes the presence head and any unused M2 fingerprint head. Timing used one CPU thread and the first initialization, the same batch of 32 actual caches and fork images, five warm-up batches and 40 measured batches per method, with rotating order. It covers input checks, image encoding, direction inference and copying the outputs. The augmented spatial reader took an additional 6.10 ms at the batch median over the augmented flat model. The host was shared. Neither writing, display, action nor language processing is included.

## Reproduction

From the project root, use existing checkpoints to verify the recorded development results. Omitting the controller argument skips the integration check.

```powershell
python -m pytest -p no:cacheprovider -q tests/test_revision_memory_reader.py
python -m openskydive.revision_memory.memory_dev_reader --verify-only --control artifacts/control/locked_731229/full.pt
```

For a fresh run, first prepare the M2 checkpoints and source lock. The CPU training path uses the same update count. Results can differ across devices. The CUDA path checks for an RTX 5090 and applies the same load and memory thresholds as M2.

```powershell
python -m openskydive.revision_memory.memory_fit_reader --device cpu
python -m openskydive.revision_memory.memory_dev_reader
```

`memory_reader.load_reader(path, arm)` accepts `flat`, `flat_aug`, `relative` or `relative_aug`. Call `read(cache,times_ms,current)` or `batch_read` for uncalibrated direction logits. The original run stored weights and logs under `artifacts/memory/readers`, with a verified local backup at `artifacts/memory/readers-lock-dd4c0981`.

| Recorded file | SHA-256 |
|---|---|
| lock.json | `e58a6c55dc60336f4944b4fede6a7e1e9a49a14494891e10f2dac345b8d4e9bb` |
| trained.json | `dd4c09810354c9f866057e1a335a40cdc82b388dffd99dc5a799b51405e79c61` |
| dev.json | `ec2c9fd9d1f87e41e371656b17fc52466e0d2e6067e9a76d9f28b82429f453f4` |
