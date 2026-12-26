# rstripe01 · Parallel CPU Reader inference on one image

[简体中文](READER_STRIPES.md) · English · [Preregistration](READER_STRIPES_PROTOCOL.en.md) · [Page timing](CAPTURE_VERIFICATION.en.md) · [Calls and model outputs](capture/rstripe01.jsonl.gz) · [Statistics](capture/rstripe01.json) · [Recompute](../openskydive/stripe_study/archive.py)

Follow-up: in the [live page study](READER_PAGE.en.md), P4's median paired difference for first dispatch was only −0.2157 ms. It missed three criteria; H remains the control.

**P4 reduced P50/P95 from 13.35745/16.120975 ms to 8.52875/10.25422 ms, from submission of in-memory RGB until the caller received the prediction.** The median paired difference across images was −4.94205 ms. Grids, scores, cells and downstream replay matched across all 328 images. Total worker cycles for the forwards were 2.133 times H. The registered rule selects P4 for a separately preregistered trial on our page. Default scheduling stays unchanged.

This was fresh inference with real CPU weights on images already used by [18 online memory batches](ONLINE_READER.en.md). No new capture, commands, actions, Qwen, GPU inference or training. Every measured H call also finished below 30 ms. In the earlier page study, only 49/264 first dispatches and 0/264 verified opens took less than 30 ms. Capture waits, acquisition, publication, actions and verification are outside the clock here. Subtracting the offline difference from past queries would not estimate the live effect.

## Crossover on the same input

Protocol `bfb1986`, collector `524b304`. After decoding and checking the 960×576 RGB digest, the caller submitted it to one vision worker. We kept the 480×288 resize, FP32 weights and global pooling. H used the whole frame, S4 ran four stripes in series, P2/P3/P4 ran in parallel and Z4 ran four stripes in parallel without overlap. Normal stripes read an extra 48 input pixels on each side of a cut to cover a receptive field of radius 45. We retained each stripe's assigned columns and pooled once after joining logits. No history or task inputs. Three helper threads stayed available. Only workers performing forwards were restricted to Windows class 1 during those calls.

Six balanced rounds per image gave 1,968 measurements per arm. We subtracted H within image and round, took the median within each image, then the median across images. ΔP95 is the difference between the arms' P95 values. Each P95 uses linear interpolation. Times are in ms. Rounds reuse the same images.

|Arm|Total P50/P95|Maximum|<30|Paired difference|ΔP95|Cycles / H|Result|
|---|---:|---:|---:|---:|---:|---:|---|
|H|13.35745/16.120975|29.0903|1968|0|0|1.000|Reference|
|S4|24.3015/28.61405|38.5442|1909|+10.9435|+12.493075|1.823|Equivalent, slower in series|
|P2|10.4418/12.675235|16.0990|1968|−3.093275|−3.445740|1.460|Passed|
|P3|9.12505/10.840395|16.9044|1968|−4.427525|−5.280580|1.773|Passed|
|P4|8.52875/10.25422|16.9477|1968|−4.942050|−5.866755|2.133|Selected|
|Z4|6.62515/8.097965|15.5020|1968|−6.837250|−8.023010|1.457|Negative control, failed equivalence|

All 328 image medians were negative for each candidate. All satisfied ≤−1 ms overall, <0 per layout, ΔP95 ≤−0.5 ms, cycles ≤2.25 times H and every equivalence test. P4 improved on the P3 paired difference by 0.514525 ms, outside the 0.25 ms preference for fewer workers. By layout:

|Arm|416332 · 51|416333 · 59|416334 · 51|416335 · 56|416336 · 60|416337 · 51|
|---|---:|---:|---:|---:|---:|---:|
|S4|10.962|11.025|11.057|10.813|10.941|10.904|
|P2|−3.169|−2.873|−3.065|−3.106|−3.227|−3.121|
|P3|−4.368|−4.285|−4.380|−4.472|−4.414|−4.477|
|P4|−4.888|−4.860|−4.859|−5.013|−5.015|−5.041|
|Z4|−6.817|−6.735|−6.704|−6.985|−6.980|−6.897|

By measured round, each cell is the median of 328 paired differences:

|Arm|0|1|2|3|4|5|
|---|---:|---:|---:|---:|---:|---:|
|S4|11.453|11.625|10.580|10.861|10.640|10.553|
|P2|−3.198|−2.864|−3.054|−3.100|−3.212|−3.145|
|P3|−4.681|−4.509|−4.145|−4.264|−4.418|−4.444|
|P4|−5.169|−5.026|−4.858|−4.783|−4.933|−5.011|
|Z4|−7.199|−7.004|−6.631|−6.726|−6.790|−6.815|

## Where time went

Both tables show P50/P95. The first uses contiguous segments on a host nanosecond clock. The segments add up per call; the quantiles do not. The forward stage includes partitioning, scheduling, thread binding and restoration, the model and stitching.

|Arm|Handoff|Resize|Forward stage|Pooling|Return|
|---|---:|---:|---:|---:|---:|
|H|0.055/0.119|0.209/0.267|12.908/15.557|0.098/0.173|0.063/0.094|
|S4|0.055/0.120|0.210/0.265|23.880/28.120|0.085/0.159|0.057/0.089|
|P2|0.056/0.119|0.210/0.266|9.993/12.175|0.128/0.147|0.047/0.062|
|P3|0.056/0.120|0.211/0.268|8.682/10.361|0.129/0.145|0.046/0.058|
|P4|0.057/0.123|0.211/0.266|8.084/9.774|0.129/0.148|0.044/0.057|
|Z4|0.056/0.123|0.211/0.266|6.173/7.624|0.130/0.153|0.045/0.059|

The second table decomposes the forward stage. Sweeping the model call intervals gives their sum and union, time with at least two overlapping calls, time at the arm's full concurrency and time without a model call. Serial concurrency is 1. Intervals include time off CPU and cannot establish simultaneous execution on distinct physical cores.

|Arm|Sum|Union|At least 2|Full concurrency|No model call|
|---|---:|---:|---:|---:|---:|
|H|12.796/15.428|12.796/15.428|0.000/0.000|12.796/15.428|0.106/0.160|
|S4|23.249/27.430|23.249/27.430|0.000/0.000|23.249/27.430|0.639/0.854|
|P2|18.831/22.877|9.626/11.762|9.197/11.267|9.197/11.267|0.362/0.523|
|P3|23.258/27.525|8.255/9.890|7.831/9.359|7.085/8.554|0.420/0.571|
|P4|28.129/34.455|7.623/9.272|7.259/8.787|6.398/8.038|0.469/0.628|
|Z4|19.223/23.681|5.751/7.092|5.291/6.591|3.882/4.850|0.436/0.606|

P4 and S4 each computed 48 columns; H computed 30. Every measured P4 call had four overlapping forwards. Their individual P50 values were 7.097, 7.055, 7.019 and 7.038 ms. Total measured thread cycles in H and P4 were 78,010,707,963 and 166,400,048,793. These `QueryThreadCycleTime` differences around the restricted calls do not measure machine energy. Both endpoints were on the same logical processor in 242/1968 forwards for H and, for P4, in 738/7872 forwards. All 35,478 forwards including warmups had class 1 at both endpoints and restored the original set.

**Post hoc tail check.** P4 was faster in 1,966 pairs. Round 4 `2552b349` took 16.9477 versus 11.9091; round 5 `ae7f73f9` took 14.7526 versus 13.5158. Across all calls and the slowest 99, median spread of stripe start times was 0.1506/0.1498, while the median longest stripe took 7.5309/9.6253. The slower calls stood out more for longer individual forwards. Scheduling, contention and operator execution time cannot be separated here.

## The negative control exposed a gap in historical coverage

Including warmups, each arm had 1,971 calls, 57,159 scores and cells, and 23,652 all-goal locations. H reproduced the historical results exactly. Every S4, P2, P3 and P4 FP32 grid matched H byte for byte, and every arm was stable across rounds on a given input. We verified 656 distinct grids locally and re-pooled in the original channel layout. An independent FP64 softmax gave 0 cell changes and a maximum score difference of about 5.67e−7.

Z4 failed all 1,971 calls. Peak grid and score differences were 8.545528 and 0.745381; 15,956,856 logits differed by more than 0.0001, 39,585 scores exceeded tolerance, 36,544 maxima changed cells, 217 flags changed and 217 goal locations changed. Restricting the cell check to H scores ≥0.5 would have found 0 cell changes.

- **First round by image.** Of 3,936 image and goal combinations, 36 switched from open to page, all for E (Calendar) in layout 416333. On `88848ed4`, both Calendar maxima were at cell 291. Its score dropped from 0.9998512268 to 0.2544701397. The page score was 0.9999095201, so the original `View.locate` changed from `open (688,304)` to `page (592,208)`. These were offline locations; no erroneous click was sent.
- **Post hoc spatial check.** Round 0 had 2,655,428 logits outside tolerance at 88,560 spatial positions, all in columns 7–11, 13–17 and 19–23 (indexed from 0), where the receptive field crossed a cut. Peak absolute difference elsewhere was about 9.54e−6. The heat map shows the largest channel difference per position.
- **Fixed history.** We held sources, event order and commits fixed in 36 original sessions. Each arm supplied 5,147 outcomes. H and all arms with overlap matched the historical values exactly. Z4 changed none of the 1,038 historical navigation locations or vector argmax decisions, yet the following values exceeded `1e−5 + 1e−5·abs(historical value)`. Checking only past actions would have missed the Calendar error. Receipt is independent of Reader; we retained its original verdicts without rerunning it here.

|Z4 vs history|Vectors|Any component outside tolerance|Peak absolute error|First case (from 0)|
|---|---:|---:|---:|---|
|Raw Effect probabilities|1913|55|0.0000691414|`rclass04/s036` · 11|
|Non-receipt Delta logits|1980|1980|0.0218706930|`rclass01/s035` · 0|
|gate logits|108|108|0.0287350416|`rclass01/s035` · 0|
|Candidate logits|108|108|0.0179083049|`rclass01/s035` · 0|

## Run conditions, verification and replay

2026-12-26 15:35:46.888531–15:38:55.888845 UTC, the single supervised child exited 0. i9-14900KF, Python 3.12.13, Torch 2.12.1+cu132, OpenCV 4.14.0 with its original 32 threads, 1 thread each for Torch/OMP/MKL, CUDA hidden. The first reservation was deferred after an insufficient read-only load screen; timing never started then. Immediately before launch the 15 consecutive intervals spanned 15.01391 s and system CPU busy peaked at 31.8623%. During the outer run, 198 intervals averaged 40.0261%, range 27.4038%–67.2852%, with 149 above 35%. The threshold applied at launch; all subsequent records were retained. System load includes the experiment itself and cannot be attributed to a specific process.

Pool startup took 1.8233 ms. We kept 18 warmups separate, 3 per arm. In H/S4/P2/P3/P4/Z4 order their total P50 values were 14.1991, 25.6831, 12.7332, 10.8834, 9.1976 and 9.4271 ms, retaining the S4 call of 31.4992 and the Z4 call of 46.6832 ms. There were 1,971 blocks and 11,826 calls overall. The public stream contains supervision and load, differing grid pairs and errors, downstream outputs on the original paths, then successive call blocks. Read-only commands:

```powershell
python -X utf8 -B -m openskydive.stripe_study.archive
python -X utf8 -B -m openskydive.stripe_study.diagnostics
python -X utf8 -B -m pytest -q tests/test_reader_stripes.py tests/test_stripe_analysis.py
```

Use `archive --git` with full history. On the original host, add `--local --weights` to check originals, grids and downstream inference. Explicitly pass the thread settings above, empty `CUDA_VISIBLE_DEVICES` and `HF_HUB_OFFLINE=1` at process creation. `diagnostics --local` also computes the column errors. The public records omit RGB, FP32 grids, weights, processor identifiers and masks.

On the original host, open `artifacts/paired/reader-stripes-replay/index.html` or extract `rstripe01.zip` beside it. Select Z4 → Target decision changed for the Calendar cell and page fallback. Inspect before and after frames in the downstream replay. Display rounds 1–6 correspond to recorded rounds 0–5. Run `python -X utf8 -B -m openskydive.stripe_study.replay` without options to check the files and ZIP. Offline Edge checks covered 328 images, 11,808 measured calls, 5,147 replayed outcomes, filters and both languages. ZIP SHA-256 `63e2b0e2ef6bb6867e8b790ba046e3473caf765647d3c1ad450c22f8d46a795e`.
