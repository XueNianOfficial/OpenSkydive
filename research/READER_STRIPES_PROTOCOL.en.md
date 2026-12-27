# rstripe01 · Width partitioning for the original CPU Reader

[简体中文](READER_STRIPES_PROTOCOL.md) · English · [Live scheduling](ONLINE_READER.en.md) · [Verification times](CAPTURE_VERIFICATION.en.md) · [Model](../openskydive/relay/model.py)

**Question.** Can parallel convolutions on a single image reduce time from handoff to the vision worker until scores and locations return? Offline inference with actual CPU weights and previously consumed RGBs. No new commands, live actions, Qwen, browser, desktop or training. Passing qualifies an arm only for a separately preregistered experiment on the owned page.

## Inputs and order

- Base `9f2f2157c9dd180ccaddc827e7110f551afcd3c1`. Check process receipts, public archives and original JSON for `rclass01`–`18`. A/H/L recorded 2,972 / 3,026 / 2,831 non-cache Reader calls, each covering the same 328 RGB hashes. All 29 original scores and cells agree for each hash. Give each hash equal weight; use the H PNG and check the decoded 960×576×3 bytes against SHA-256. Layouts 416332–416337 contribute 51 / 59 / 51 / 56 / 60 / 51 images. Sorted digest list fingerprint `b4e53b29b6145aabce5665fa851562805b57139e2b4db3bdfc315f50050eefb9`.
- Model metadata fingerprint `b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`. Keep `shrink`, Reader, `read_grid`, the class 1 restriction and restoration checks. Use the original FP32 model in inference mode, channels-last. Windows CPU, CUDA hidden, one Torch/OMP/MKL thread each, original OpenCV configuration. One dedicated vision worker with a persistent pool of three helpers. Restrict each worker only during its own forward. Verify restoration on return and exceptions. Leave the process configuration unchanged.
- Arms `[H,S4,P2,P3,P4,Z4]`. Warm up each arm once on each of the first three hashes in ascending order. Keep the 18 warmups outside the timed comparison. Run 6 rounds (0–5), sorted within round by `SHA256("rstripe01/{round}/{RGB digest}")`. Within each image add the zero-based sorted hash rank and round to each element of `[0,1,5,2,4,3]` modulo 6. Omit the round shift in warmups. Each arm occurs once at each position per image, and each directed within-image adjacency occurs once. Fingerprint of the list of `[round,digest,arm order]` including warmups: `c306dc1bedf613717186086af7b1937d702ed90bc2249ff15769373503b6f810`, with round −1 for warmups. Use `publication_study.fingerprint` throughout.

## Partitions and ablations

Shrink the entire image to 480×288 as before. The eight 3×3 convolutions have a horizontal receptive-field radius of `1+2+2+4+4+8+8+16=45` and stride 16. Batch normalization uses frozen statistics. There are 30 columns and 18 rows of outputs. Read 3 extra columns (48 input pixels) on each side of every internal boundary; keep the original zero padding at the outer edges. Discard overlapping outputs, concatenate the 30-channel raw logits in order, then apply the original full-grid softmax and location maxima once. Inference receives only current RGB. No trajectory, target or evaluation labels.

|Arm|Retained column boundaries (exclusive right)|Execution|Total columns computed|Role|
|---|---|---|---:|---|
|H|0,30|One original full frame|30|Reference|
|S4|0,9,15,21,30|Serial|48|Partitioning and extra convolutions|
|P2|0,15,30|Parallel|36|Candidate|
|P3|0,11,19,30|Parallel|42|Candidate|
|P4|0,9,15,21,30|Parallel|48|Candidate|
|Z4|0,9,15,21,30|Parallel, no overlap|30|Deliberately broken boundaries, ineligible negative control|

## Fixed criteria

1. Each arm has 1,968 measured calls. Use monotonic host nanoseconds for submission, worker entry, resize, forward including scheduling and stitching, pooling and return. Record each stripe's restriction, model start and end, restoration and endpoint classes, plus thread cycles. Primary endpoint: submission to receipt by the caller. Report P50, linearly interpolated P95, counts strictly under 30 ms, paired differences from H, layout differences, forward durations and overlap. Thread cycles are a resource comparison only. They do not measure energy, and summing overlapping times does not measure latency. Record pool startup and warmups separately. Exclude PNG reads, output storage and offline checks.
2. Preserve all scores, cells and grid digests plus local FP32 grids. H must reproduce historical scores and cells. Each arm must give stable outputs across rounds per image. Compare to H on the same image and round: maximum absolute grid difference ≤0.0001, all 29 scores within `abs(x−y) ≤ 1e−5 + 1e−5·abs(y)`, identical cells and ≥0.5 flags. Check `View.locate` for all 12 targets including abstentions and page changes. Apply the equivalence checks to warmups too.
3. Replay the first measured round of each arm on all 36 historical sessions with original sources, event order and commit decisions. Compare 1,038 navigation locations, 1,913 Effect probability vectors, 1,980 non-receipt Delta logits, 108 gate and 108 candidate logits. Require identical locations and argmax decisions, plus the same score tolerance. Retain failures and raw outputs. Receipt inputs are independent of Reader; this analysis leaves the original Receipt decisions in place. No new actions or memory commits.
4. Only P2/P3/P4 may qualify. Require every equivalence check to pass. For each image take the median of the six paired call differences (candidate minus H), then the median over the 328 images. Require ≤−1.0 ms overall and <0 in every layout. P95 across measured calls must improve by at least 0.5 ms. Total measured thread cycles summed across stripes must be ≤2.25 times H. Prefer the smallest paired median difference, selecting fewer workers among candidates within 0.25 ms of the best qualifier. Keep H if none qualifies.

Freeze the collector separately. Check clean worktree, protocol, source files, weights and order before and after. A single process launch exclusively creates `artifacts/paired/rstripe01/`. Stop on infrastructure or evidence failure and keep all partial records. No repeats or removal of slow calls. Numerical discrepancies fail that model comparison while the scheduled arms continue. The public archive may contain reproducible model outputs, relative clocks, classes and counts, digests and diagnostics. Exclude private paths, machine identifiers, thread identifiers, masks, images and weights.
