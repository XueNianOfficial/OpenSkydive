# Flow · Checking target state after a background colour change

[中文](FLOW_MASK.md) · [Frozen protocol](FLOW_MASK_PROTOCOL.md) · [Reader](../openskydive/flow/mask_reader.py) · [Inputs](../openskydive/flow/mask_stream.py) · [Scoring](../openskydive/flow/mask_study.py) · [Timing](../openskydive/flow/mask_time.py) · [Semantic records](flow/mask_study.json.gz) · [Timing records](flow/mask_time.json.gz)

**Keep disabled candidates when a command is interrupted.** Across 232,344 accepted synthetic frames, stripe retained every original candidate, checked the shape and status pixels, and exactly matched the dense reader's ordered hits, proposals and return records. Remembering enabled locations alone (approved) missed hits on 7,484 reads and changed 784 proposal streams and 1,236 return records. When the background changes colour without altering shape (wash), median read plus policy time falls from 232–250 µs for full-image byte comparison to 41–42 µs for stripe. All four wash groups meet the prespecified test. Defaults are unchanged.

## A failure that can be replayed

Use old layout 0, disabled, ordinary transport and quiet background. The second return resumes B. Source 51 captures the re-enabled B(28,76) at +40 ms. Dense proposes it at +47 ms and it remains correct at virtual dispatch at +55 ms. Approved forgot that location when B became disabled. The shape never changed, so the entire window has no proposal. Extra background changes can force rescans and hide this error.

A separate [regression](../tests/test_flow_mask_study.py) gives two targets the same name. Initially only one is enabled. If the other one becomes enabled, losing it can make an ambiguous choice look unique. This case is outside the fixed panel.

## Pixel dependencies

[The band study](FLOW_BANDS.en.md) found an extra cost when every region changed. We ask which of those colour changes affect candidates for this particular A–D detector on 240×144 RGB. State starts empty on each trajectory.

- Dense reads each accepted frame. Halo retains the six bands and their context from the previous study. Bytes compares a complete immutable RGB snapshot and runs the reference on any change.
- Shape additionally compares the R > 220 map at every pixel. All fast detection tests depend only on that map. When it is unchanged, keep **unfiltered** hits, including order and duplicates, and check 2×11 pixels at each marker. Every pixel must satisfy G > 128 and G−R ≥ 32. A different shape map forces full detection.
- Stripe also compares the raw RGB bytes of the markers of all original hits. It can skip filtering only when all compare equal. Even a blue-only change to the marker causes a recheck. Approved discards disabled hits after detection or filtering, losing visibility of later changes at those locations. No hash, target labels, offline ACK or hidden schedule is a cache admission input.
- Stripe performs 72,164 full scans, 67,514 full-image reuses, 76,490 reuses after shape and marker comparisons, and 16,176 marker rechecks. Shape performs 92,666 marker rechecks. Both preserve any false detections of the reference. The argument applies only to this detector.

## Returns, losses and preemption

32 historical and 32 previously unused layouts share 32 new clocks. After nested interruptions and a revised command, resume twice in stack order. Use eight visible interventions and a separate hidden-disable control (twin), two transports and four backgrounds. Impaired drops the first source of each return, delays every fifth source by 31 ms and repeats every seventh after 41 ms. Reject non-increasing IDs and readings older than 32 ms in arrival order. Of 271,512 arrivals over 4,608 trajectories, 38,880 have old IDs and 288 are over age. Reuse preserves the current source ID and capture time. A replay cannot provide fresh evidence.

Only released commands and fast readings feed the policy. Lock the first proposal and cancel it if the 8 ms virtual queue reaches the next command or the end. Only then consult target truth for scoring. Timely means correct virtual dispatch strictly before +30 ms. Each row below represents 512 visible windows **per split and background**. Old and new give the same counts separately, and all backgrounds preserve the dense outcome. The paired layouts and repeats do not add independent trials.

|Transport|First right / wrong / absent|Dispatch right / wrong / cancelled|Timely correct|
|---|---:|---:|---:|
|Ordinary|437 / 11 / 64|422 / 26 / 0|160|
|Impaired|432 / 16 / 64|421 / 25 / 2|42|

Quiet includes task changes only. Wash recolours the background every frame below the shape threshold. Edge adds six isolated threshold crossings to wash. Mixed rotates those regimes and a full-frame blue XOR every seven original sources. The next table compares **approved to dense** per split. The last two columns describe approved. A changed return record can include a change in proposal count without a new dispatch error.

|Link / background|Changed reads|Changed proposal streams|Changed return records|First right / wrong / absent|Dispatch right / wrong / cancelled|
|---|---:|---:|---:|---:|---:|
|Ordinary / quiet or wash|996|64|126|311 / 11 / 190|296 / 26 / 0|
|Ordinary / edge|0|0|0|437 / 11 / 64|422 / 26 / 0|
|Ordinary / mixed|408|64|86|379 / 11 / 122|364 / 26 / 0|
|Impaired / quiet or wash|534|60|90|342 / 16 / 154|333 / 25 / 0|
|Impaired / edge|32|26|32|430 / 16 / 66|421 / 25 / 0|
|Impaired / mixed|242|54|68|386 / 16 / 110|377 / 25 / 0|

Every ordinary edge arrival triggers a full read. With losses, accepted IDs can differ by an even number, leaving the threshold pixels unchanged. The error can return. The twin control adds 64 windows per split, link and background. Identical pixels cannot disclose a hidden disable. All readers have 44 wrong virtual dispatches with ordinary delivery and 27 with impaired delivery.

An independent implementation reconstructed all 29,991,466 uncompressed bytes. Of 7,484 changed approved reads, 1,452 affect only non-targets and 6,032 lose a proposal for the active target. Across the 1,236 changed returns, 1,060 correct virtual dispatches and 16 cancellations become absent, and 160 correct first choices are delayed. These are paired counts.

## Single-thread CPU measurements

Linux x86_64, Python 3.12.14, NumPy 2.5.5, Pillow 13.0.0. Indices 8–15 in each split and eight visible scenes give 1,024 trajectories, 52,736 paired source positions and 843,776 pairs of reader and policy durations in four balanced orders. Cold calls and outliers are included. The monotonic clock covers prepared image reads and command and memory updates. It excludes capture, model inference, actual dispatch, verification, completion and GPU work. Measured time never enters the simulation. Other scheduled research was paused, though operating system noise remains possible.

All times are µs. Add reading and decision costs within a run before taking the median across four runs per source, then report group P50 / P95. The last two columns are stripe minus each reference. Take the median per-source difference within each trajectory, then the median over 64 trajectories in the group. The primary test requires strictly negative differences and no higher total P95 than either reference in every wash group. Shape is an additional ablation.

|Split / link / background|Sources|bytes|halo|shape|stripe|Δ bytes|Δ halo|
|---|---:|---:|---:|---:|---:|---:|---:|
|old/ordinary/wash|3712|249.79 / 566.98|278.80 / 609.68|63.94 / 259.26|41.22 / 254.17|-208.83|-233.79|
|old/impaired/wash|2880|241.22 / 539.17|271.10 / 623.14|64.16 / 294.46|41.50 / 286.07|-195.05|-221.09|
|new/ordinary/wash|3712|242.66 / 517.39|270.71 / 563.55|63.39 / 250.36|41.15 / 241.92|-196.34|-225.64|
|new/impaired/wash|2880|232.17 / 454.27|262.38 / 522.02|63.44 / 275.98|41.22 / 274.03|-186.15|-217.85|
|old/ordinary/quiet|3712|17.03 / 262.46|37.77 / 228.20|16.68 / 221.49|16.81 / 220.40|-0.23|-20.75|
|old/impaired/quiet|2880|16.92 / 261.66|37.80 / 248.44|16.56 / 268.94|16.66 / 271.31|-0.29|-20.76|
|new/ordinary/quiet|3712|17.19 / 254.28|37.72 / 205.78|16.85 / 222.56|16.91 / 223.42|-0.32|-20.50|
|new/impaired/quiet|2880|16.70 / 258.90|37.37 / 212.92|16.45 / 256.26|16.41 / 255.44|-0.34|-20.71|
|old/ordinary/edge|3712|253.86 / 601.04|286.75 / 703.80|291.24 / 646.20|294.09 / 674.35|31.51|5.13|
|old/impaired/edge|2880|240.88 / 506.89|273.31 / 581.16|253.65 / 549.94|258.68 / 599.32|15.74|-12.83|
|new/ordinary/edge|3712|237.87 / 489.48|266.76 / 544.56|265.19 / 545.76|276.10 / 555.03|33.90|4.76|
|new/impaired/edge|2880|242.15 / 466.27|269.03 / 513.11|251.68 / 502.29|255.64 / 523.82|10.33|-13.97|
|old/ordinary/mixed|3712|226.63 / 494.66|252.24 / 546.30|65.84 / 419.54|62.73 / 419.43|-123.27|-153.01|
|old/impaired/mixed|2880|225.57 / 510.75|253.73 / 553.74|65.59 / 387.08|57.91 / 392.93|-137.90|-157.29|
|new/ordinary/mixed|3712|221.92 / 450.76|246.40 / 509.44|64.92 / 366.66|60.61 / 385.97|-127.23|-150.90|
|new/impaired/mixed|2880|218.59 / 449.27|248.06 / 548.26|64.89 / 359.51|56.94 / 372.85|-131.12|-158.38|

The wash panel below gives separate **reader / policy** medians in µs. Their sum need not equal the median total.

|Split / link|bytes|halo|shape|stripe|
|---|---:|---:|---:|---:|
|old/ordinary|234.48 / 11.51|264.27 / 11.68|56.57 / 7.17|34.61 / 6.44|
|old/impaired|227.98 / 10.95|256.81 / 10.98|56.81 / 7.16|34.83 / 6.46|
|new/ordinary|228.19 / 11.16|256.58 / 11.35|56.21 / 7.06|34.52 / 6.49|
|new/impaired|220.22 / 10.29|249.77 / 10.56|56.38 / 6.96|34.68 / 6.37|

All four wash groups have negative paired median differences and lower total P95. Shape alone takes 63–64 µs here. Applying the same comparisons descriptively, mixed passes in all four groups, quiet passes only on historical layouts under ordinary transport, and edge fails in every group. The paired difference from bytes on quiet frames is only about 0.2–0.4 µs, small enough to be sensitive to order, hardware and load. When threshold crossings are frequent, mask checks and storing markers add work. These data do not justify changing the general default.

Two independent calculations reproduce all 16 groups from raw times. All 256 wash trajectories agree in the sign of their paired median differences. At individual source positions stripe is still slower 534 times against bytes and 515 times against halo.

## Reproduce

Rebuild every semantic record from fixed inputs, then check the identity, counts, grouping, statistics and decisions from the stored clock sample. Fresh measurements require a new path with `--output` and will vary. SHA-256 of the two uncompressed records is `a235136be36aceed4f35265aba5bea24ee3d50e9a8122f29a28995b44c9dacf3` and `ff300af2200dedb261182a39f683e14994932724729562d740a7d1062780e43f`, respectively.

```sh
python -B -m openskydive.flow.mask_study --verify research/flow/mask_study.json.gz
python -B -m openskydive.flow.mask_time --verify research/flow/mask_time.json.gz
python -B -m pytest -q tests/test_flow_mask_reader.py tests/test_flow_mask_study.py tests/test_flow_mask_time.py
```
