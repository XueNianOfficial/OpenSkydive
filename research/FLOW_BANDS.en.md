# Flow · Reusing parts of recognition on a fresh frame

[简体中文](FLOW_BANDS.md) · [Protocol](FLOW_BANDS_PROTOCOL.md) · [Reader](../openskydive/flow/band_reader.py) · [Semantic checks](../openskydive/flow/band_study.py) · [Timers](../openskydive/flow/band_time.py) · [Streams](flow/band_study.json.gz) · [Timings](flow/band_time.json.gz)

**Band reuse passed the registered comparison for a small changing background.** On prepared synthetic RGB, median single-thread reader plus policy time fell from 229–234 µs for full scans to 71–109 µs across four strata. With a quiet background a whole-frame equality check was faster. With changes in all six bands dense scanning was faster. Validating the entire dependency region preserves the reference reader's errors as well as its successes. No defaults change.

## Which rows matter?

Using the [previous fast channel](FLOW_STATUS.en.md), dense finds A–D and checks the 22 marker pixels in the current 240×144 RGB array. Frame reuses only a byte-identical preceding accepted image. Halo and the deliberately incomplete core group candidates by the **top-left** row of the 19×19 box. Each of six horizontal bands owns 24 consecutive starting rows. The first call and any call changing all six bands run the full reader. Otherwise, only changed bands are read again. Copying and equality tests are inside the timed reader.

- For band b, starting rows are `[24b,24(b+1))`. The corner detector depends on the preceding row. The left border test reaches 18 rows below the start. Glyph and marker checks fall inside the same span. Halo compares all bytes in the full-width clipped interval `[24b−1,24(b+1)+18)`. Equality preserves every candidate and its order. Recognition may be reused, but capture number and time refer to the newly validated image. Repeated semantics do not establish independent confirmation.
- Core compares only the 24 owned rows. In historical layout 0 at the first return, C is at (28,52). Its top-left is on row 43 and its stripe on rows 59 and 60. Source 34 at +7 ms shows disabled. Core proposes the old C at +14 ms. The target recovers at +20 ms, so virtual dispatch at +22 ms happens to succeed. Dense waits for the available source at +31 ms and proposes at +39 ms for dispatch at +47 ms. Scoring only timely dispatch would reward the invalid source.
- An independent suite exercised 2,264 frames and 9,056 reads across all 64 refresh masks, clipped edges, duplicates, strided views and caller mutations. Halo matched dense. Core diverged in 420 frames. At each of five seams, a single changed pixel either one row above or 18 rows below can change a hit. The reference reader also accepted deliberately incomplete glyphs at five locations. Equivalence is relative to this closed detector.

## Correctness

The 32 historical and 32 new layouts share another set of clocks for interruptions, revision and two target-free returns. Each split, transport and background contains 512 visible windows and 64 additional hidden-disablement controls. Ordinary delivery has no loss. Impaired delivery drops the first source after each return, delays every fifth fast read by 31 ms and repeats every seventh after 41 ms. Admit only fast reads. Discard regressing and repeated IDs, then reads older than 32 ms, with no replay flag. The first accepted image after a gap still gets full validation. Only released commands and fast observations reach memory. Lock the first proposal and simulate an 8 ms queue. The next command or stream end wins ties.

Of 201,744 fast deliveries in 3,456 trajectories, 29,106 had old IDs, 54 had expired and 172,584 were accepted. Ordered hit lists including duplicates, all proposal sequences and both return records matched dense exactly for frame and halo. Core changed 1,844 reads, 470 proposal streams and 792 return records. Only disabled and masked cases had changed returns. These are paired traces, backgrounds and arms.

**Ticker** changes only a 4×6 patch near the top left, outside all targets. Counts exclude hidden controls. Arrows compare dense to core. Timely means a correct virtual dispatch strictly before return +30 ms.

|Split / link|Accepted|Halo / dense bands read|Core reads different|Returns changed|First errors|Sent wrong|Timely|
|---|---:|---:|---:|---:|---:|---:|---:|
|old/ordinary|14,392|17,349 / 86,352|346|126|17 → 129|35 → 127|157 → 187|
|old/impaired|11,176|13,942 / 67,056|170|94|15 → 89|25 → 69|40 → 48|
|new/ordinary|14,392|17,420 / 86,352|216|80|17 → 87|35 → 95|157 → 175|
|new/impaired|11,176|14,034 / 67,056|108|62|15 → 65|25 → 53|40 → 44|

- Ordinary dense first right / wrong / none was 431 / 17 / 64 in each layout stratum and right / wrong / cancelled dispatch was 413 / 35 / 0. Impaired gave 433 / 15 / 64 and 423 / 25 / 0. All backgrounds agreed. Hidden controls added 46 and 22 wrong dispatches respectively in each stratum.
- Quiet keeps only target changes. Under ordinary delivery in the new layouts, core made 123 dispatch errors on quiet versus 95 on ticker. The ticker happened to refresh some stale bands. Wide changes a patch in every band and forces full reads even for core. Every extra timely core success over dense came from a source captured while the target was unavailable.

## Measured CPU time and synthetic time

Linux x86-64, Python 3.12.14, NumPy 2.5.5 and Pillow 13.0.0. Math libraries ran single-threaded with the other research computations paused. System noise remains. Timing used the first eight layout indices per split, eight visible interventions, two transports and three backgrounds for 768 trajectories. Four balanced orders per trajectory produced 600,576 timing pairs across 37,536 source positions. Within an iteration, reader and policy deltas are summed before taking the four-iteration median. Cold calls and outliers are retained.

Each total is **P50 / P95 in µs**. The last two columns are paired halo minus reference, taking the median source difference per trajectory and then the median over 64 trajectories. In all four ticker groups the differences were negative and total P95 beat both references. Neither alternative background passed the same comparison.

|Group|Sources|Dense|Frame|Halo|Core|Paired Δ dense|Paired Δ frame|
|---|---:|---:|---:|---:|---:|---:|---:|
|old/ordinary/ticker|3520|231.47 / 499.05|260.16 / 557.37|70.54 / 270.66|66.32 / 240.00|-146.86|-175.91|
|old/impaired/ticker|2736|234.47 / 474.76|262.83 / 545.42|72.22 / 292.03|67.50 / 270.57|-146.48|-179.09|
|new/ordinary/ticker|3520|229.27 / 501.43|257.68 / 529.67|107.03 / 294.41|102.33 / 282.73|-118.79|-145.38|
|new/impaired/ticker|2736|228.52 / 473.96|263.04 / 529.88|109.30 / 308.73|103.92 / 293.28|-115.93|-149.39|
|old/ordinary/quiet|3520|224.98 / 488.67|23.71 / 250.43|38.18 / 235.65|33.47 / 189.86|-185.20|14.04|
|old/impaired/quiet|2736|229.44 / 510.34|23.98 / 267.85|38.24 / 253.01|34.02 / 231.75|-184.30|14.01|
|new/ordinary/quiet|3520|231.19 / 537.14|24.03 / 264.61|38.47 / 210.28|33.88 / 171.26|-183.42|14.08|
|new/impaired/quiet|2736|226.54 / 505.28|23.87 / 272.02|38.42 / 245.95|33.83 / 198.93|-184.25|14.20|
|old/ordinary/wide|3520|234.44 / 470.84|262.18 / 518.33|284.19 / 581.25|279.04 / 561.84|40.99|18.89|
|old/impaired/wide|2736|229.84 / 496.48|270.55 / 581.70|289.77 / 650.31|276.07 / 616.73|47.81|17.88|
|new/ordinary/wide|3520|229.65 / 479.48|255.08 / 507.29|277.58 / 556.98|279.17 / 575.49|39.10|20.21|
|new/impaired/wide|2736|229.88 / 446.20|255.91 / 484.54|277.41 / 560.28|274.67 / 560.86|35.83|16.68|

For ticker the separate **reader / policy** medians follow in µs. Adding them need not reproduce the total median.

|Group|Dense|Frame|Halo|Core|
|---|---:|---:|---:|---:|
|old/ordinary/ticker|218.49 / 10.72|245.07 / 11.55|62.29 / 7.72|57.91 / 7.67|
|old/impaired/ticker|220.51 / 10.58|248.47 / 11.34|63.56 / 7.92|58.90 / 7.68|
|new/ordinary/ticker|216.09 / 10.54|243.31 / 11.39|98.09 / 8.47|93.61 / 8.35|
|new/impaired/ticker|215.65 / 10.28|248.31 / 11.43|100.12 / 8.47|94.95 / 8.41|

These timings exclude preparation, callback scheduling, capture, learned inference, dispatch and verification. They do not feed back into the synthetic clocks. The scenes have fixed colours and sizes. There was no model, desktop capture or input action.

## Reproduction

The first command regenerates the complete semantic record. The second checks all 12 timing groups against recorded samples. Independent standard-library accounting also reproduced them with rational arithmetic. A fresh measurement using `--output` and a new path will have different timings. The uncompressed SHA-256 digests are `c73547409d406702538d1cd1a6c8ad0686eda4f68500c8153e60f8bd1de5aad1` and `b39c2e12c8e5d027c54a75340c988d392da8b85aff14c95eded756f38cc4d96a`.

```sh
python -B -m openskydive.flow.band_study --verify research/flow/band_study.json.gz
python -B -m openskydive.flow.band_time --verify research/flow/band_time.json.gz
python -B -m pytest -q tests/test_flow_band_reader.py tests/test_flow_band_study.py tests/test_flow_band_time.py
```
