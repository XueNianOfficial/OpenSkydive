# snap04 · Waiting for and receiving serial screenshots

[简体中文](CAPTURE_STAGES.md) · English · [Preregistration](CAPTURE_STAGES_PROTOCOL.en.md) · [Segments](capture/snap04.jsonl.gz) · [Window statistics](capture/snap04.json) · [Verification and replay](CAPTURE_STAGE_EVIDENCE.en.md)

**In 128 windows, 88 produced a first eligible image within 30 ms of acknowledgment. Only 1 produced a second.** A capture was in flight at every acknowledgment. Only 2 first candidates took ≥30 ms to acquire, but 40 took ≥30 ms when measured from acknowledgment. In 24 cases, remaining CDP time for the prior frame plus the new CDP round trip alone reached 30 ms.

**Keep A as the control for this study. Leave the default browser options and Reader scheduling unchanged.** Using both switches, B gained 3 timely first images over A but missed 4 short windows entirely and was slower per capture. The next priorities are request timing and page round trips, with real models checking actions and verification. These measurements establish image availability only.

## Why measure capture stages

Across 528 query pairs in the [previous page study](READER_PAGE.en.md), P4 had a faster initial Reader forward than H every time, with a median paired difference of −4.9366 ms. The wait for an eligible capture changed by +4.0564 ms and first dispatch improved by only 0.2157 ms. In [960 earlier change windows](CAPTURE_HISTORY.en.md), there was always a capture in flight when the page acknowledged the change. This study measures the wait and the capture itself in an actual browser. **No models, language decoding, input actions or desktop capture.** Image availability, correct localization, dispatch and verified acceptance are separate endpoints.

## The 4 read-only screens before reservation

Protocol `d10ab7143a93e348a42f72ed37632330ce3d0b15`, collector `3862b2a2eac8501615b644f2e24ffdc4859e05a9`. The first 3 IDs `snap01–03` are closed and unscored. Their [failure evidence](CAPTURE_TIMEOUT.en.md) is unchanged. Each screen has its own clock. Dates are in 2026 UTC. Ranges start at 1 and include both endpoints.

|Start|Samples|Eligible|Longest range|Span (s)|Status|
|---|---:|---:|---:|---:|---|
|12-26 15:40:26|3519|1297|2123–2202|40.4842275|Timeout|
|12-26 16:17:02|3517|3263|514–728|109.5853164|Timeout|
|12-26 16:47:41|1258|994|686–817|66.9590303|Interrupted by restart|
|12-27 01:27:56|1657|1554|1419–1657|120.0688565|Pass|

In the last screen 103 samples failed on utilization alone. The maximum sampling gap was 0.5245682 s. Over the final 239 samples, utilization peaked at 13%, free memory reached a minimum of 30406 MiB and temperature peaked at 53.26°C. It ended at 01:41:53 UTC, before the reservation. No samples from before the restart were spliced into the new screen. Board totals cannot identify the source of load. Screening governs only the request for a slot.

The 12-27 [reservation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8109098310) was 02:04–02:11 UTC. The anonymous Windows Job ran once from 02:04:12.667420 to 02:05:12.280496 UTC, exited 0 and [released the slot](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8109399889). The separate formal monitor recorded 271 samples. The first 147 all qualified, spanning 30.108629 s with a maximum gap of 0.2189477 s, peak utilization of 8% and minimum free memory of 30516 MiB. The active stage lasted 25550.1768 ms. Across 40 pre-segment checks, the oldest sample was 200.0055 ms old, minimum free memory was 30444 MiB and peak temperature was 47.89°C.

## Measurement boundaries

Each letter starts a new headless Edge in `ALVBBVLA` order. All launches use `--enable-automation`. A is the control for this study. L adds `--disable-frame-rate-limit`, V adds `--disable-gpu-vsync`, and B adds both. The common switch lets the browser report its launch switches. Their presence cannot establish internal behavior. There are only 2 launches per arm, layouts are reused, and order, layout and nominal duration are linked.

Our Relay page blocks external requests. Captures use 960×576, device scale 1, serial JPEG 92 and `optimizeForSpeed=True`. Layout 7658 serves for warmup and static controls. Moving segments use 7650 then 7654, at 40 and 75 ms in the first half, reversed in the second half. A separate thread handles the stimulus hold. `ack` marks the host observing the return from page decoding. Both first and second matches require `ack ≤ start ≤ end < until` and the two-site pixel check. The 30 ms deadline from `ack` is strict. Crossing captures are excluded by original start time even if their RGB already reflects the change. The second match is another opportunity to obtain an image.

Edge 159.0.4402.78, Playwright 1.66.1, Python 3.12.13, NumPy 2.5.5 and OpenCV 4.14.0. CUDA was hidden, Torch/OMP/MKL each used 1 thread and OpenCV reported 32 threads. The experimental switches reported on all 8 launches matched the requests exactly. Across 40 segments there were 868 images: 32 warmup, 96 static stock, 96 static instrumented and 644 moving instrumented. JPEG payloads for the 740 timed calls were 59642–60719 bytes. All 7 distinct JPEGs reproduced their RGB on decoding; there were 7 distinct RGB images. Pooled and per-plane classifications agreed on all 868 frames with 0 unknown.

## When was an eligible image available?

Times below are host P50/P95 in ms. Each row covers 16 windows. Match counts show windows matched / of those, strictly under 30 ms. Adjacent timing columns include matched windows only. `Crossing current` counts images satisfying `start < ack < end` with both sites showing the new position.

|Nominal|Arm|Exposure|Wait to start|Crossing current|First|First time|Second|Second time|
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|40|A|40.524/41.419|10.403/18.329|8|16/12|25.804/38.502|6/0|37.570/38.750|
|40|L|40.559/41.266|6.366/21.348|5|14/9|25.606/35.916|3/0|36.831/40.578|
|40|V|40.468/40.707|5.811/17.026|3|15/8|29.551/36.522|3/0|37.904/40.183|
|40|B|40.573/43.096|5.278/23.025|5|12/11|24.702/32.535|3/0|37.335/38.204|
|75|A|75.615/76.365|10.878/18.618|7|16/10|27.486/37.988|16/0|46.524/54.023|
|75|L|75.474/75.956|5.589/12.110|1|16/14|27.030/35.332|16/1|48.708/56.199|
|75|V|75.529/75.934|5.549/18.881|4|16/10|27.389/42.522|16/0|51.252/68.618|
|75|B|75.539/75.809|5.281/21.022|3|16/14|26.090/43.329|16/0|46.240/60.740|

Pooling durations gives 32 windows per arm in A/L/V/B order. First matches numbered 32/30/31/28, timely 22/23/18/25; second matches numbered 22/19/19/19, timely 0/1/0/0. The first candidate returned inside the window 121 times and outside 7 times. None was classified as opposite, unknown or missing a start. All 128 first candidates showed the requested pixels; returns past the boundary still failed. A first match took ≥30 ms in 33 windows. The only timely second match was in `b7-L-3` window 3, where frames 21 and 22 returned at 14.1214 and 28.8135 ms.

## Acquisition and waiting costs

Moving segments include every completed frame through drain. `Capture` runs from `Frame.start` to `Frame.end`. `Period` is the time between successive starts and `gap` runs from one return to the next start. `After CDP` covers the last 6 stages from reply to RGB availability. Within-row percentiles cannot be added.

|Arm|Frames|Capture <30 ms|Capture|Period|Gap|CDP|After CDP|
|---|---:|---:|---:|---:|---:|---:|---:|
|A|174|174|17.782/20.627|17.774/20.543|0.013/0.018|15.614/17.495|2.046/3.452|
|L|161|160|20.954/23.878|20.967/23.928|0.014/0.017|18.889/20.770|2.058/3.272|
|V|148|143|21.853/28.720|21.778/28.238|0.014/0.022|19.496/26.291|2.142/3.690|
|B|161|161|21.066/24.386|21.160/24.307|0.014/0.032|19.001/21.245|2.096/3.249|

|Stage|A|L|V|B|
|---|---:|---:|---:|---:|
|`entry`|0.002/0.002|0.002/0.002|0.002/0.002|0.002/0.002|
|`cdp`|15.614/17.495|18.889/20.770|19.496/26.291|19.001/21.245|
|`queue`|0.047/0.141|0.049/0.153|0.053/0.134|0.047/0.168|
|`base64`|0.087/0.193|0.084/0.163|0.091/0.197|0.079/0.163|
|`jpeg_decode`|1.350/2.439|1.373/2.316|1.427/2.567|1.363/2.299|
|`rgb`|0.281/0.532|0.352/0.493|0.308/0.526|0.355/0.478|
|`resume`|0.198/0.331|0.199/0.323|0.198/0.289|0.202/0.289|
|`finish`|0.007/0.009|0.007/0.009|0.007/0.009|0.007/0.009|

The slowest moving capture, `b7-L-3` frame 10, took 35.5831 ms including 33.7709 ms of CDP. CDP includes browser work, transport and host resumption. The interval cannot distinguish internal painting, encoding or queuing, or establish physical refresh time. Static controls give 22 pairs per arm, matching positions 2–12 within each launch. The instrumented and stock methods ran in successive segments. Order and varying load can contribute to their differences, so these differences cannot be subtracted as fixed overhead.

|Arm|Static stock|Static instrumented|Paired instrumented minus stock|
|---|---:|---:|---:|
|A|15.968/18.558|18.061/20.157|2.140/6.669|
|L|16.835/23.351|20.991/23.610|1.086/12.375|
|V|23.809/29.275|23.194/28.061|−1.292/10.499|
|B|21.203/24.131|21.019/24.972|−0.668/9.454|

## Switch ablations and matched comparisons

Pairs use layout, nominal duration and window index. In `L−A`, A is the left arm and L is the right. Counts are both timely, left only, right only and neither. `Both` includes matches returned inside the window even when they missed 30 ms. Δ is the median of per-pair differences among those pairs. The sensitivity set requires an absolute exposure difference ≤1.5 ms.

|Contrast|Set|Pairs|First counts|Both|First Δ|Second counts|Both|Second Δ|
|---|---|---:|---|---:|---:|---|---:|---:|
|L−A|All|32|16/6/7/3|30|−0.9898|0/0/1/31|17|−0.8673|
|L−A|Sensitivity|30|16/5/6/3|29|−0.8798|0/0/1/29|16|−0.3237|
|V−A|All|32|14/8/4/6|31|1.9899|0/0/0/32|16|9.7827|
|V−A|Sensitivity|30|13/8/4/5|29|1.9899|0/0/0/30|15|9.1795|
|B−A|All|32|18/4/7/3|28|−1.2697|0/0/0/32|16|0.0779|
|B−A|Sensitivity|28|16/3/6/3|25|0.2442|0/0/0/28|15|0.1652|
|V−L|All|32|13/10/5/4|29|−0.4897|0/1/0/31|18|5.5361|
|V−L|Sensitivity|32|13/10/5/4|29|−0.4897|0/1/0/31|18|5.5361|
|B−L|All|32|20/3/5/4|27|0.8341|0/1/0/31|16|−0.04025|
|B−L|Sensitivity|30|19/3/4/4|25|0.8341|0/1/0/29|16|−0.04025|
|B−V|All|32|13/5/12/2|27|−3.4625|0/0/0/32|17|−1.2727|
|B−V|Sensitivity|30|12/5/11/2|25|−3.4625|0/0/0/30|17|−1.2727|

At 40 ms, B had 1 fewer timely first image than A; at 75 ms it had 4 more. Among pairs with both matches, B−A shifted from −1.2697 ms to +0.2442 ms in the sensitivity set. L−A gained only 1 timely first image overall and lost 3 in the short windows. V−A lost 4 overall. Each arm had only two launches. Adjacent windows in one browser are dependent.

## Post hoc: in-flight pixels and every missed window

[Recompute from the original records](../openskydive/capture_study/snap_contrast.py). From `ack` to first candidate return, count only the unfinished part of the previous frame, then the gap and current capture. Across 128 windows, `ack` fell during the previous CDP call 94 times, JPEG decoding 28 times, worker queuing 4 times and RGB conversion 2 times. The combined CDP share uses sums of nanoseconds. Timing columns below are medians (ms). The first row covers all windows; the second overlaps the final two.

|Subset|Windows|First timely|Outside|Wait|Earlier CDP left|Capture|Combined CDP|Ack to return|Combined CDP ≥30 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|All|128|88|7|5.6685|3.4603|20.80795|22.69925|27.1149|24|
|Ack to return ≥30 ms|40|0|7|16.09315|14.1036|21.7121|31.69935|35.7230|24|
|In flight, current|36|9|7|16.8019|14.6655|19.2756|31.7425|36.1523|22|
|In flight, opposite|92|79|0|5.18305|3.21095|21.33415|20.65035|25.7343|2|

Combined CDP accounted for 2986546300 / 3577561100 ns (83.48%). For the 40 late candidates it was 1288540900 / 1482699500 ns (86.9051%). In all 36 windows where the in-flight image showed the new position, CDP was still outstanding at `ack`. These windows had longer waits to start the first candidate. This split needs retrospective pixel truth. It cannot guide a live policy or justify backdating a frame.

Of 121 first matches, 33 took at least 30 ms. In 17 of these, CDP on the path alone reached 30 ms. Of 79 second matches, 78 missed the deadline. In 65 of these, CDP alone reached 30 ms. The second path starts at the same `ack` and includes earlier work. The two paths overlap and cannot be added.

All 7 missed windows were in the 40 ms group. Both the in-flight frame and the first candidate showed the new position. The former started too early and the latter returned too late. Window and frame numbers start at 1. Times in ms.

|Run|Window|Candidate|Exposure|Wait|Combined CDP|Ack to return|Overrun|
|---|---:|---:|---:|---:|---:|---:|---:|
|b2-L-3|3|18|40.1873|21.7337|39.5169|44.4497|4.2624|
|b4-B-3|6|25|40.6366|20.6008|37.4774|41.6670|1.0304|
|b5-B-4|1|15|40.3301|23.9073|39.2312|44.3557|4.0256|
|b5-B-4|5|24|40.4544|22.7306|38.0541|43.4677|3.0133|
|b5-B-4|7|28|40.5635|22.1599|38.7403|43.5873|3.0238|
|b6-V-4|3|17|40.4767|23.7358|39.1444|47.4060|6.9293|
|b7-L-4|5|23|40.4757|20.4173|37.9554|41.6643|1.1886|

## Decision and sealed evidence

The largest measured costs were the wait in the serial request sequence and the CDP round trip. Local decoding alone cannot explain all missed deadlines. Prioritize reducing the wait for an eligible source while keeping the source start, generation, valid publication, actual read and new post-return capture requirements. First check what images returned during dispatch can establish using the real Reader and Effect on historical navigation. A new closed loop requires a separate freeze. Crossing sources cannot authorize new actions or certify events.

`snap04` is closed. The public archive contains 41 lines, 634612 bytes decompressed. Statistics occupy 515356 bytes. Independent checks used decimal clocks, Pillow histograms, JPEG re-decoding and paired contingency counts. Full originals, telemetry and ZIP remain local. The ZIP in `artifacts/paired/snap04-replay/` contains 8 files. After extraction, offline Edge verified 152 panels, 868 frames, 5104 event or clock selections, 40 missed-deadline entries, both languages and a 375 px viewport.

The CPU suite passed 3517 tests, including 128 capture tests, of which 26 covered this archive. It skipped 2 GPU tests. Changed files passed Ruff lint and formatting checks. A repository-wide scan found 107 existing lint findings in 42 files, all byte-identical to the collector revision.

|File|SHA-256|
|---|---|
|`snap04.jsonl.gz`|`d7eb04a43f2b475401d514cea7eb19df69b641f1e763e4bdf1b3cba3a436192c`|
|`snap04.json`|`780ff03458534cff4d50b10aa4bbfcecae6a8137cba3a9b29c9052f7c43f5807`|
|`snap04.zip`|`00a705985d6e318a4b4e92c11bbb031b117d5f95ca9dd146125ca8d5c2742fd9`|
