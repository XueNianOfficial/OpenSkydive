# After the first dispatch: when is the open verified?

[简体中文](CAPTURE_VERIFICATION.md) · English · [Original study](ONLINE_READER.en.md) · [Historical sources](CAPTURE_HISTORY.en.md) · [Statistics](capture/verification.json) · [Recompute](../openskydive/capture_study/verification.py)

Follow-up: [CPU Reader partitions on the 328 previously used images](READER_STRIPES.en.md)

**Of 264 queries in H, 49 reached first dispatch under 30 ms, 32 issued an open, zero reached the return from that open and zero verified it within the same deadline.** The fastest verification took 70.2208 ms. Even subtracting all capture waits and acquisitions from each recorded path leaves at least 38.9859 ms. First action and verification need separate measurements and optimization.

Post hoc analysis of [18 Reader scheduling batches](ONLINE_READER_PROTOCOL.en.md). The 36 sessions matched 264 queries per arm by session and query position. Original scheduling A, forward worker restricted to class 1 in H or class 0 in L. Original CPU weights, live Delta actions in the owned headless Relay page, predefined `COMMANDS`, no Qwen or native desktop. The original audit found 792 correct navigations: 246 page changes and 792 opens, each accepted on its only check. Saves and memory commits are separate.

## One query origin

Milliseconds, P50/P95, counts strictly under 30 ms in parentheses. `issue` precedes dispatch. `sent` is the return of [Desktop.dispatch](../openskydive/relay/environment.py), which includes clicking, page event handling, simulator rendering and page decoding. The interval cannot be attributed to the input device or browser alone. `accept` is the timestamp of the first accepted open check by Effect. Require a non-cached source identical to the delivered frame, matching generation, capture start at or after the applicable read boundary, publication and recorded retrieval.

|264 queries per arm|First dispatch|Open issued|Open returned|Open verified|
|---|---:|---:|---:|---:|
|A|35.986/82.461 (41)|55.569/165.122 (26)|85.078/193.354 (0)|130.078/262.422 (0)|
|H|33.401/73.662 (49)|36.911/108.878 (32)|63.750/137.136 (0)|105.531/177.340 (0)|
|L|56.795/136.234 (0)|66.607/168.654 (0)|94.689/198.302 (0)|162.131/268.123 (0)|
|H−A median paired difference|−2.87935|−4.36545|−4.63885|−6.38445|

|H stratum|Queries|Page first|First dispatch|Open issued|Open returned|Verified|
|---|---:|---:|---:|---:|---:|---:|
|Direct open|182|0|34.110/70.314|34.110/70.314|55.444/93.467|91.838/124.596|
|Page first|82|82|32.130/75.453|94.730/133.325|115.120/159.336|152.963/194.421|
|Revision before click|12|2|66.724/75.947|70.297/114.362|92.888/134.468|128.180/167.488|
|Focus and page changed|12|6|79.753/106.356|119.162/145.420|144.266/166.761|183.728/215.017|

The last two rows describe 24 rereads within the first two rows. None dispatched under 30 ms from the original query. The first query of each `after_wait` job had another revision before the click. Measuring H from the new `submitted_at` gives first dispatch, open dispatch and acceptance of 30.660/37.035 (5), 31.527/86.575 (5) and 82.401/139.046 (0). The first query of each `at_receipt` job had a new view generation without a new command. These are separate interventions.

## Why does verification take longer?

In H, open dispatch to return took 20.638/32.250, return to acceptance 37.010/47.791 and dispatch to acceptance 59.507/73.623. After return, waiting for the source, acquiring it, queueing until prediction, Reader forward and Effect took 7.886/17.473, 15.608/19.108, 0.135/0.252, 10.488/11.491 and 0.202/0.352 respectively. The interval from verification RGB availability to final acceptance was 11.493/12.773. Percentiles do not add. Per-query segments sum exactly in integer nanoseconds. The page verification directly supplies the next open proposal and is charged once.

All 1,038 `sent` boundaries had a capture in flight. In each arm's 346 actions the first eligible frame, starting at or after `sent`, always matched the verification frame in full RGB. A skip means that the first eligible frame was absent from `readings` and verification used the following frame.

|Arm|In-flight RGB matched source|`sent` to first eligible return|Skips (page + open)|Prior encoding / forward active at first return on skips|Return gap on skips|
|---|---:|---:|---:|---:|---:|
|A|123|25.873/36.210|5+31|36/35|18.082/18.628|
|H|140|26.213/36.108|0+0|0/0|—|
|L|107|25.556/33.718|21+91|112/111|17.841/19.788|

On all 148 skips, encoding the in-flight frame began after `sent` and was still running at the first eligible return. The Reader forward itself was active in 146 of them. Four H encodes also crossed that return, without skips. Overlap shows association only. Matching RGB does not make a frame captured across the boundary eligible for verification.

## Fixed-path subtraction

Retain every recorded reread, action, queue and check, subtracting only the specified intervals per record. No rescheduling, model rerun or new system measurement. These residuals predict neither actual speedups nor theoretical lower bounds.

|H endpoint|Subtracted intervals|Remaining P50/P95|Remaining <30 ms|
|---|---|---:|---:|
|First dispatch|All pre-dispatch read waits|28.610/60.215|199|
|First dispatch|Those waits and captures|11.779/24.323|252|
|Acceptance|All read waits and captures|51.596/97.040|0|
|Acceptance|All Reader forwards supplying reads|82.907/146.113|0|
|Acceptance|All `issue` to `sent` intervals|77.970/128.453|0|
|Acceptance|Waits, captures and Reader forwards|27.148/63.591|140|

Example: H `s042`, query 5, dispatched at +26.8019, returned at +43.9112, received verification frame #89 at +58.8501 and accepted at +70.2208. The slowest case, `s043` query 3, changed pages, issued the open at +97.4844, returned at +227.1780 and accepted at +266.8407. Its open dispatch interval was 129.6936 ms. The old records cannot split rendering from transport within that interval. Test capture and Reader separately while retaining fresh post-action sources and version checks.

## Recompute and replay offline

```powershell
python -X utf8 -B -m openskydive.capture_study.verification --verify
python -X utf8 -B -m pytest -q tests/test_capture_verification.py
python -X utf8 -B -m openskydive.capture_study.navigation_replay
```

The first two commands use public records. Independent decimal arithmetic on the original JSON for all 18 batches matched all strata, both paired contrasts, revisions and skips. Statistics SHA-256 `ca385b318dee761af76c5a4de54423e5cce83064cda02fc0adb6ebfeca7950c3`. The final command needs original PNGs and the existing replay. Add `--create` only for initial export into a new directory. Open `artifacts/paired/navigation-verification/index.html` or extract `navigation.zip` beside it. Compare arms, select the initial read, reread, in-flight, skipped and used frames, and expand raw Reader, Delta and applicable Effect outputs. Local only, with no native-client material.

ZIP SHA-256 `11fe3f1182c2def97b9d919d6c06b017955a4304174f79a21b143c301552efeb`. After extraction, offline headless Edge checks covered 264 three-arm groups, 3,088 frame references and 197 original images, displayed times, filters, language selection and 1360 / 375 px layouts. References include 792 initial reads, 72 rereads, 1,038 in flight, 148 skips and 1,038 used. An image can appear in several events.
