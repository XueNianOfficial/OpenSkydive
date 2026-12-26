# Is there time for a new screenshot after the first proposal?

[简体中文](CAPTURE_HISTORY.md) · English · [Group statistics](capture/history.json) · [Clock decomposition](../openskydive/capture_study/history.py)

Follow-up: [open verification in 792 navigations](CAPTURE_VERIFICATION.en.md) · [two unscored capture attempts and the new protocol](CAPTURE_ADMISSION.en.md)

**Only 10 of 960 recorded changes had a matching screenshot that started after the first proposal completed and returned within 30 ms of change acknowledgment. Zero strict localizations using such a source met 30 ms.** Original scoring found 312 timely strict localizations. At first proposal completion, 289 sources were still in flight; 23 had returned and the first proposal itself was a strict hit. This motivates reducing acquisition time while preserving source and action-verification requirements.

This is a **post hoc analysis** of real model records. It uses only the C role of [pulse05](PULSE_CONSUMPTION.en.md) and [pulse06](PULSE_REENCODE.en.md): 24 and 96 formal requests, eight windows each. The real CUDA Reader localized the same goal on a private headless Edge page during Qwen3.5-4B generation. No inputs were dispatched. Actual dispatches in [CPU memory condition H](ONLINE_READER.en.md) are reported separately. The analysis reran no model and changed no score or timestamp.

## Waiting for the previous screenshot

Start at the page change acknowledgment `ack`. All 960 windows had a capture in flight, of which 151 already showed the new location. Strict scoring requires capture to start at or after `ack`. The first such capture always returned in the window with matching pixels. Only 594 returned under 30 ms, even though all 960 individual acquisitions took less than 30 ms. The gap before starting the next acquisition was small.

Each row covers 48 windows for 05 and 96 for 06. Suffixes give nominal exposure in ms. Durations are P50 ms and do not add across columns. Current counts in-flight captures already showing the new location. Remaining is their outstanding duration. Capture is the next acquisition alone; total is from acknowledgment to its return. Strict gives original strict localizations / those under 30 ms. The final columns require **source capture to start strictly after completion of the first proposal in that window**. Recapture gives windows with a qualifying screenshot returned / those under 30 ms. Relocated counts windows with strict localization from such a source, all missing 30 ms. All deadlines use the original `ack`. The three windows without a first proposal remain in the denominators.

|Run|Group|Current|Remaining|Gap|Capture|Total|Returned <30|Strict|Recapture|Relocated|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|05|paced-40|5|7.810|0.031|18.037|25.528|30|23/3|22/1|2|
|05|paced-75|11|8.620|0.033|18.114|27.053|31|37/18|48/0|0|
|05|priority-40|6|7.083|0.032|18.089|24.431|34|41/26|22/0|0|
|05|priority-75|9|9.497|0.032|18.096|27.233|31|39/21|48/0|0|
|06|A-40|7|9.114|0.032|18.200|27.790|58|89/42|41/0|0|
|06|A-75|17|8.750|0.032|18.225|26.589|61|79/40|96/0|0|
|06|F-40|8|8.565|0.032|18.075|26.765|57|89/6|53/0|7|
|06|F-75|16|9.852|0.032|18.248|27.331|64|96/36|96/0|80|
|06|R-40|13|6.079|0.032|18.218|25.523|58|96/48|72/3|31|
|06|R-75|19|9.101|0.032|18.251|27.044|63|96/37|96/0|77|
|06|S-40|19|9.710|0.032|18.313|28.069|52|50/26|28/1|13|
|06|S-75|21|10.414|0.030|18.052|28.434|55|80/9|96/5|19|

Recapture was possible in 718 windows and strict localization from those sources in 229. This counts opportunities across all recorded reads, allowing intervening events. The `pulse06` one-more diagnostic checks only the immediate successor. No online component received a window clock and no forward was inserted. `ack` is a host observation of page image decoding. Physical presentation and the browser's internal sampling time are unknown.

## Which source supplied the first strict localization?

The [source breakdown](capture/attribution.json) looks up the original `source` of the first strict localization at `t`, completion of the first non-`missing` proposal in that window. Count `start = t` separately, then distinguish `end ≤ t`, `start < t < end` and `start > t`. Each cell gives all cases / those under 30 ms. The 145 windows without a strict localization, including three without a proposal, remain in the denominator.

|Run|Windows|First strict|Returned|In flight|Start tie|Later start|
|---|---:|---:|---:|---:|---:|---:|
|05|192|140/68|1/0|137/68|0/0|2/0|
|06|768|675/244|30/23|580/221|0/0|65/0|
|Total|960|815/312|31/23|717/289|0/0|67/0|

In all 31 returned cases the first proposal itself was a strict hit. The **first** strict localization used a later start in 67 windows. The 229 windows above allow any qualifying strict localization, including those with an earlier hit using an in-flight source.

## First retained location

Filter the entire request before selecting the first retained proposal per window. Either filter can skip any number of reads. `latest` requires `open` and equality of source, delivery and newest screenshot returned by decision completion. A newer return at the same instant excludes the proposal. `moved` also requires the immediately preceding real read to be an `open` for the same goal and generation at different coordinates. Neither uses window IDs, stimulus times, ground truth or later frames. Cells are **strict / aligned but non-strict / wrong / absent (strict under 30 ms)**.

|Run|Group|Original|latest|moved|
|---|---|---|---|---|
|05|paced-40|1/2/44/1 (0)|11/0/4/33 (3)|11/0/4/33 (3)|
|05|paced-75|0/10/38/0 (0)|37/11/0/0 (18)|37/11/0/0 (18)|
|05|priority-40|0/6/42/0 (0)|41/6/0/1 (26)|41/6/0/1 (26)|
|05|priority-75|0/9/39/0 (0)|39/9/0/0 (21)|39/9/0/0 (21)|
|06|A-40|0/7/89/0 (0)|89/7/0/0 (42)|89/7/0/0 (42)|
|06|A-75|0/14/82/0 (0)|79/17/0/0 (40)|79/17/0/0 (40)|
|06|F-40|0/4/92/0 (0)|43/4/48/1 (6)|81/8/1/6 (6)|
|06|F-75|0/16/80/0 (0)|80/16/0/0 (36)|80/16/0/0 (36)|
|06|R-40|0/5/91/0 (0)|29/5/62/0 (16)|83/13/0/0 (48)|
|06|R-75|0/19/77/0 (0)|77/19/0/0 (37)|77/19/0/0 (37)|
|06|S-40|30/10/54/2 (23)|37/10/25/24 (26)|37/10/25/24 (26)|
|06|S-75|0/2/94/0 (0)|53/10/31/2 (9)|76/15/0/5 (9)|

`moved` retained all 312 timely strict hits and **30 wrong locations**. In `pulse06/r49-F`, window 6, #39 was captured at −24.0419 to −4.2297 ms. The proposal at +1.1720 ms changed from `(368,272)` to `(144,176)` while the target had returned to `(365,275)`. #40 was in flight. Only #41 yielded the correct location at +46.6990 ms, outside the 40.6900 ms window.

We also selected a stationary interval of the same nominal length 200 ms after each final window, with the original subscription still running and no new command. All 120 original first proposals were aligned but non-strict. Neither filter retained any proposal in any of the 120 intervals. A change detector can identify some moves, but alone cannot handle a new request or authorize action. Adjacent swaps share context and layouts repeat. Totals across arms only describe coverage.

## H: moving the origin changes the conclusion

For all 264 queries in `rclass02/04/09/11/13/18`, the first read used the first capture starting at or after the query. The preceding capture was in flight at query onset in 260 cases and RGB-identical to the new one in all 264. All 264 previous real encodes began after the query. In 261 cases they finished by the time the new frame returned. Remaining previous capture, idle gap, new capture and queue from return to encode start had P50/P95 of 4.659/14.652, 0.019/0.034, 16.162/18.782 and 0.140/0.259 ms. Subtracting the entire previous encode time would ignore overlapping work.

Measuring first dispatch from the new capture start gives 199/264 under 30 ms. The original query origin gives **49/264**. On the first query of `rclass02/s035`, #33 was captured at −3.3763 to +14.2520 ms and published at +25.4317 in generation 12. Eligible #34 was captured at +14.2714 to +26.8222, published at +37.7253 in generation 13, and first dispatch occurred at +38.1899. Identical pixels cannot satisfy a newer generation requirement.

```powershell
python -X utf8 -B -m openskydive.capture_study.history --verify research/capture/history.json
python -X utf8 -B -m openskydive.capture_study.attribution --verify
python -X utf8 -B -m pytest -q tests/test_capture_history.py tests/test_capture_attribution.py
```

The replay accepts fixed original archive and report digests. The original studies document process identity, model, pixel and publication checks. A separate decimal calculation on the private JSON matched all 12 groups and 264 queries. Statistics SHA-256 `b15e851b575ee10819f0d6cfb848d6d08a86429f7e51248228948a32cf294eb0`. See local replays at `artifacts/paired/<batch>/index.html`. No new live trial or default change.
