# Pulse · Does a location change establish freshness?

[中文](PULSE_CHANGE.md) · [Protocol and pre-run capture correction](PULSE_CHANGE_PROTOCOL.md) · [Filter](../openskydive/reencode/change_filter.py) · [Public replay](../openskydive/reencode/change_study.py) · [Synthetic controls](../openskydive/reencode/change_returns.py) · [Individual outcomes](pulse_change.json.gz)

**A new location can still come from an old image.** Across 960 public windows, emitting changes reduces wrong first choices from 227 to 40 and raises timely strict first choices from 280 to 312. All 32 additional timely results come from the 40 ms R arm of Pulse06. Under simulated evidence loss, 44–62 previously timely windows go silent. Renewing unchanged locations every 32 ms preserves those timely results but raises the whole-stream error count to 118. Both candidates fail the stated requirements. Keep A and all defaults. No actions were issued.

## What is observable

Use the two public archives and 120 actual C requests from the [source-pair replay](PULSE_SOURCE_PAIRS.en.md). Perform all selections before opening the windows and truth. The filter receives only decision completion time, delivery ID, original source ID, cache bit, generation, goal, decision kind and coordinates. The only clock calculation is elapsed time since an output. No ACK, exposure, capture clock, arm, pixel digest, score, layout or future reading is visible.

- Direct emits each uncached open whose delivery ID is the original source ID. Its first choices match single from the earlier replay in every window.
- Change emits the first such open, then only after a new generation, goal, position or invalidation. A cached reading cannot seed or renew support. Any conflict or non-open invalidates support. Even a new source can be suppressed.
- Renew also permits the same direct position at least 32 ms after the last **emitted** decision. The 32 ms probe comes from earlier synthetic work. It does not bound the age of the image.

Process all 15,196 readings within their requests without window resets. The three rules retain 1,529, 1,080 and 1,181 respectively. Use integer nanoseconds for the first selected event in [ack, until). Position tolerance is 16 px per axis. Strict requires the original source and delivery to start on or after ACK with matching image state and a correct original prediction. Completion plus 1 ns must precede the right edge. A timely hit is strict and completed less than 30 ms from ACK. ACK is an offline scoring boundary without a physical refresh guarantee. All times stop at localization. No dispatch, action or completion timing is inferred.

## Observed subscriptions

The table gives **strict / aligned but non-strict / wrong / absent (timely strict)**. Eight windows within a request are related. All layouts and groups below use the same 120 requests.

|Group|Windows|direct|change|renew|
|---|---:|---:|---:|---:|
|pulse05-paced-40|48|22 / 2 / 11 / 13 (3)|22 / 2 / 11 / 13 (3)|22 / 2 / 11 / 13 (3)|
|pulse05-paced-75|48|37 / 11 / 0 / 0 (18)|37 / 11 / 0 / 0 (18)|37 / 11 / 0 / 0 (18)|
|pulse05-priority-40|48|41 / 6 / 0 / 1 (26)|41 / 6 / 0 / 1 (26)|41 / 6 / 0 / 1 (26)|
|pulse05-priority-75|48|39 / 9 / 0 / 0 (21)|39 / 9 / 0 / 0 (21)|39 / 9 / 0 / 0 (21)|
|pulse06-A-40|96|89 / 7 / 0 / 0 (42)|89 / 7 / 0 / 0 (42)|89 / 7 / 0 / 0 (42)|
|pulse06-A-75|96|79 / 17 / 0 / 0 (40)|79 / 17 / 0 / 0 (40)|79 / 17 / 0 / 0 (40)|
|pulse06-F-40|96|43 / 4 / 48 / 1 (6)|85 / 8 / 1 / 2 (6)|85 / 8 / 1 / 2 (6)|
|pulse06-F-75|96|80 / 16 / 0 / 0 (36)|80 / 16 / 0 / 0 (36)|80 / 16 / 0 / 0 (36)|
|pulse06-R-40|96|29 / 5 / 62 / 0 (16)|83 / 13 / 0 / 0 (48)|83 / 13 / 0 / 0 (48)|
|pulse06-R-75|96|77 / 19 / 0 / 0 (37)|77 / 19 / 0 / 0 (37)|77 / 19 / 0 / 0 (37)|
|pulse06-S-40|96|37 / 10 / 47 / 2 (26)|37 / 10 / 28 / 21 (26)|37 / 10 / 47 / 2 (26)|
|pulse06-S-75|96|34 / 3 / 59 / 0 (9)|79 / 17 / 0 / 0 (9)|34 / 3 / 59 / 0 (9)|
|Total|960|607 / 109 / 227 / 17 (280)|748 / 135 / 40 / 37 (312)|703 / 121 / 118 / 18 (312)|

|Historical layout|Windows|direct|change|renew|
|---|---:|---:|---:|---:|
|7650|320|204 / 33 / 77 / 6 (95)|252 / 38 / 17 / 13 (106)|237 / 34 / 42 / 7 (106)|
|7654|320|196 / 40 / 79 / 5 (88)|246 / 52 / 11 / 11 (100)|232 / 44 / 39 / 5 (100)|
|7658|320|207 / 36 / 71 / 6 (97)|250 / 45 / 12 / 13 (106)|234 / 43 / 37 / 6 (106)|

Of 227 wrong first choices under direct, change turns 141 into strict hits, 26 into aligned non-strict hits and 20 into absences. It retains 40 wrong first choices. For renew the corresponding counts are 96, 12, 1 and 118. Both preserve all 607 original strict first hits and all 280 timely ones. Two cases illustrate the difference.

- In window 3 of `r03-R`, #32 offers the old location at +7.5849 ms. Both filters suppress it and #33 becomes the first strict hit at +24.8709 ms.
- In window 5 of `c05-C-paced`, the previous direct reading #33 was (144,176). The new #36 gives (368,272) for a target now at (145,173). Its image was acquired from −35.1060 to −16.7322 ms. Localization finished at +5.6229 ms. The position really changed, but the evidence of that change arrived too late.

A post-hoc join to the source-pair records and original clocks finds the opposite pixel state on all 40 residual change errors. In 26 cases capture had already ended before ACK, and 14 captures crossed ACK. In 14 windows a later strict hit cannot repair the first error. Renew admits an additional 78 wrong repeats, 52 completed before ACK and 26 straddling ACK. This attribution is for diagnosis only.

## Lost evidence

Number observed direct opens from zero in each request. In thin0, thin1 and thin2 drop the corresponding index modulo three and every subsequent cache delivery pointing to that source. Retain an initial cache whose original was never observed. Keep the original clocks, generate no new responses and make no claims about producer speed under loss. These are three counterfactual views of the same history. The final column gives lost timely strict results for change relative to direct under the same loss pattern.

|Phase|Removed incl. caches|direct|change|renew|Timely lost|
|---|---:|---:|---:|---:|---:|
|thin0|1975|533 / 90 / 163 / 174 (197)|433 / 78 / 78 / 371 (153)|537 / 90 / 114 / 219 (197)|44|
|thin1|5516|499 / 72 / 151 / 238 (177)|364 / 50 / 96 / 450 (115)|501 / 72 / 125 / 262 (177)|62|
|thin2|6854|542 / 82 / 141 / 195 (218)|437 / 69 / 74 / 380 (164)|546 / 82 / 107 / 225 (218)|54|

Every lost timely first choice becomes an absence. Under thin0 in window 7 of `c06-C-priority`, for example, #43 remains a strict hit at +24.4437 ms, but change emits nothing in the window. Renew adds 45, 24 and 30 absences under the three deletion phases while preserving all timely hits from the corresponding direct controls. Better whole-stream counts cannot establish recovery after an unseen transition.

## Synthetic re-entry

Use the 32 historical and 32 previously used new [band-study layouts](FLOW_BANDS.en.md) with the same glyph and status readers. Each layout gets three movement patterns, two transports and two levels of command visibility. Both splits give the table below separately. Each cell describes 32 identical outcomes per split. Clocks here are unrelated to the measured subscription histories.

A direct decision occurs every 12 ms using pixels acquired 5 ms earlier. A cache repeats it after 4 ms. Request A again at 20 ms with or without an observable generation increment. Steady never moves. Move swaps A and B from 8 ms. Excursion swaps them only during [8,20). The 12 ms decision still sees the image from 7 ms. Only the 19 ms capture used at 24 ms can see the brief swap. Following the pre-run timing correction, remove that source (#5) and its cache (#6) under loss. Score in [20,52).

|Scene and visibility|direct|change|renew|
|---|---|---|---|
|Whole, steady, silent|Aligned only|Absent|Strict|
|Whole, steady, visible|Aligned only|Aligned only|Aligned only|
|Whole, move, either|Aligned only|Aligned only|Aligned only|
|Whole, excursion, either|Wrong|Wrong|Wrong|
|Lost, steady or excursion, silent|Strict|Absent|Strict|
|Lost, steady or excursion, visible|Strict|Strict|Strict|
|Lost, move, either|Strict|Strict|Strict|

Without #5 and #6 the steady and excursion observations are identical. Without a generation increment, change stays silent in both. Even a visible new generation cannot make the 24 ms decision use a post-command image. All strict synthetic first hits use the fresh reading at +16 ms. These controls concern localization and observation identity only. They do not measure application completion.

An independent standard-library replay recovered all 1,440 retained-ID lists and 11,520 first-choice records from the public observations. The synthetic forecast used expected locations without rendering. It enumerated splits before indices, while the renderer enumerated indices before splits. After joining by split, index, scene, loss and visibility, the 768 synthetic traces agree. These are cross-checks of the same inputs.

## Reproduce

Run at the repository root. The first command verifies the earlier source-pair record. The second rebuilds this study from the public inputs and the synthetic images. SHA-256 after decompression is `e0b7215ecb8004a0cf54b711a871184407b50ad4f75c5ecc6262a735c3a65309`. Use `--create` only if the output file does not exist.

```sh
python -X utf8 -B -m openskydive.reencode.source_pairs
python -X utf8 -B -m openskydive.reencode.change_study
python -X utf8 -B -m pytest -q tests/test_reencode_source_pairs.py tests/test_reencode_change_filter.py tests/test_reencode_change_study.py
```
