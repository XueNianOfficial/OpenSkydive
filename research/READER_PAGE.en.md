# rpage01–24 · Why did a faster Reader save only 0.216 ms at first dispatch?

[简体中文](READER_PAGE.md) · English · [Preregistration](READER_PAGE_PROTOCOL.en.md) · [Offline stripes](READER_STRIPES.en.md) · [Public records](online/reader-page.jsonl.gz) · [Statistics and paired clocks](online/reader-page.json) · [Recompute](../openskydive/page_study/archive.py) · [Post hoc diagnostics](../openskydive/page_study/diagnostics.py) · [Capture timing and consumed sources](CAPTURE_DEMAND.en.md)

**The registered decision keeps full-frame H as the research control. Default scheduling stays unchanged.** The four-stripe P4 forward was faster on every initial read across 528 pairs, with a median paired difference of −4.9366 ms. From query start, the median paired difference in waiting for the source capture was +4.0564 ms. First dispatch improved by only 0.2157 ms. Correct first dispatches strictly under 30 ms rose from 135/528 to 156/528. Both arms navigated correctly on all 528 queries; each verified an open in under 30 ms on 0/528.

We measured continuous vision, memory and action on our own headless Edge page. Only Delta dispatched actions. We used the original CPU weights, fixed Chinese `COMMANDS` and 6 previously used layouts. No Qwen, language first token, training, native client or desktop capture. Each session had 57 memory events and two bookmarks. This does not establish open-world or cross-restart memory.

Follow-up: the separate [serial screenshot probe](CAPTURE_STAGES.en.md) measured 128 windows without models. Of these, 88 returned a timely first eligible frame and only 1 returned a timely second frame. The query, dispatch and verification results here are unchanged.

The [offline audit of post-action checks](EFFECT_BOUNDARY.en.md) examined all 1384 navigation actions here. All 363 captures started during dispatch that matched the verification image returned after the call ended. Repeating the before image was also accepted for 24 opens. Page events establish which visits occurred.

## Decision

Pairs match wave, layout, session, job and query position. The clock starts at `q.start` after submission in `Actor.query` and stops at the first actual `issue`. A page turn counts as the first step. The original `job_result.navigation` must also pass: exactly one visit to the intended target, correct final window, all actions applied and verified. There were no missing dispatches or differing routes. Differences are P4−H in ms. Paired medians use within-pair differences. ΔP95 compares the arms' separately interpolated linear P95 values. Shared sessions and repeated tasks preclude treating the observations as independent.

|Criterion|Requirement|Observed|Decision|
|---|---|---|---|
|Audit, equivalent outputs, original scoring|Per arm: 528 correct navigations, 264 jobs passed, no errors|All passed|Pass|
|Primary gain by wave|Both >0|+18, +3|Pass|
|Pooled gain|≥24|+21|**Fail**|
|Median paired first dispatch|≤−1|−0.2157|**Fail**|
|Layouts with median <0 per wave|Each ≥4/6|5/6, 3/6|**Second wave failed**|
|First dispatch ΔP95|≤+1|−4.078725|Pass|
|Verified open ΔP50, ΔP95|≤+2, ≤+5|−5.8625, −6.45673|Pass|
|Worker cycle ratio across all non-cache forwards|≤2.50|1.804415|Pass|

Joint counts read both, H only, P4 only, neither. Each row's denominator also applies to the paired difference. Groups overlap.

|Group|Pairs|Timely H / P4|Joint counts|Paired first dispatch|
|---|---:|---:|---:|---:|
|Pooled|528|135 / 156|47 / 88 / 109 / 284|−0.2157|
|Wave 1|264|75 / 93|25 / 50 / 68 / 121|−0.9118|
|Wave 2|264|60 / 63|22 / 38 / 41 / 163|−0.0516|
|H ran first|264|75 / 77|26 / 49 / 51 / 138|−0.20125|
|P4 ran first|264|60 / 79|21 / 39 / 58 / 146|−0.2597|
|Direct open|364|81 / 96|24 / 57 / 72 / 211|−0.27345|
|Page first|164|54 / 60|23 / 31 / 37 / 73|−0.1853|
|Single read|480|135 / 156|47 / 88 / 109 / 236|−0.1435|
|Reread|48|0 / 0|0 / 0 / 0 / 48|−5.47025|
|First query per job|264|77 / 117|41 / 36 / 76 / 111|−2.3493|
|Second query per job|264|58 / 39|6 / 52 / 33 / 173|+0.26965|

Each layout has 44 pairs per wave. First queries gained 40 timely dispatches, second queries lost 19. On layout 416336 in the second wave, the count fell from 13 to 4. The pooled gain varied across layouts.

|Layout|Wave 1 H / P4|Paired median|Wave 2 H / P4|Paired median|
|---:|---:|---:|---:|---:|
|416332|17 / 17|+0.02035|8 / 20|−1.65565|
|416333|10 / 14|−1.25415|9 / 14|−0.42935|
|416334|9 / 17|−1.89875|16 / 13|+0.15375|
|416335|14 / 15|−0.78325|13 / 8|+0.0774|
|416336|18 / 14|−0.00905|13 / 4|+3.4817|
|416337|7 / 16|−3.6112|1 / 4|−0.52025|

## Event clocks from query start

The first 12 rows each have 528 observations. The last 2 restart at `submitted_at` for `change_before_click`, with 24 observations each. Cells show P50/P95 in ms, with counts under 30 ms separately. Proposals may be superseded. `sent` marks return from the dispatch call. Only external draw stimuli provide an `ack`. None of these clocks measure physical display.

|Event|H|<30|P4|<30|
|---|---:|---:|---:|---:|
|Initial source capture starts|4.5654/15.895955|527|8.25005/12.08402|525|
|Capture returns|19.20265/31.03271|495|24.0033/29.747105|508|
|Prediction completes|30.38005/42.17435|223|30.14575/36.27742|242|
|Valid publication|30.40595/42.19924|217|30.1663/36.308315|240|
|Actual read|30.432/42.223965|211|30.1886/36.346365|237|
|First proposal|30.81945/42.599945|164|30.56275/36.91479|192|
|Ready to dispatch|31.1014/72.25425|139|30.86305/68.181575|158|
|First dispatch|31.1472/72.31287|135|30.8957/68.234145|156|
|Open dispatched|36.4641/107.39997|81|35.2508/108.123945|96|
|Open returns|57.79475/135.27561|0|58.4711/140.541375|0|
|Open verified|94.29025/176.19127|0|88.42775/169.73454|0|
|Query ends|94.2961/176.20059|0|88.437/169.74144|0|
|Revision → replacement dispatch|31.18525/39.000795|8|30.58185/36.6892|8|
|Revision → verification|79.915/149.32922|0|80.13615/121.48906|0|

Paired medians for open dispatch, verification and query end were −0.9167, −6.4658 and −6.4667 ms. Verified-open P50 for direct and page-first paths was 85.40155 and 142.7504 ms on H. On P4 it was 78.7553 and 127.2517 ms. Even starting at dispatch of the open itself, minimum time to acceptance was 39.9734 and 37.5917 ms.

First queries included revisions under `after_wait` and external displacements under `at_receipt`, 24 each. Across the 48 rereads, first proposals arrived in under 30 ms on H 23 times and P4 34 times. Timely first dispatches from the original clock were 0 for both. Displacement draw `ack` to dispatch P50/P95 was 30.82505/47.908635 and 28.11155/47.224185 ms; counts below 30 ms were 11/24 and 17/24. The original query clock includes the draw and reread.

### Stages

P50/P95 in ms for initial reads and post-open checks, each with 528 observations. After an open the wait for a new image starts at `sent`. Every path reconciles in integer nanoseconds from the monotonic clock. Stages add within a record; quantiles cannot be added. Total policy computation before first dispatch had P50 0.39625/0.3545 ms, including replacement computation where required. The statistics include `first_parts_ms`, `accepted_parts_ms` and `checks`.

|Interval|Initial H|Initial P4|After open H|After open P4|
|---|---:|---:|---:|---:|
|Dispatch to return|—|—|18.68625/30.7086|18.75315/32.83318|
|Wait for source|4.5654/15.895955|8.25005/12.08402|6.2091/17.22867|6.51725/16.827525|
|Capture|15.85375/18.366975|16.46725/18.498995|14.59045/18.40369|16.97185/18.712475|
|Return to encoding start|0.13105/0.22456|0.13535/0.230485|0.1276/0.22941|0.13235/0.21174|
|Worker entry and resize|0.17365/0.29072|0.1908/0.315605|0.17375/0.30166|0.18995/0.30363|
|Reader wrapper|10.54285/11.256145|5.59205/6.70644|10.56925/11.30456|5.5678/6.587645|
|Pooling and return|0.22905/0.33283|0.1776/0.30223|0.22805/0.336045|0.17755/0.306055|
|Prediction to publication|0.0245/0.0349|0.0203/0.03423|0.0247/0.0358|0.0202/0.034365|
|Publication to read|0.0247/0.042265|0.0231/0.039695|0.02475/0.04516|0.0231/0.04|
|Effect|—|—|0.20415/0.331725|0.17715/0.3074|

## Post hoc: how the preceding read shifts query timing relative to capture

Both arms used the first eligible capture starting after the query, without skips or cache reuse. The preceding capture was still in flight at query start in 523/527 cases. Using the return of the source behind the preceding actual read as a common origin, we checked each record:

`wait = eligible capture start − query start + time added by skipped eligible frames`. The last term was always 0. Processing the preceding source overlaps serial captures, so its Reader time cannot be added to this query.

|Clock (ms)|H median|P4 median|Median paired difference|
|---|---:|---:|---:|
|Previous Reader|10.55855|5.5752|−4.91765|
|Previous source return → query|11.956|6.99315|−5.0971|
|Previous source return → eligible capture start|17.7011|16.5599|−0.85785|
|Age of preceding capture at query|11.5309|6.96115|−4.8998|
|Remaining time on preceding capture|4.54975|8.22485|+4.056|
|Wait on this query|4.5654|8.25005|+4.0564|
|Capture on this query|15.85375|16.46725|+0.1435|
|Initial Reader on this query|10.54285|5.59205|−4.9366|
|Other time including reread|1.06595|1.0067|−0.0601|
|Query → first dispatch|31.1472|30.8957|−0.2157|

- In 286 pairs P4 dispatched earlier; in 242 it dispatched later. Among the slower pairs, the wait increase alone covered the forward gain in 172, wait and capture together covered it in another 65, and other time was needed in the remaining 5. The corresponding breakdown for the 88 H-only hits was 70, 18 and 0.
- In 439 pairs with one intervening capture on both sides, the arms recorded 135/107 hits with a paired median of +0.1798 ms. With two intervening captures on H and one on P4, the 87 pairs yielded 0/49 hits and a median of −12.4528 ms. The reverse pattern occurred in 1 pair and two intervening captures on both sides in 1 pair. Neither arm hit in those cases. These are observed subgroups without random assignment.
- Starting at source capture would yield 419/479 hits, omitting the actual wait. Starting at initial submission still yields 135/156 with a paired median of −0.2167 ms. The next priority is measuring the stages of serial capture while retaining the query boundary and rereads on revision.

### Two kinds of long events

These post hoc filters leave every denominator intact. The viewer links to the original batch and frame. Jobs and query positions here count from 1; public pair keys count from 0.

- **Capture ≥100 ms.** In every process, the first session had both its initial frame and one later frame at this threshold. The 24 later captures took 108.2049–124.1235 ms. H/P4 had 12 per arm, 7/10 overlapped a query, and 5/3 supplied an actual read. A capture can overlap a query without being consumed.
- **Reader ≥30 ms.** H had 0, P4 had 12, exactly one per process in its second session at cumulative non-cache call 374–393. They took 57.5257–62.1422 ms and all overlapped the following capture of 54.8911–61.5893 ms. Of these, 5 overlapped a query; 6 supplied actual reads: 3 save dispatches, 1 draft, 1 open verification and 1 page turn after displacement and reread. None supplied a query's initial read. In 11 cases one stripe exceeded 170000000 thread cycles; on `rpage05/s038` frame 174 all four were below 23000000. We lack GC, scheduling and browser-stage traces to identify a cause.
- **Slowest first dispatch.** H `rpage04/s036`, job 3, first query: frame 88 led to proposal F at +33.2535 ms. The revision arrived at +33.2592 ms. Frame 89 ran from +22.2843 to +137.4311; frame 90 qualified. Only target H was opened, `open (592,400)` at +167.2455 ms, 133.9863 ms after revision. P4 `rpage23/s035`, job 2, second query: frame 57 started before the query with 117.9001 ms still remaining. Frame 58 returned at +135.1868 ms; dispatch was at +141.594 ms.
- **Slow reread.** P4 `rpage23/s034`, job 7, first query: proposal H at +27.9388 ms. Following displacement, the reread used frame 174 with a 58.4293 ms forward. Page turn at +122.6846 ms, open at +166.8644 ms, acceptance at +208.9547 ms.
- **Slowest verification.** H `rpage09/s043`, job 2, first query: page turn at +31.5215 ms, return at +147.9186 ms. The call contained the entire capture of frame 57, lasting 112.9214 ms. Open at +197.0023 ms, acceptance at +257.7717 ms. P4 `rpage15/s043`, job 10, first query: after displacement, page turn at +109.9581 ms, open at +182.3358 ms and acceptance at +262.0619 ms. Neither kind of long event intersected this last query.

## Perception cost and integrity

We retained `episode`, `drive`, `Actor`, `VerifiedMemory`, `paced`, `latest_only=False`, explicit `ONLINE_PUBLICATION` and natural shutdown. H ran the full image. P4 used column boundaries `0,9,15,21,30` and 48 extra input pixels on internal edges. It trimmed and joined logits before one global pooling pass. Both arms used the same wrapper and 3 resident helpers. The vision thread handled the full image or the first stripe. Only actual forward workers were restricted to Windows class 1, with endpoint and restoration checks for all 28687 worker calls.

|Measure|H|P4|
|---|---:|---:|
|Captures / observations and publications / cache|7203 / 7178 / 1211|6672 / 6648 / 968|
|Older generation at publication / reads / cache refusals|3500 / 2459 / 354|3185 / 2462 / 365|
|Non-cache calls / model forwards|5967 / 5967|5680 / 22720|
|Forward wrapper P50/P95 (ms)|10.6934/12.19104|5.6756/7.34518|
|Non-cache capture start to publication P50/P95 (ms)|27.6505/31.60828|23.0808/26.663415|
|Union / sum of model intervals (s)|63.8565681 / 63.8565681|31.8536036 / 119.1901771|
|Total worker cycles|198096582353|357448379934|

On P4, all 5680 calls had four distinct roles and overlapping model intervals for all four stripes, totaling 27.828906 s of four-way overlap. Intervals can include time off CPU. They do not prove simultaneous execution on physical cores, and cycle ratios do not measure system energy.

We checked the latest publication, source, generation and shutdown clock for every read and refusal. No reads used older generations, cached or closed results. No drain discards; 25/24 captures were never encoded. All 692 navigation checks per arm accepted the first eligible capture after `sent`, with a preceding frame in flight. H/P4 had 615/618 save checks including 399/402 WAITs, 168 accepts each and 48 retries each. A WAIT retains `sent` and raises `min_seq`. Cumulative skips from the original return were 2595/2629 frames; from the updated sequence and time boundary they were 354/365. Checks share time; summing durations from dispatch would double-count it.

We reran full-frame CPU inference locally for all 11647 non-cache predictions. Each arm covered the same 328 RGB images as the offline study, with consistent grids per image. We verified 1312 local grid files covering 328 distinct grids. FP32 grids matched byte for byte on every call. Independent FP64 softmax had maximum score difference about 5.67e−7 and 0 cell changes. All 139764 goal locations, 337763 scores and cells, and 1384 actual navigation locations matched. Grid tolerance was 0.0001, vector tolerance `1e−5 + 1e−5·abs(reference)`. Cells, threshold decisions and choices must match exactly. All 528 pairs agreed on source and delivered RGB, event, scores, cells, Delta logits, first proposal, final choice and visit history at the corresponding steps.

## Memory, ablations and complete jobs

Each arm passed 24/24 sessions, 264/264 jobs and 168/168 revision injections. Each of the 11 save conditions had 24 jobs. Clean and delayed saves produced 48 eligible commits with 0 incorrect or missing commits. There were 48 `not_accepted`, 144 `obsolete` and 24 blocked before dispatch. Duplicate, prior and in-flight tickets were rejected 240, 216 and 24 times. Version changes blocked 48 dispatches and changed views blocked 24. No wrong or extra visits, new dispatches after invalidation or stale reads.

We recomputed 1307/1310 Effect outputs, and per arm 1320 non-receipt Delta outputs, 72 each for gate and candidate (48 committed and 24 discarded), 192 Receipt outputs, 24 interrupted logits, 240 save goals, 24 blocked goals and all shadow outputs. All matched. Replaying the fixed trajectories yielded the same table in both arms. The equal-image subset uses first queries only, with identical command and source, different backup bookmarks and different targets.

|Policy|Correct / 528|Perfect sessions / 24|Both correct on equal images / 58|Waited while paused / 696|
|---|---:|---:|---:|---:|
|frame|10|0|0|696|
|GRU|266|0|10|696|
|Transformer|486|6|42|694|
|hybrid|520|16|58|696|
|additive|356|0|58|696|
|Delta|528|24|58|696|
|terminal_only|336|0|58|696|
|no_replacements|336|0|58|696|
|dictionary|528|24|58|696|

For `rpage13/s044`, the targets and Delta both read `GCCGAGAGGAAGAGAGGAGAKG`, hybrid returned `GCCGAGAGGAAGAEAGGAGAKG` and `terminal_only` returned `GJKGAGIGGIIGIGFGGLGLKG`. Getting both equal-image cases right can still miss later bookmark changes. The dictionary used the same write eligibility and also got every query right.

|Timing (P50/P95, ms)|Count per arm|H|P4|
|---|---:|---:|---:|
|Pool start and restoration probes|12|1.78135/2.65296|1.91975/2.863385|
|First session, first capture returns|12|172.20895/181.760525|171.3625/179.446775|
|First session, first forward|12|14.4001/15.346395|9.41925/9.805575|
|First session, first publication|12|187.45795/197.130315|181.6672/189.527785|
|Second session, first publication|12|30.64445/33.3776|22.527/35.80142|
|Successful receipt to commit|48|1.78305/3.03189|1.77615/3.958935|
|Save job submission to save settlement|264|169.5527/347.48536|153.4503/355.69205|
|Save job submission through both settled queries|264|399.6966/593.87995|373.72865/575.259025|
|First session end|12|5041.12555/5572.474425|4606.078/5659.975435|
|Second session end|12|4442.81625/5119.33512|4219.48465/5183.87861|

## Evidence, recomputation and offline replay

Preregistration `886c5fd`, collector `3c27ecc`, 386 source files, 104 imports. On 2026-12-26, 16:09:24–16:12:29 and 16:13:27–16:16:42 UTC, each wave ran 12 independent processes once, all exiting 0. Only integrity checks and fresh admission separated waves. Peak system CPU busy over 15 consecutive pre-launch intervals was 13.9079% and 11.0624%. During execution, 176/186 intervals averaged 13.3404%/12.4551%, none above 35%. The readings cannot identify a particular process. i9-14900KF, Edge 159.0.4402.78, Python 3.12.13, Torch 2.12.1+cu132, OpenCV 4.14.0 with its original 32 threads, Torch/OMP/MKL 1 thread each, CUDA hidden, no model warmup.

The public archive has 97 lines: 1 for supervision and load across both waves, then process and metadata, two sessions and a full-frame reference for each batch. It preserves raw model outputs, source and action clocks, stripes, receipts and incorrect proposals. RGB, full grids, machine identifiers, thread IDs, masks and weights stay local. Public checks reproduce consistency and scoring. Recomputing the models and checking original process evidence requires the original machine.

```powershell
python -X utf8 -B -m openskydive.page_study.archive
python -X utf8 -B -m openskydive.page_study.diagnostics --full
python -X utf8 -B -m pytest -q tests/test_reader_page.py tests/test_page_analysis.py
```

With full Git history, add `--git` to `archive`. On the original machine also add `--local`, explicitly setting empty `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `HF_HUB_OFFLINE=1` at process creation. Collection is closed. Run `python -X utf8 -B -m openskydive.page_study.replay` without flags to verify the existing files locally.

Open `artifacts/paired/reader-page-replay/index.html` or extract `rpage01-24.zip` beside it first. Filter by “H only” or “Reread” and switch sources by event. Synchronized playback at 1/20 speed shows the latest returned image, stopping each arm at query end. Rings indicate frames behind actual clicks. Expand the evidence for logits, sources, workers, tickets and discarded candidates. The slow-frame menu includes initial captures. Session clocks are in ms; stripes, pair clocks and stages are in ns.

After extracting the final ZIP, offline Edge verified 328 images, 1056 query panels, 13875 capture records, 24944 synchronized clock checks and 60 long events. Language switching and mobile layouts passed. The CPU suite passed 3474 tests and skipped 2 GPU tests.

- Public archive SHA-256 `8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`
- Statistics SHA-256 `e0e98c745bc10968f9b517bfa8fa7bac4a1f99740b8be029cc6ba9b397067490`
- Local replay ZIP SHA-256 `73651056dfdf4fd91d98357f0d1a957ee6e17d805cf43f4243f1ce14f3f03408`
