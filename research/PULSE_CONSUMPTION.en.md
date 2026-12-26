# Transient icons: can a consumer get the right location in time?

[简体中文](PULSE_CONSUMPTION.md) · English · [Preregistration](PULSE_CONSUMPTION_PROTOCOL.en.md) · [Supervision failure and replication](PULSE_CONSUMPTION_RETRY.en.md) · [Passive baseline](PULSE_PUBLICATION.en.md) · [Raw records](transient/pulse05.jsonl.gz) · [Scores, pairs and diagnostics](transient/pulse05.json)

**2026-12-26, `pulse05`.** Across 48 pairs of 40 ms windows, priority scheduling increased timely retrieval and correct localization from **23 to 41** and completions under 30 ms from **3 to 26**. Both groups used 60 Reader calls. Net gains by layout were 7, 5 and 6, while in-window proposals at the wrong location fell from 51 to 42. This meets the registered criterion for studying bounded re-encoding on the priority path first. Defaults remain unchanged.

**Acting on the first proposal would give a very different picture.** Every one of the 41 strict hits in the 40 ms priority group followed a wrong location in the same window. The first proposal was wrong 42 times. The other six were spatially correct with a capture that crossed the boundary. At 75 ms priority gained only two strict hits, produced one more wrong proposal and reversed the direction of the latency difference after exposure matching. The study authorized and dispatched no actions.

## What was measured

Real clocks, screenshots and model inference on an isolated synthetic page in headless Edge. The known scene and long instruction from `pulse03` were reused. After a background change, the harness swapped the Search and Home icons eight times at nominal 40 or 75 ms intervals. Each `[ack, until)` runs from host acknowledgment of page image decode to the next change request or final cutoff. The models and consumer had no access to these boundaries, layout labels, centers or templates. The host clock cannot establish physical display time.

* **P** publishes only. **O** adds an independent event-loop task observing the latest value when it wakes. **C** then calls the actual `DuplexEyes.get(after=0, seq=cursor, require_fresh=True)` and original `View.locate` to produce a proposal. The cursor constrains delivery sequence; caches retain the original encoding source. No refresh requests or generation changes. Each trial includes one initial read before subscription.
* The original noncached capture must start at or after acknowledgment and return inside the window. Both original and delivered pixels must match. Target score ≥0.5, cell center within 16 px on each axis, generation zero and valid publication are required. Observation, retrieval and correct `open` localization are checked in sequence wherever applicable. Each endpoint requires `t + 1 ns < until`. Count only the first qualifying event per window. `visible` relaxes the start of the source capture alone. Latencies start at `ack`; P50/P95 use hits, while the <30 ms denominator includes every window.
* Each cell contains three layouts × AB/BA × eight windows = 48. A is paced, B target-priority. Pair by layout, nominal duration, order and window index. The eight windows in a decode are dependent. Comparisons are descriptive. Warmups and the failed batch are separate. No rematching, outcome-based exclusions or extra encodes.

## From publication to consumption

All 576 windows lay entirely within Qwen decoding. The endpoint is publication for P, observation for O and localization for C. Within each row the strict hit counts agreed at prediction completion, publication and every applicable downstream stage. No under-30 ms hits were lost after publication. Original single-site and two-site strict counts agreed. See the JSON for each stage, exposure, raw output and miss reason.

|Role|ms|Schedule|Exposure P50/P95 ms|Strict /48|<30 ms /48|Endpoint P50/P95 ms|`visible` /48|Captures / Reader / cache|
|---|---:|---|---|---:|---:|---|---:|---|
|P|40|Paced|40.689/41.226|20|4|38.183/40.268|23|844/60/771|
|P|40|Priority|40.640/41.595|44|25|27.434/35.690|48|855/60/789|
|O|40|Paced|40.610/41.252|19|4|36.311/40.003|23|848/60/771|
|O|40|Priority|40.627/41.067|40|24|25.611/35.845|47|861/60/795|
|C|40|Paced|40.638/41.394|23|3|37.843/39.987|25|851/60/770|
|C|40|Priority|40.637/41.344|41|26|26.266/35.332|47|859/60/793|
|P|75|Paced|75.671/76.517|35|20|27.787/33.541|48|845/60/779|
|P|75|Priority|75.658/76.665|37|18|30.194/36.320|48|849/60/783|
|O|75|Paced|75.704/76.781|37|19|29.941/35.840|48|846/60/780|
|O|75|Priority|75.675/76.587|38|22|29.026/34.886|48|854/60/788|
|C|75|Paced|75.625/76.324|37|18|30.819/36.637|48|856/60/790|
|C|75|Priority|75.727/77.137|39|21|28.059/36.237|48|858/60/792|

### Preregistered pairs

Four counts mean both / left only / right only / neither. Δ is the median right-minus-left latency difference in ms, restricted to original pairs with both endpoints. Exposure matching keeps absolute gaps ≤1.5 ms. `pairs` contains all 26 contrasts, matched subsets, layout and order splits, and excluded keys.

|C paced→priority|Pairs|Strict localization|<30 ms|Δ ms|
|---|---:|---|---|---:|
|40 all|48|19/4/22/3|2/1/24/21|−9.25200|
|40 matched|47|18/4/22/3|2/1/23/21|−9.65775|
|40 AB|24|8/3/12/1|2/0/10/12|−5.58640|
|40 BA|24|11/1/10/2|0/1/14/9|−10.73660|
|75 all|48|28/9/11/0|2/16/19/11|−4.19990|
|75 matched|44|24/9/11/0|1/16/16/11|+2.89530|
|75 AB|24|15/3/6/0|2/8/9/5|+4.03050|
|75 BA|24|13/6/5/0|0/8/10/6|−6.31630|

For 7650/7654/7658, strict localization at 40 ms gave `8/0/7/1`, `7/2/7/0`, `4/2/8/2` with Δ −10.87295, −5.98050, −9.01320 ms. At 75 ms the counts were `11/3/2/0`, `6/4/6/0`, `11/2/3/0`, with Δ −6.30550, −1.20540, +5.14220 ms. All four 75 ms pairs outside the tolerance were joint hits. Their exclusion applies only to the sensitivity analysis.

|Strict publication, left→right|40 ms counts|Δ ms|75 ms counts|Δ ms|
|---|---|---:|---|---:|
|P paced→priority|18/2/26/2|−4.43020|27/8/10/3|−0.21490|
|O paced→priority|18/1/22/7|−2.93515|29/8/9/2|+1.23360|
|C paced→priority|19/4/22/3|−9.24910|28/9/11/0|−4.08715|
|Paced P→O|13/7/6/22|−0.34590|30/5/7/6|−0.61045|
|Paced O→C|13/6/10/19|+1.94630|29/8/8/3|−4.61450|
|Paced P→C|12/8/11/17|+1.16260|26/9/11/2|−1.70610|
|Priority P→O|37/7/3/1|−0.95930|27/10/11/0|−0.72490|
|Priority O→C|33/7/8/0|+0.22520|32/6/7/3|−0.24600|
|Priority P→C|37/7/4/0|−0.08980|30/7/9/2|−1.03825|

P, O and C use separate requests. Role differences also include screenshot phase and system variation. Three fewer publications in priority C than P at 40 ms cannot be interpreted as three losses after publication. All 140 strict publications in the actual C traces reached correct localization within the original window.

### Wrong proposals and misses

Every in-window mismatch counts, including older sources. For **170 wrong proposals**, both the original and delivered pixels showed the opposite state. There were 159 cached deliveries. All 170 delivery captures started before `ack`, nine had already returned before `ack`. No wrong proposal followed a first strict localization inside its window. These are discrepancies between locations from old images and the current target. There were no clicks or effect verifications.

|C|Wrong / all in-window proposals|Windows with mismatch /48|Strict hits preceded by mismatch|Late / no returned frame / crossing reuse|
|---|---:|---:|---:|---:|
|40 paced|51/92|44|22/23|18/5/2|
|40 priority|42/117|42|41/41|1/0/6|
|75 paced|38/207|38|37/37|0/0/11|
|75 priority|39/206|39|39/39|0/0/9|

Across all roles 166 strict misses comprised 68 late encodes, seven cases where eligible captures never became returned frames, and 91 cases where eligible frames only reused a crossing source. C accounted for 19, 5 and 28 respectively. The last two categories subdivide `not_encoded`. Examples use one-based windows, times relative to `ack`:

* `c06-C-priority`, window 1: target `(145,173)`. Frame 27 spanned −17.4455 to +0.9864 ms, reused 24 and proposed `(368,272)` at +2.6213 ms. Frame 28 spanned +1.0187 to +19.1047 ms, published at +23.2351 and proposed the correct `(144,176)` at +23.3931. Both the early error and the later hit count.
* `c07-C-priority`, window 5: frame 38 started at −4.2649 ms and localized correctly at +17.2693 ms. Frame 39 spanned +13.7075 to +30.9706 ms but still used 38 at +32.6242. Only `visible` qualifies.
* `c50-C-priority`, window 2: frame 31 returned at +31.1791 ms. Reader finished at +41.9359 and localization at +42.1651, after the +40.8106 cutoff. `c05-C-paced`, window 6: frame 41 returned at +30.4838 ms. Pacing replaced entry 41 with 42, which returned at +48.7337, past the +40.4911 cutoff.

**Post hoc shadow replay.** Retain all proposals, only noncached ones, or the first and subsequent changes to goal/type/coordinates over a whole request. Then score the first retained proposal in each window. Filters do not see boundaries or alter the original trace. Counts mean strict / spatially correct without strict evidence / wrong / absent. The two filters give identical first-proposal distributions in these windows while retaining different events over the full stream.

|C|Original first|Noncached or changed first|Filtered strict <30 ms /48|
|---|---|---|---:|
|40 paced|1/2/44/1|22/2/11/13|3|
|40 priority|0/6/42/0|41/6/0/1|26|
|75 paced|0/10/38/0|37/11/0/0|18|
|75 priority|0/9/39/0|39/9/0/0|21|

This replay diagnoses the risk of relying on the first proposal. At 40 ms paced, filtering still leaves 11 wrong first proposals and increases empty windows from one to 13. Retrospective window membership cannot authorize live actions or predict rescheduled outcomes.

## Timing and integrity

* Formal requests: 72 decodes, 10,226 captures, 720 Reader calls, 9,401 cache hits, 10,121 publications, 31 entry replacements and 72 initial reads. Ten Reader calls per decode. All 115 paced waits occurred at 40 ms. Priority used 288 target-region and 36 watchdog encodes with zero pacing waits or early feed wakes. O recorded 2,996 notifications and observations. C recorded 3,007 notifications, 3,006 reads and `open` proposals, including 2,790 reads from cache. Subscription counts include time before and after the stimuli.
* Among C **hits** at 40 ms, paced/priority medians were 2.444/2.892 ms from acknowledgment to source capture start, 17.931/18.120 for capture, 12.575/0.676 from capture end to Reader start, 3.752/3.159 inside Reader on the host, and 0.1813/0.1861 from publication to proposal. Medians are not additive. Across all formal captures P50/P95 was 18.1532/20.4794 ms. Reader host time was 3.2718/4.7534 and CUDA event time 2.1377/3.2547. Host and device intervals use distinct clocks.
* Every BF16 Qwen3.5-4B (SDPA) reply was `搜索 | 相机 | 云盘 | 主页 | 邮件 | 日历 | 下载 | 收藏`, publishing `AFIBDEHC`, 23 non-EOS tokens each, 1,728 formal forwards including EOS. P50/P95 from generation start to first text prefix callback, first published goal and complete generation were 168.6347/193.5496, 271.9957/344.5111 and 2543.1595/2649.4158 ms. First prefix under 30 ms: 0/72. Qwen CUDA intervals: 102.9186/118.4659 ms. Logs report reference fallbacks for convolution and gated recurrent operations. The visual windows started after the first goal. Visual latency gives no end-to-end language decision, dispatch or accepted verification time.
* Three separate warmups: 424 captures, 29 Reader calls, 377 cache hits and 406 publications. One-time load: vision 148.371 ms, Qwen 15739.272 ms; cold generation 2897.484 ms, reply `相机|主页`. RTX 5090, driver 621.47, Edge 159.0.4402.78, single-thread Torch/OMP/MKL. Seven cold admission samples over 30.24 s were 14/14/14/14/14/11/15% busy, minimum 28,387 MiB free. Across 75 pre-request checks, minimum free memory was 17,305 MiB, maximum temperature 50.95 °C, oldest sample 202.8715 ms. No pressure alarms during formal trials.
* In 75/75 trials: last publication ≤ `stop` ≤ `observed_ms` ≤ `closing_set_at` ≤ `closing_at` ≤ `drained_at`. All 50 listeners ended after the synchronous close signal and before the sample following base producer drain, minimum gap 0.035 ms. No coalesced, skipped or discarded results. One outstanding notification at stop in `c47-C-priority`: frame 143, source 59, published at 2602.8901 ms in the request, stop 2602.9360; final window had ended at 1119.5396. Reads ended at 142. Forced close discards and coalescing tests are CPU simulations.
* Verified RGB digests for nine distinct PNGs. Primary: pooled mean error over 56×56×3 values per site. Independent sensitivity: R/G/B planes at both sites, each with error ≤8 and margin ≥10. Worst plane error 4.1311, smallest lead 14.0874. Zero unknown formal captures under either rule. Scores for all 576 windows, pairs and the adoption criterion agreed. CPU Reader with original weights ran once per distinct input. Across 749 CUDA predictions including warmups, Search cell and all classification thresholds matched 749/749. All cells matched 653/749. Only low-score index 13 differed, cells 281 and 158. Exact score-vector matches 0/749, maximum absolute difference 9.537×10⁻⁷.

## Replication and verification

`pulse04` at `ce66405` failed supervision because the Windows virtual environment launcher and Python worker reported different PIDs. Launcher exit 0, outer supervisor exit 1. Originals are retained. The worker parent PID and creation time were unavailable. No reconstruction or effect estimates. The [replication decision](PULSE_CONSUMPTION_RETRY.en.md) was frozen before inspecting scores. One launch of `pulse05`, collector `caad36c0274474e28413714a9ef89ae693b872b3`. Relative to the previous attempt, 321 common sources and 11 measurement and scheduling functions across two changed modules were byte-identical. A real direct-process probe passed. Six faulty handoffs failed before admission.

UTC: launch 12:48:26.576, worker verification 12:48:29.259, admission 12:49:05.087, worker exit recorded 12:52:55.233, supervisor acceptance 12:52:55.330. Both worker and supervisor exited 0. Private verification covered handle-bound creation time, parent/worker identities, session, runtime paths and versions, physical device and both file inventories. All 324 sources matched Git, with 71 imported. Path verification does not sign installed packages. The public record supports checking the local acceptance statement, 78 original JSON digests and scores. It cannot establish OS process identity independently. External clocks, completeness and annotation authentication remain unavailable for [anonymous exchange](DUPLEX_PULSE_EXCHANGE.md).

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.transient.consumption_archive
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.transient.proposal_order
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.transient.consumption_archive --local --git
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.transient.consumption_replay
```

The first two commands use the public archive. The last two require local PNGs, private receipts and weights. `--git` requires collector history. Use `--zip` only for first packaging; existing ZIPs are verified. Open `artifacts/paired/pulse05/index.html` offline or unpack the adjacent `pulse05.zip`. Switch languages, roles, pairs, miss/mismatch filters and latest capture/delivery/encoded source. Scrub to inspect older sources and subsequent correct proposals. Images, packages and process logs remain local.

Archive SHA-256 `dbde203691edf781a5c071cda6732376fc9b65190ba8c21f6aa5071b0bf971b0`; report `cdd394cdd60537ac9dd243eb3f09c2d0eb635e2ade2a870ba89c93f204c49a38`. A separate Decimal script reconstructed 3,006 localizations, 576 windows, 182 paired latency subsets and 364 contingency tables from the originals. All agreed. An offline Edge check of the final ZIP covered 576 windows, 3,263 replay events, 6,526 checks of original and delivered frames, all 170 wrong proposals and all nine PNGs. Bounded re-encoding and proposal authorization need separate experiments; this batch measured no extra encodes.
