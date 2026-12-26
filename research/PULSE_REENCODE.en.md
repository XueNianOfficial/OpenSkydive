# Transient localization: benefits and costs of bounded re-encoding

[简体中文](PULSE_REENCODE.md) · English · [Preregistration](PULSE_REENCODE_PROTOCOL.en.md) · [Previous study](PULSE_CONSUMPTION.en.md) · [Raw records](transient/pulse06.jsonl.gz) · [Scores, pairs and diagnostics](transient/pulse06.json)

**26 December 2026 · Keep A.** In both the 40 and 75 ms conditions, R retrieved and correctly localized the target with eligible evidence in all 96 windows. This added 24 hits over A and cost eight extra Reader calls per request. At 40 ms, wrong proposals rose from **89 to 112**, failing a preregistered requirement. Even restricting the first proposal to a noncached, latest capture left **62 wrong locations** for R at 40 ms. No clicks occurred.

**When did the model know the location, and when did it have eligible evidence?** Across arms, the first strict hit came from an identical-image repeat in 53 windows. In all 53, the model had already proposed the right location within 30 ms from a source crossing the left boundary. None of the 53 repeat-based strict hits arrived under 30 ms. Across durations A and R reached 168/192 and 192/192 strict hits; under 30 ms the counts rose only from 82/192 to 85/192. The registered decision uses both durations separately.

## Measurement

`pulse06` tests localization on the known Relay page. All arms use our headless Edge page, the same long instruction, frozen BF16 Qwen3.5-4B, CUDA Reader and `View.locate`. The first real language goal is Search. A script swaps two icons during generation. Time runs from page acknowledgment to actual retrieval and correct localization. Eight windows share a request; pairing uses layout, duration, round and window index. Results are descriptive. No input, effect verification, acceptance receipt, native client or real desktop interaction occurred.

* [Preregistration `bf65cd0`](https://github.com/XueNianOfficial/OpenSkydive/commit/bf65cd0415858dd28a86d65745a81eaa050821be) preceded the scheduler. [Frozen `9e46755`](https://github.com/XueNianOfficial/OpenSkydive/commit/9e4675588f29a8207d33274f99f6b88a69ea8c89) contains supervision, collection, per-entry audit, shadow diagnostics, pairing and decision rules. The 329 pre-existing Python files match `517fd9e` byte for byte. Existing paths and weights are unchanged.
* **A** records eligible identical adjacent frames and keeps original target priority. **S** disables the cache at that entry with stock pacing, which can replace the frame. **F** immediately runs a real forward on the identical entry image. **R** extends F by allowing the next change in the predicted target region to bypass pacing after ≥25 ms since the initial movement encode ended and ≥5 ms since the repeat ended. Up to eight repeat attempts per request. Online checks use the current goal, published predictions, pixels and clocks. Boundaries, ground-truth positions and templates enter offline evaluation only.
* Strict localization requires both the original source and delivery to start capture at or after acknowledgment, with matching pixels, a published source, real subscriber retrieval of the same latest result and a correct `open` location. Every stage from publication through localization must meet `t + 1 ns < until`. Relaxing the start permits captures crossing the left boundary. Strict hits can follow wrong proposals; a repeat may provide valid provenance for an already known correct location.

## Preregistered results

Each row covers three layouts × four rounds × eight windows per request = 96 windows. Within-block orders `ASRF`, `SFAR`, `FRSA`, `RAFS` balance arm positions and directed neighbors. `ack` records host acknowledgment of page image decoding. `until` is just before the next swap request or the final deadline. Physical display timing was unobserved. Latencies start at `ack`; P50/P95 use hits, whereas the under-30 ms counts use all windows. All 768 windows fell entirely within real language generation. Warmups are separate.

|ms|Arm|Exposure P50/P95 ms|Strict prediction / publication / retrieval / localization|<30 ms /96|Localization P50/P95 ms|Relaxed start /96|Reader|Wrong proposals|
|---:|---|---|---|---:|---|---:|---:|---:|
|40|A|40.686/41.735|89/89/89/89|42|31.415/36.759|96|120|89|
|40|S|40.576/41.020|50/50/50/50|26|29.224/38.951|60|151|56|
|40|F|40.682/41.352|89/89/89/89|6|35.618/37.899|93|180|98|
|40|R|40.609/41.035|96/96/96/96|48|29.932/38.399|96|216|112|
|75|A|75.618/76.970|79/79/79/79|40|29.739/36.826|96|120|82|
|75|S|75.723/76.297|80/80/80/80|9|34.280/42.471|96|190|135|
|75|F|75.645/77.174|96/96/96/96|36|32.150/39.738|96|216|80|
|75|R|75.679/77.126|96/96/96/96|37|31.614/39.233|96|216|77|

R−A gained 7 and 17 strict hits, +24 combined against a minimum of 10. Layouts 7650/7654/7658 gained 8/6/10 across durations. Changes under 30 ms were +6/−3 within the maximum loss of four per duration. Each of 24 paired requests used exactly eight more Reader calls, at the limit. **The sole failed criterion** was no increase in wrong proposals at either duration: +23/−5. Five requirements passed and one failed. S and F are ablations. Neither can substitute for the primary comparison. Defaults, models and permissions remain unchanged.

### Pairing and cost

Labels give right minus left (`R-A` has A on the left). Cells are both / left only / right only / neither. Δ is the median of paired time differences in ms among joint hits. Matching retains absolute exposure gaps ≤1.5 ms as a separate sensitivity analysis. Costs use 12 paired complete requests: median/max extra Reader calls, median paired differences in summed Reader host intervals and CUDA events, and median paired full language generation time difference. Device events include stream waits; kernel concurrency remains unmeasured.

|ms|Contrast|Strict location|<30 ms|Δ ms|Matched n|Matched strict|Matched Δ ms|Δ Reader|Δ host/CUDA ms|Δ generation ms|
|---:|---|---|---|---:|---:|---|---:|---|---|---:|
|40|R-A|89/0/7/0|24/18/24/30|+1.02020|92|85/0/7/0|+1.07330|+8/+8|+30.900/+22.205|+29.858|
|40|S-A|44/45/6/1|11/31/15/39|+0.29210|93|43/43/6/1|+0.21400|+3/+3|+10.743/+6.977|+27.304|
|40|F-A|82/7/7/0|4/38/2/52|+2.61715|93|79/7/7/0|+2.50500|+5/+7|+17.651/+12.017|+50.790|
|40|F-S|47/3/42/4|3/23/3/67|+4.70740|95|46/3/42/4|+5.18565|+2/+4|+7.860/+4.863|+32.047|
|40|R-F|89/0/7/0|3/3/45/45|-2.97230|96|89/0/7/0|-2.97230|+3/+4|+11.530/+9.892|-12.735|
|40|R-S|50/0/46/0|8/18/40/30|+1.48895|96|50/0/46/0|+1.48895|+5/+6|+21.149/+16.426|+14.485|
|75|R-A|79/0/17/0|16/24/21/35|+2.45390|86|69/0/17/0|+2.69400|+8/+8|+30.227/+22.163|+11.755|
|75|S-A|63/16/17/0|4/36/5/51|+6.71590|91|59/16/16/0|+6.59350|+6/+7|+23.102/+15.003|+64.715|
|75|F-A|79/0/17/0|18/22/18/38|+2.45670|91|74/0/17/0|+2.51455|+8/+8|+29.040/+21.057|-5.187|
|75|F-S|80/0/16/0|3/6/33/54|-2.97480|91|76/0/15/0|-2.58520|+2/+3|+4.983/+5.154|-51.393|
|75|R-F|96/0/0/0|10/26/27/33|-0.63315|87|87/0/0/0|-0.82000|+0/+0|+0.641/-0.087|+0.618|
|75|R-S|80/0/16/0|3/6/34/53|-2.28600|93|77/0/16/0|-1.84090|+2/+3|+4.976/+6.827|-44.610|

|ms|R−A subset|Pairs|Strict location|<30 ms|Δ ms|
|---:|---|---:|---|---|---:|
|40|7650|32|31/0/1/0|6/8/10/8|+1.52030|
|40|7654|32|29/0/3/0|5/9/10/8|-0.42230|
|40|7658|32|29/0/3/0|13/1/4/14|+0.98940|
|40|left_first|48|45/0/3/0|10/12/14/12|+1.07330|
|40|right_first|48|44/0/4/0|14/6/10/18|+0.57885|
|75|7650|32|25/0/7/0|4/11/8/9|+5.04610|
|75|7654|32|29/0/3/0|7/6/6/13|+1.42680|
|75|7658|32|25/0/7/0|5/7/7/13|+2.45390|
|75|left_first|48|39/0/9/0|8/13/10/17|+4.83800|
|75|right_first|48|40/0/8/0|8/11/11/18|+1.66055|

`left_first` means A ran first; `right_first` means R ran first. The JSON `pairs` contains all 12 comparisons, layout and order splits, matched subsets, excluded keys, joint-hit differences and per-request costs. At 40 ms R had the lower marginal median latency, while the paired median among the 89 joint hits was **+1.02020 ms**. The two estimators use different samples. At 75 ms the paired median was +2.45390 ms. Full coverage alone cannot establish a general speedup.

### What the additional calls did

A qualifying real `target_roi` encode had to change the actual `open` coordinates for the same goal. Its successor had to be the latest, immediately adjacent, RGB-identical frame, ≥5 ms after encoding ended, with demand and generation still active. Original pacing uses 50 ms normally and a 25 ms minimum for target changes. In flight means capture began by the preceding publication and returned later. S outcomes are original frame / replacement with identical RGB / replacement with changed RGB. R releases are before / at or beyond 25 ms after repeat completion. The final columns count first strict hits only.

|ms|Arm|Opportunities|In flight|Cache disabled|Identical forwards|S outcomes|R releases|Hit from repeat|Already correct before repeat|
|---:|---|---:|---:|---:|---:|---|---|---:|---:|
|40|A|96|96|0|0|0/0/0|0/0|0|0|
|40|S|72|72|72|31|0/31/41|0/0|0|0|
|40|F|60|60|60|60|0/0/0|0/0|4|4|
|40|R|96|96|96|96|0/0/0|45/39|13|13|
|75|A|96|96|0|0|0/0/0|0/0|0|0|
|75|S|70|70|70|70|0/70/0|0/0|1|1|
|75|F|96|96|96|96|0/0/0|0/0|16|16|
|75|R|96|96|96|96|0/0/0|0/84|19|19|

There were 682 opportunities, 490 suppressions of cache use and 449 actual identical-image forwards. All 72 S attempts at 40 ms switched frames, 41 to changed content. Waiting often put the encode outside the original window. F left the following change subject to pacing. It waited 44 times at 40 ms and reached only 6/96 under 30 ms. R bypassed pacing early 45 times, with another 39 releases already due. At 75 ms all 84 releases were already due. That condition saw no early release opportunities.

Strict hits totaled 675/768. Of 93 misses, A reused a crossing source 7/17 times at the two durations. At 40 ms S had 28 windows where the encoding loop never returned an eligible capture and 18 late completions. At 75 ms S reused a crossing source nine times and finished late seven times. F at 40 ms reused a crossing source four times and finished late three times. No other group missed. All 675 strict publications led to timely real localization.

Post hoc source check: **0** of seven R-only hits at 40 ms came directly from a repeat; **4** of 17 did at 75 ms. A also hit in the paired, separately run request for 28 of R's 32 repeat-based first strict hits. Capture phase and host load varied between runs, so the 24 additional hits cannot be individually attributed to repetition.

## Can the first proposal be used?

Evaluate three read-only choices on each real proposal before selecting the first one per window: retain as is; reject stale; or, only if stale, check the immediately following real read once. The latter two require `open`, source equal to delivery and no newer capture returned by localization completion, including ties. No extra read, retry or dispatch took place. Seven values in each policy column: **strict / aligned but non-strict / wrong / absent / abstained / late / strict under 30 ms**. The first six sum to 96. Wrong and cached wrong count proposals; wrong before hit counts windows.

|ms|Arm|In-window proposals|Wrong|Cached wrong|Wrong before hit|Retain|Reject stale|At most one more|
|---:|---|---:|---:|---:|---:|---|---|---|
|40|A|232|89|89|89|0/7/89/0/0/0/0|0/7/0/0/89/0/0|89/7/0/0/0/0/42|
|40|S|116|56|9|20|30/10/54/2/0/0/23|30/10/25/2/29/0/23|37/10/25/2/1/21/26|
|40|F|232|98|49|85|0/4/92/0/0/0/0|0/4/48/0/44/0/0|43/4/48/0/0/1/6|
|40|R|223|112|50|91|0/5/91/0/0/0/0|0/5/62/0/29/0/0|29/5/62/0/0/0/16|
|75|A|415|82|82|79|0/14/82/0/0/0/0|0/14/0/0/82/0/0|79/17/0/0/0/0/40|
|75|S|305|135|76|80|0/2/94/0/0/0/0|0/2/31/0/63/0/0|34/3/31/0/28/0/9|
|75|F|405|80|80|80|0/16/80/0/0/0/0|0/16/0/0/80/0/0|80/16/0/0/0/0/36|
|75|R|409|77|77|77|0/19/77/0/0/0/0|0/19/0/0/77/0/0|77/19/0/0/0/0/37|

Of 2,337 in-window proposals, 729 were wrong, including 512 cache hits. All 729 deliveries began capture before acknowledgment and showed the opposite state. In 601 of 675 strict hits a wrong proposal came first. R at 40 ms produced wrong proposals in 91 windows: 70 once and 21 twice. Of 112 errors, 62 came directly from real repeats, 39 from cache reuse of a repeat source, and 11 from other cache hits. All 21 double errors were a repeat followed by cache reuse of that source. For A, checking at most one more read left no wrong proposals at either duration, yet kept 7 and 17 crossing sources. The known alternating icons cannot establish an authorization rule.

### Inspectable failures

Windows are numbered from one. Times are ms relative to `ack`.

* **`r03-R`, window 4:** #34 was captured from −22.6962 to −4.5128. Its repeat ended at +0.7181 and proposed the old location at +0.9425. No newer capture had returned, so the stale filter kept it. #35 reused #34 at +15.6402. The new region in #36 led to strict localization at +34.3313. The window scored a strict hit, its first proposal was wrong and it missed 30 ms.
* **`r07-A` / `r08-R`, window 5:** A was aligned by +20.4179. #46–48 reused crossing source #45. R was aligned at +18.9895; only the repeat on #46 satisfied the strict rule at +37.7291. The exposure gap was 0.0074 ms.
* **`r02-S`, windows 1 and 6:** In the first, #30 replaced eligible #29 during pacing. The forward started at +70.1428, beyond the 40.5741 ms exposure. In the sixth, #40 replaced #39 and finished at +41.8481, beyond 41.0012 ms, with no proposal in the window. The other empty window was `r58-S`, window 6.
* **`r26-F`, window 5:** An old location appeared at +15.1164. Reader started #39 at +31.7824 and the proposal arrived at +43.1569, past the 40.5967 ms right boundary. The one-more diagnostic scored it late.

## Timing breakdown

Both tables give P50/P95 ms over the request, including capture and decoding outside the stimulus. Entry inspection ends at the original encoder entry. Pacing uses actual waits only. Capture to publication uses noncached encodes. Host intervals and CUDA events overlap. Every request has an initial read. First prefix and goal are measured from the start of language generation.

|ms|Arm|Captures / cache / replacements|Capture|Reader host|Reader CUDA|Inspection|Pacing|Capture to publication|
|---:|---|---|---|---|---|---|---|---|
|40|A|1737/1605/0|18.143/20.536|3.313/4.398|2.221/3.380|0.039/0.646|—|22.746/25.998|
|40|S|1742/1455/112|18.158/20.449|3.443/4.716|2.314/3.369|0.039/0.648|24.406/36.742|24.419/40.592|
|40|F|1774/1581/1|18.145/20.595|3.486/4.385|2.272/3.195|0.041/0.616|11.175/12.577|23.370/34.511|
|40|R|1764/1536/0|18.150/20.530|3.513/4.383|2.405/3.323|0.186/0.631|—|23.032/26.025|
|75|A|1746/1614/0|18.165/20.439|3.311/4.203|2.214/3.168|0.039/0.659|—|22.572/25.687|
|75|S|1793/1481/74|18.158/20.447|3.535/5.025|2.383/3.620|0.039/0.635|33.440/44.754|30.036/40.889|
|75|F|1750/1522/0|18.165/20.606|3.441/4.182|2.384/3.166|0.184/0.647|—|22.950/26.021|
|75|R|1753/1525/0|18.151/20.513|3.493/4.327|2.412/3.291|0.186/0.636|—|23.082/25.678|

|ms|Arm|Notifications / reads / cached reads|Publication to wake|Read|Read end to location|First prefix|First goal|Full generation|
|---:|---|---|---|---|---|---|---|---|
|40|A|1535/1535/1427|0.050/0.079|0.020/0.026|0.101/0.204|173.969/221.745|276.160/325.551|2601.874/2667.742|
|40|S|1414/1414/1275|0.050/0.075|0.020/0.026|0.101/0.209|172.886/220.173|278.692/325.797|2619.261/2693.097|
|40|F|1566/1566/1398|0.050/0.073|0.021/0.026|0.101/0.194|177.034/221.200|279.945/330.308|2654.884/2757.286|
|40|R|1560/1560/1356|0.050/0.079|0.021/0.027|0.103/0.206|176.705/222.616|279.937/331.090|2633.206/2763.353|
|75|A|1544/1544/1436|0.051/0.086|0.021/0.027|0.105/0.214|173.743/224.414|278.538/327.453|2617.738/2700.378|
|75|S|1479/1479/1301|0.050/0.083|0.020/0.028|0.103/0.214|168.091/219.528|274.485/325.126|2683.355/2747.270|
|75|F|1544/1544/1340|0.050/0.077|0.021/0.026|0.101/0.203|173.965/229.147|277.943/333.551|2633.994/2692.454|
|75|R|1548/1548/1344|0.051/0.076|0.021/0.026|0.101/0.190|172.914/221.359|279.362/329.260|2642.425/2680.588|

### Post hoc: which stages fit in 30 ms?

Starting at acknowledgment, test for an eligible new capture, real Reader start and end, correct prediction, strict publication, observation, retrieval and localization. Each column uses its earliest qualifying event on the original clocks. The last column uses windows in which an eligible capture returned. No additional inference.

|ms|Arm|Capture|Start|End|Correct|Published|Observed|Retrieved|Located|First eligible capture return P50/P95 ms|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|40|A|58|53|42|42|42|42|42|42|27.790/33.755|
|40|S|52|33|26|26|26|26|26|26|28.069/34.358|
|40|F|57|18|7|7|7|7|7|6|26.765/32.659|
|40|R|58|57|49|49|48|48|48|48|25.523/32.975|
|75|A|61|59|42|42|42|41|40|40|26.589/34.365|
|75|S|55|35|9|9|9|9|9|9|28.434/35.393|
|75|F|64|59|37|37|36|36|36|36|27.331/34.427|
|75|R|63|60|38|38|37|37|37|37|27.044/34.230|

At 40 ms, both A and R received an eligible capture in only 58/96 windows before 30 ms. All 1,409 formal Reader host intervals were under 30 ms, but in those 38 windows per arm a qualifying input was still unavailable. Next, separate waiting for capture start, browser return and decode cost, and investigate provenance checks and first proposals independently. These observations do not predict a success rate for a faster capture path.

### Post hoc: when did the second source start?

This includes only windows where the immediate next real read was selected, including late ones. Relative to first proposal completion, the four cells are already returned / capture in flight / started at the same instant / started later. Every selected second capture began before the first proposal completed and returned afterward. No selected successor demonstrated a capture starting after that proposal.

|ms|Arm|Second selected|Source cells|Between proposals P50/P95 ms|Strict source cells|
|---:|---|---:|---|---|---|
|40|A|89|0/89/0/0|20.482/23.937|0/89/0/0|
|40|S|28|0/28/0/0|28.702/29.888|0/7/0/0|
|40|F|44|0/44/0/0|20.720/23.538|0/43/0/0|
|40|R|29|0/29/0/0|20.916/23.068|0/29/0/0|
|75|A|82|0/82/0/0|20.748/23.792|0/79/0/0|
|75|S|35|0/35/0/0|20.490/23.050|0/34/0/0|
|75|F|80|0/80/0/0|21.120/23.660|0/80/0/0|
|75|R|77|0/77/0/0|21.067/23.234|0/77/0/0|

438 of 464 were strict. Real capture start differs from the drawing clock in the synthetic [Flow replay](https://github.com/XueNianOfficial/OpenSkydive/blob/488dfb2514d57ee35c925baebcec20d1cf59ac49/research/FLOW_RENEW.en.md). Both studies distinguish source from delivery. Counts remain separate.

## Raw output, supervision and reproduction

* Input: `先打开搜索，然后打开相机，再去云盘，再去主页，再打开邮件，再打开日历，接着去下载，最后打开收藏`. All 96 formal replies: `搜索 | 相机 | 云盘 | 主页 | 邮件 | 日历 | 下载 | 收藏`, releasing `AFIBDEHC`, 23 non-EOS tokens and 24 forwards each, 2,304 forwards in total. First prefix, first goal and full generation P50/P95: 173.681/224.146, 278.349/330.048 and 2642.074/2725.335 ms, all 0/96 under 30 ms. This retains the original decoding path. First action, correction-to-action and verified acceptance latencies are unavailable.
* Formal: 14,059 screenshots, 1,409 Reader calls, 12,319 cache hits, 13,728 publications, 187 entry replacements and 96 initial reads. Notifications, real subscriber reads and `open` proposals each totaled 12,190, with 10,877 cached reads. Capture, host Reader, CUDA Reader and single Qwen CUDA events P50/P95: 18.154/20.521, 3.457/4.401, 2.331/3.303 and 105.451/132.341 ms. Each publication had a notification or preceded subscription. No coalescing, skips, unread tails or shutdown discards across all 100 requests.
* Cold vision load, Qwen load and initial generation: 151.420, 15546.229 and 2852.512 ms. Reply: `相机|主页`. One warmup per arm A/S/F/R with 157/147/145/144 captures and 10/13/15/18 Reader calls, excluded from scores. Including warmups: 14,298 scheduler entries, nine local RGB images, 54 hashes of 17×17 crops. Two pooled 56×56×3 sites and six individually tested color planes agreed on every window with zero unknowns, maximum single-plane error 4.1311 and minimum margin 14.0874. A CPU rerun with the original weights on each distinct image matched the Search cell and all thresholds in 1,465/1,465 CUDA predictions. All cells matched in 1,257/1,465, differing only at index 13. Exact score vectors matched in 0/1,465; maximum absolute difference 9.537×10⁻⁷.
* **Single launch.** UTC: outer 13:40:08.361, supervisor 13:40:17.464, worker verified 13:40:20.191, admitted 13:41:31.290, exit recorded 13:46:40.517, accepted 13:46:40.731, outer exited 13:46:41.114. A 16% sample reset the idle interval; the final uninterrupted 30.24 s had at least 28,577 MiB free. Across 100 pre-request checks, minimum free memory 16,779 MiB, maximum temperature 56.88°C, maximum sample age 214.3888 ms. RTX 5090, 621.47, single-thread Torch/OMP/MKL, BF16 SDPA, Edge 159.0.4402.78. A private anonymous Windows Job covered only this tree. Its 13:54:42 cutoff did not fire. Worker, supervisor and outer exited with status 0. [GPU released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8094529776).
* Local verification covered direct process handle, parent and child identities, creation time, runtime paths, physical card and both sets of 103 original JSON digests. All 337 Python files matched Git; 93 imported. The public archive supports timing, score, choice and paired cost checks. Original pixels, private receipts, runtime paths, personal logs and weights stay local. Public records alone cannot recreate OS processes or crop the original images. No external completeness, clock or annotation certification. An independent decimal reconstruction from the originals matched 12,190 reads, 2,304 shadow choices, 768 windows, 84 paired latency summaries, 168 contingency tables and 144 paired request costs.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.reencode.archive
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.reencode.deadline
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.reencode.archive --local --git
.\.venv\Scripts\python.exe -X utf8 -B -m openskydive.reencode.replay
```

The first two commands use public data. The last two require local originals; `--git` needs collector history. Add `--zip` only on initial creation; existing ZIP files are verified. Open `artifacts/paired/pulse06/index.html` or extract `pulse06.zip` alongside it. Select one of six paired contrasts and either language, filter misses, errors or repeat hits, and inspect entry, delivery and original sources by clicking a proposal. Offline headless Edge checks of the extracted replay covered 768 windows, 2,304 panels, 4,259 event displays, 12,777 frame references, 729 wrong proposals and nine PNGs. Adjacent window contexts can display the same event.

SHA-256: compressed archive `11eb744d2320d807dd7876fb4f56e813451ce72a157ea1507c17d36644805784`; report `ac8a871570328258700966223dfd36c553bf5b9ea8ee4b214cdc9b00d46e9344`; 103-file digest map `33967952ff9edfb9f2cf76a2aa6d35687b84dd87ce014cc5617ca8625e82b869`.
