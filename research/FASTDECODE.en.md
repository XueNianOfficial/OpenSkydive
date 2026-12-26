# CUDA Graph decoding with frozen Qwen and browser evaluation

[简体中文](./FASTDECODE.md) | English · [Scheduling and language controls](./PAIRED.en.md) · [Decoder](../openskydive/fastdecode/graph.py) · [Action audit](../openskydive/fastdecode/decisions.py)

**2026-12-26. Fixed-prefix reuse enabled earlier dispatch and led to seven extra visits.** In the second paired study, median first dispatch with streaming and a fixed prefix took 32.666 ms on fixed tasks and 26.245 ms on longer held-out tasks. Final scores were 109/112 and 44/48. Both-graph streaming passed all trials in the same runs. The first action may turn a page. Only 10/112 and 19/48 fixed-prefix streaming trials issued an open below 30 ms and passed strict scoring. Both accelerators remain opt-in.

## From submission to confirmation

The isolated headless Edge page used live BF16 Qwen3.5-4B, a CUDA Reader and CPU Effect and Receipt models. Four balanced rounds per task held instructions, layout seeds, faults, paced vision, the single writer and [Relay scoring](../openskydive/relay/evaluate.py) fixed. `eager` uses the original dynamic cache. `graph` replays prefill and individual steps. `stream` releases validated prefixes; `buffer` waits for the whole output. All actions stayed on the fictional page. Values are P50 / P95 in ms from initial submission; replacement and stop use the new submission as origin.

| Tasks · condition | First action | First open issued | Replacement to new action | Stop to end | Whole task |
|---|---:|---:|---:|---:|---:|
| Fixed · eager stream | 142.5 / 222.4 | 179.6 / 275.1 | 186.6 / 247.7 | 24.8 / 52.2 | 483.2 / 669.5 |
| Fixed · eager buffer | 297.5 / 463.5 | 333.2 / 489.1 | 166.2 / 302.6 | 16.6 / 18.2 | 596.3 / 851.4 |
| Fixed · graph stream | 36.4 / 69.8 | 73.2 / 133.2 | 47.0 / 54.3 | 17.6 / 19.9 | 303.0 / 490.2 |
| Fixed · graph buffer | 69.5 / 102.4 | 101.7 / 148.5 | 49.8 / 68.9 | 16.3 / 17.5 | 339.3 / 517.1 |
| Held out · eager stream | 138.7 / 215.1 | 180.1 / 264.9 | 181.3 / 224.3 | 57.9 / 58.8 | 860.0 / 1218.3 |
| Held out · eager buffer | 590.2 / 953.1 | 623.5 / 975.9 | 372.8 / 535.8 | 18.3 / 18.9 | 1075.0 / 1577.5 |
| Held out · graph stream | 36.6 / 71.5 | 73.3 / 102.5 | 45.1 / 57.1 | 18.2 / 19.9 | 480.8 / 667.8 |
| Held out · graph buffer | 135.5 / 219.6 | 175.4 / 263.3 | 80.8 / 107.5 | 17.1 / 18.7 | 584.0 / 812.0 |

- Per arm: fixed 112/112 final, 92/112 strict, 32/32 replacements, 8/8 stops; held out 48/48 final, 40/48 strict, 8/8 replacements, 4/4 stops. Misroutes and truncated saves required corrections on 5, 8, 22, 23, 24 and 103, 108. Retries totaled 52 and 20 per arm. No new obsolete dispatch or accepted stale read. Graph streaming blocked 106 and 40 attempts to reuse old encoder evidence for verification.
- We paired by task and round and bootstrapped whole tasks 2,000 times. Graph stream minus eager stream: median first-action difference −106.041 ms, 95% interval [−123.536, −100.748]; whole task −159.337 [−183.776, −140.320]. Held out: −101.982 [−120.508, −97.988] and −378.421 [−456.138, −265.572]. Graph buffer minus graph stream added median 39.105 and 111.022 ms to the whole task. Rounds repeat the same tasks on one system.
- From **decoder entry** to first publication, graph streaming took 35.417 / 46.597 and 35.765 / 47.198 ms. From the corresponding request submission, it took 36.229 / 47.013 and 36.354 / 48.418 ms. Median publication to first dispatch of that version was 0.300 and 0.321 ms. First actions that opened directly without a page turn took median 36.455 (48 trials) and 36.609 (24 trials). Of 99 fixed trials dispatching during the corresponding decode, 55 opened early. On held-out trials both counts were 48. The **first accepted open** took 155.970 / 283.644 (104 trials) and 137.725 / 289.718 (44 trials). Stops interrupted open verification.
- A worker timer targeted 30 ms. Actual graph stream medians were 30.761 and 30.653 ms. None of the 8 and 4 timed revisions had an earlier input. We kept `r02-c109-eager_buffer` despite its 56.842 ms timer. Other revisions and stops followed the first open dispatch; an in-flight action may finish. Graph streaming cancelled 29 and 12 decodes in progress. Of the discarded results 24 and 12 were non-EOS, 5 and 0 were EOS. Invalidation to decoder return took 7.821 / 10.259 and 5.894 / 10.444 ms. Host cancellation lets already submitted CUDA work drain.
- Graph streaming ran the Reader 1,863 and 1,160 times. CUDA intervals were 0.994 / 1.962 and 0.970 / 2.002 ms, capture start to prediction 17.485 / 22.360 and 18.669 / 23.239 ms. All cache hits had identical captured RGB to their sources. Minimum sampled free memory on the entire board was 15,668 and 16,009 MiB. No pressure exclusions. Host submission intervals or single-stream CUDA events cannot establish concurrent kernels across streams.

## Language-only ablation

`graph02` used 82 unique inputs: 50 task instructions and revisions after removing note literals and hard stops, plus 32 seeded repetitions, revisions and multi-target inputs. Each ran once per arm. The first three arms issued prefill operations individually. The fourth also captured prefill. Host time includes tokenization, generation, progressive text decoding and EOS, excluding chat-template assembly, loading, warmup and offline parsing.

| Condition | First token | Subsequent CUDA steps incl. EOS | Complete generation | Same IDs as original | Median speedup on same IDs |
|---|---:|---:|---:|---:|---:|
| Original | 74.633 / 114.673 | 45.006 / 67.474 | 329.084 / 755.323 | 82/82 | 1.000× |
| Static cache | 69.178 / 93.578 | 43.227 / 64.327 | 319.987 / 740.179 | 79/82 | 1.054× |
| Step graph only | 70.690 / 128.317 | 10.225 / 10.922 | 135.387 / 239.324 | 79/82 | 2.497× |
| Both graphs | 23.631 / 25.473 | 10.237 / 10.965 | 80.234 / 182.121 | 79/82 | 3.987× |

Both graphs: 82/82 first tokens, 506/506 subsequent CUDA intervals and 0/82 complete generations below 30 ms. All 82 parsed plans matched. On inputs 1, 59 and 75 the original responses were `邮件|收藏`, `主页|主页|邮件` and `搜索|搜索|相机`. All three static arms used ` | ` instead. Separator ID 91 became 735 and 220, adding five steps in total. The discrepancy already occurred with static cache alone. The specific numerical cause remains open. All three static arms agreed token for token. Matching the reference measures fidelity. The [protocol trials](./PAIRED.en.md) retain the semantic failures on repetitions, revisions and revoked steps.

In the browser, compare equal prompts and versions only when both decodes completed. Fixed streaming matched IDs on 100/104, buffering on 132/136. All differences were spaces in task 1. Valid parsed plans matched on 104/104 and 136/136. Held-out streaming matched IDs on 44/44, buffering on 52/52. Either-side cancellations account for 40 and 8 fixed pairs and 12 and 4 held-out pairs. Re-decoding the IDs with the local tokenizer reproduced raw outputs and recorded prefixes for 808 decodes including warmups across the two suites.

**The superseded versions released different prefixes.** We paired every revision and stop, including old decodes that finished before invalidation. In [fixed streaming](./paired/speedfixed01-revisions.json), eager and graph raw text differed on 27/40 pairs and published sequences on 20/40. In 11 pairs only the eager decode was still in progress at cancellation. [Held-out streaming](./paired/speedheldout01-revisions.json) had 8/12 raw and 2/12 publication differences. Buffered arms had zero publication differences. Actual consumption and dispatch of old goals matched in every pair. No old releases, consumption or new dispatch occurred after replacement. [Smoke check](./paired/speed01-revisions.json) is separate.

## Removing padding and reusing the fixed prompt

The [second language-only run](./paired/header02.json) paired the same 82 inputs again. Alongside the original and both graphs, `aligned` captures exact input lengths and `header` restores the first 128 tokens of the fixed system prompt. Both omit padding. The entire constant header is 150 tokens. The CPU verifies the header and captured length and rejects mismatches. Initialization only sees the fixed prompt when copying KV, convolution, recurrent state and lengths. Each prefill restores a private working copy. User content never enters the seed. [Source](../openskydive/fastdecode/header.py) · [Earliest parseable time](./paired/header02-availability.json)

| Condition | First token | Earliest parseable goal | Goal <30 ms | Complete generation | Same IDs as original |
|---|---:|---:|---:|---:|---:|
| Original | 139.621 / 151.723 | 228.961 / 320.460 | 0/82 | 566.370 / 1411.241 | 82/82 |
| Both graphs | 23.756 / 24.817 | 34.224 / 45.259 | 0/82 | 76.513 / 177.794 | 79/82 |
| Exact length | 23.398 / 24.447 | 34.040 / 45.135 | 0/82 | 75.486 / 178.618 | 81/82 |
| Fixed prefix | 14.652 / 15.624 | 25.316 / 36.165 | 69/82 | 66.884 / 166.400 | 80/82 |

Earliest parseable time is arrival of the delimiter after a valid first goal or completion of a valid delimiter-free generation. We recomputed this from measured prefix times, excluding vision and dispatch. The fixed prefix finished 15/82 full generations below 30 ms. On 79 pairs matching the two-graph IDs, median first-token and whole-generation differences were −8.972 and −8.780 ms. The original was slower in this run; comparisons stay within each run. The 38 extra graphs covering 19 lengths took 9.482 s to set up. Seeding took 125.980 ms. Minimum board free memory sampled during trials was 16,364 MiB. Only captured lengths are supported.

All parsed plans matched the original. Removing padding left one ID difference on input 1. The fixed prefix differed on 1 and on 47, where `喜欢 | 邮件 | 下载` became `喜欢|邮件|下载`. Both changes can affect separator choice. One machine and one template give limited evidence for general token fidelity.

## Fixed prefix in the browser: the cost of early dispatch

The [16-trial smoke test](./paired/prefix01.json) compared two-graph execution and fixed-prefix reuse on the same model, each with streaming and buffered release. We precompiled 25 input lengths from 160 through 184, logged the selected path for each prefill and compared a digest of all seed tensors before and after the run. Vision pacing, page, scoring and the 30 ms worker-thread revision were unchanged.

In `r01-c025-header_stream`, the model published Mail (D) at 28.4425 ms, the controller issued the open at 28.8143 ms, a revision arrived at 30.7722 ms and the dispatch function returned at 64.5351 ms. The page visited `DF` where scoring required `F`. Reaching the correct last window still scored a failure. No new obsolete dispatch occurred after invalidation. Dispatch return is a host timestamp; the browser's precise click receipt time is unknown. This failure was one of the 2/4 first inputs below 30 ms for streaming with the fixed prefix. All three other arms finished 4/4. This smoke test is too small for a general comparison. [Raw](./paired/prefix01.jsonl.gz) · [Revision timing](./paired/prefix01-replacement.json) · [Publication and consumption](./paired/prefix01-revisions.json) · [Decisions](./paired/prefix01-decisions.json) · [Opens](./paired/prefix01-opens.json)

### Four arms and four rounds, retaining every failure

We reused both task sets, four trials per task per arm. The held-out set had already appeared in previous studies. `header` checks the full 150-token system header and reuses state for only its first 128 tokens. The four arms shared resident weights and graphs in each run. Preparing 25 additional lengths took 5.995 and 3.307 s; seeding took 125.100 and 86.992 ms. Seed digests matched before and after. Pressure screening retained 448/448 and 192/192. Times below are P50 / P95 in ms from initial submission. The first accepted open is the earliest open with an `accept` verdict. Stops and other trials without such a verdict leave 104 fixed and 44 held-out observations per arm for this metric.

| Tasks · arm | Final / strict / revised incl. stops | First action | First open issued | First accepted open | Whole task |
|---|---:|---:|---:|---:|---:|
| Fixed · graph stream | 112 / 92 / 40 | 39.778 / 75.400 | 94.255 / 140.962 | 194.214 / 332.226 | 377.810 / 622.803 |
| Fixed · graph buffer | 112 / 92 / 40 | 74.430 / 110.363 | 118.518 / 178.389 | 219.557 / 393.985 | 412.781 / 650.702 |
| Fixed · header stream | 109 / 89 / 37 | 32.666 / 64.491 | 79.925 / 130.921 | 188.657 / 332.376 | 371.330 / 598.409 |
| Fixed · header buffer | 112 / 92 / 40 | 64.154 / 99.948 | 112.194 / 165.741 | 214.449 / 364.336 | 407.445 / 604.929 |
| Held out · graph stream | 48 / 40 / 12 | 34.050 / 69.441 | 72.893 / 102.079 | 149.887 / 318.269 | 558.419 / 773.324 |
| Held out · graph buffer | 48 / 40 / 12 | 126.998 / 197.630 | 176.371 / 248.615 | 242.767 / 400.250 | 643.014 / 927.132 |
| Held out · header stream | 44 / 36 / 8 | 26.245 / 38.812 | 56.155 / 101.221 | 148.139 / 297.724 | 533.132 / 787.858 |
| Held out · header buffer | 48 / 40 / 12 | 114.334 / 187.278 | 165.810 / 240.425 | 234.644 / 392.052 | 647.731 / 936.639 |

- Denominators: 112 / 112 / 40 fixed and 48 / 48 / 12 held out. Each arm made 52 and 20 retries, with zero new obsolete issues or accepted stale observations. Fixed-prefix streaming produced 51 and 38 first actions below 30 ms: 32 and 15 page turns, 19 and 23 opens. Of these trials 48 and 34 passed final scoring, 39 and 27 passed strict scoring. Fixed-prefix buffering had 5 and 0 first actions under 30 ms. Both baseline arms had zero. Every accepted open took over 30 ms.
- Switching from graph to header streaming reduced median prefill CUDA intervals from 24.800 to 15.123 ms on fixed tasks and from 21.549 to 13.477 ms on held-out tasks. From decoder entry, header streaming reached its first token in 16.261 and 14.631 ms, first publication in 28.036 and 24.550 ms. From each version's submission, first publication took 29.221 and 25.314 ms; publication to dispatch took 0.444 and 0.412 ms. Each median uses decodes or requests with the corresponding event. Summing them would give a misleading task latency.
- Paired by task and round, header stream minus graph stream with 95% task-bootstrap intervals: first action −9.229 [−9.641, −8.003] and −7.993 [−8.743, −7.628] ms; whole task −8.284 [−12.807, −5.591] and −3.391 [−12.511, 7.096] ms. Median whole-task differences for the buffered arms were −11.034 and −10.292 ms. Restricting streaming to jointly completed trials gave −9.331 (109 pairs) and −4.450 (44 pairs) ms. Excluding all timed revision tasks gave −8.284 (104 pairs) and −4.450 (44 pairs) ms. The last two comparisons are sensitivity analyses.
- For replacements excluding stops, P50/P95 to new action with header streaming was 55.689/73.923 and 58.138/74.437 ms. Median paired differences from graph streaming were −0.331 and +13.765 ms; the second set has only two replacement tasks. First-action gains do not establish faster replacement handling.

**Visit order failures.** On fixed task 25, rounds 2–4 issued Mail at 27.1452–29.7034 ms. A replacement arrived at 30.5042–32.4446 ms. Visits were `DF` instead of `F`. All four rounds of held-out task 109 issued Search at 24.7661–28.3932 ms; replacement at 30.7358–31.4241 ms resulted in `AKDH` instead of `KDH`. All seven dispatch calls returned after replacement. The correct final window did not rescue any score. For the two streaming arms, publication sequences before replacement differed on 12/40 and 5/12 pairs, consumption and dispatch on just those 3 and 4 pairs. Across all arms there were zero old publications, consumptions or issues at or after replacement submission. Identical histories can have different future revisions. Future measurements should separate the model's proposal from authorization to change the page.

**Decode and publication audit.** The local tokenizer checked 580 + 228 decodes including warmups. When both generations completed, IDs matched on 115/115 fixed stream and 136/136 fixed buffer pairs; held-out counts were 40/44 and 48/52. Differences were all on the second version of task 109: `喜欢 | 邮件 | 下载` versus `喜欢|邮件|下载`, with identical parsed plans. The four comparisons separately track 29, 8, 12 and 4 pairs with at least one cancelled decode. `r02-c107-header_buffer` and `r03-c107-graph_buffer` finished `邮件|相机|日历|搜索|收藏` (`DFEAC`), published `DFEA`, consumed and opened D, then stopped. Decoder return, stop submission and language worker return were 100.7185/101.3998/101.656 and 108.8227/109.9439/110.073 ms. The old recordings cannot prove the reason for the missing tail. The audit pins the entire two original rows by digest as `gate_unobserved` and checks prefix, timing, actions and scores. Future `speed-*` runs declare `final_checks` in the manifest and record times and results of each cancellation check after generation. Missing checks fail validation. CPU injection tests cover this instrumentation; it was absent during these runs.

| Evidence | Per-trial data | Analysis |
|---|---|---|
| [Fixed 448](./paired/prefixfixed01.json) | [Raw](./paired/prefixfixed01.jsonl.gz) · [early dispatch](./paired/prefixfixed01-replacement.json) · [versions](./paired/prefixfixed01-revisions.json) | [Decisions](./paired/prefixfixed01-decisions.json) · [opens](./paired/prefixfixed01-opens.json) · [frame age](./paired/prefixfixed01-profile.json) · [pressure](./paired/prefixfixed01-pressure.json) |
| [Held out 192](./paired/prefixheldout01.json) | [Raw](./paired/prefixheldout01.jsonl.gz) · [early dispatch](./paired/prefixheldout01-replacement.json) · [versions](./paired/prefixheldout01-revisions.json) | [Decisions](./paired/prefixheldout01-decisions.json) · [opens](./paired/prefixheldout01-opens.json) · [frame age](./paired/prefixheldout01-profile.json) · [pressure](./paired/prefixheldout01-pressure.json) |
| [Check instrumentation smoke 16](./paired/prefix02.json) | [Raw](./paired/prefix02.jsonl.gz) · [early dispatch](./paired/prefix02-replacement.json) · [versions](./paired/prefix02-revisions.json) | [Decisions](./paired/prefix02-decisions.json) · [opens](./paired/prefix02-opens.json) · [frame age](./paired/prefix02-profile.json) · [pressure](./paired/prefix02-pressure.json) |

**Live check evidence in `prefix02`.** Repeating the four representative cases after integrating `75c6ea2` yielded 4/4 final and 2/4 strict per arm, retaining faults on 8 and 22. Including four warmups, 28 real decodes recorded 60 post-generation checks. On case 25, all four first versions were cancelled during decode and blocked by the first subsequent check. Only F opened. The other 56 checks passed; no completed generation published a partial tail. Tokenizer, raw replies and check chronology all verified. This smoke test cannot explain the two historical partial tails or rule out the formal batch's early-visit failures.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m openskydive.paired.archive --verify prefix01 prefix02 prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.archive --browser prefix01 prefix02 prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.decisions prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.decisions --revisions prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.replacement prefixfixed01 prefixheldout01
& $py -B -m openskydive.paired.opens prefixfixed01 prefixheldout01
# An idle GPU is required below. For full runs use speed-header-fixed or speed-header-heldout.
& $py -B -m openskydive.paired.run myprefix --suite speed-header-pilot
& $py -B -m openskydive.paired.archive myprefix
& $py -B -m openskydive.fastdecode.archive --browser myprefix
& $py -B -m openskydive.fastdecode.replacement myprefix
& $py -B -m openskydive.paired.replay myprefix
```

## Implementation and evidence

RTX 5090, driver 621.47, Torch 2.12.1+cu132, Transformers 5.27.1, PyTorch fallbacks for convolution and gated delta attention. Static width 192, up to 32 new tokens, batch one, left padding, unpadded positions, causal masking of padding and future KV, private cache reset on every prefill. Concurrent use of one instance is rejected. Cancellation, parsing, actions and verification stay outside the graphs. Original CUDA events span the language tower to the output head. Graph events include argmax and cache management. Intervals can include host submission gaps. `graph02` load 10.459 s, cold generation 1.970 s, graph warmup 511.515 ms, capture and first replay 92.753 and 43.126 ms. All browser arms shared frozen weights and resident graphs in one process. Memory figures do not compare standalone processes.

| Experiment | Summary · raw records | Additional checks |
|---|---|---|
| Language smoke / full | [20](./paired/graph01.json) · [raw](./paired/graph01.jsonl.gz) / [328](./paired/graph02.json) · [raw](./paired/graph02.jsonl.gz) | Four warmups, five controlled cancellations and one recovery per run |
| Fixed prompt smoke / full | [20](./paired/header01.json) · [raw](./paired/header01.jsonl.gz) / [328](./paired/header02.json) · [raw](./paired/header02.jsonl.gz) | Same interruptions and recovery plus per-shape setup cost |
| Browser smoke | [16](./paired/speed01.json) · [raw](./paired/speed01.jsonl.gz) | [Opens](./paired/speed01-opens.json) · [versions](./paired/speed01-decisions.json) |
| Fixed | [448](./paired/speedfixed01.json) · [raw](./paired/speedfixed01.jsonl.gz) | [Opens](./paired/speedfixed01-opens.json) · [versions](./paired/speedfixed01-decisions.json) · [age](./paired/speedfixed01-profile.json) · [pressure](./paired/speedfixed01-pressure.json) |
| Held out | [192](./paired/speedheldout01.json) · [raw](./paired/speedheldout01.jsonl.gz) | [Opens](./paired/speedheldout01-opens.json) · [versions](./paired/speedheldout01-decisions.json) · [age](./paired/speedheldout01-profile.json) · [pressure](./paired/speedheldout01-pressure.json) |

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m openskydive.fastdecode.archive --verify graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.replay graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.availability graph01 graph02 header01 header02
& $py -B -m openskydive.paired.archive --verify speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.fastdecode.decisions speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.fastdecode.decisions --revisions speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.paired.opens speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.paired.profile speedfixed01 speedheldout01
& $py -B -m openskydive.paired.sensitivity speedfixed01 speedheldout01
# Local tokenizer, CPU only
& $py -B -m openskydive.fastdecode.archive --verify --tokens graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.archive --browser speed01 speedfixed01 speedheldout01
# Local weights, an idle GPU, Edge and fresh IDs
& $py -B -m openskydive.fastdecode.probe mygraph --suite full
& $py -B -m openskydive.fastdecode.probe myheader --suite full --headers
& $py -B -m openskydive.fastdecode.archive mygraph myheader --tokens
& $py -B -m openskydive.paired.run myfixed --suite speed-fixed
& $py -B -m openskydive.paired.run myheld --suite speed-heldout
& $py -B -m openskydive.paired.archive myfixed myheld
& $py -B -m openskydive.paired.replay myfixed myheld --zip
```

Rebuild `artifacts/paired/<id>/tokens.html` from the portable archive to jump to differing IDs. Browser `index.html` and ZIP require local PNGs from the isolated page. The archives exclude model weights, native captures, personal paths and browser images. Admission requires 30 continuous seconds at ≤15% GPU use and ≥20 GiB free. Between resident trials the thresholds are 12 GiB and 85°C.
