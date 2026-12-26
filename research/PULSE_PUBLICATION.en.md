# When does vision publish a brief icon swap?

[简体中文](PULSE_PUBLICATION.md) | English · [Preregistration](PULSE_PUBLICATION_PROTOCOL.en.md) · [Earlier probes](PAIRED.en.md) · [Raw trials](paired/pulse03.jsonl.gz) · [Original scoring](paired/pulse03.json) · [Publication and pairs](paired/pulse03-publication.json) · [Post hoc checks](paired/pulse03-followup.json)

**Priority vision published on time in 12 more of the 48 pairs at 40 ms and one fewer at 75 ms.** Each cell used 60 Reader calls. The largest reduction in waiting occurred in the shorter windows. In 46 of the 65 strict misses, the new target appeared in a capture that straddled acknowledgement. All subsequent eligible frames reused that earlier prediction. These remain misses. The only read per request preceded decoding. There were no downstream reads, actions or action checks during stimulation. The default schedule stays unchanged.

## Real models and scoring

`pulse03` ran on 2026-12-26 under `199223f`. The collector came from `2e8e90d`; the digest of its 99-file inventory is `5edaf53b466a3c485436e56dcf3bbbd2c0c46da529737d618be90f135838493f`. One RTX 5090, workload restricted by physical UUID, 649.99 seconds of samples through idle admission with the last 7 spanning 30.24 seconds. Driver 621.47, Torch 2.12.1+cu132, Transformers 5.27.1, Edge 159.0.4402.78. None of 177 formal board samples triggered resident pressure checks. Peak tensor allocation was 9000.46 MiB. The system desktop remained untouched.

Frozen Qwen3.5-4B and Relay Reader. The isolated headless page changed its activity strip, then alternated the Search and Home icons. Three layouts and two durations, each with paced→priority and priority→paced, 8 windows per request. All 192 windows of 24 formal requests fell entirely within decoding. The first goal was always A. Every raw output was `搜索 | 相机 | 云盘 | 主页 | 邮件 | 日历 | 下载 | 收藏` with 23 nonterminal tokens and 24 forwards per request, 576 forwards in total. Cold generation `相机|主页` and one complete warmup (87 captures, 10 encodes, 69 cache hits, 79 publications, 1 entry replacement, 1 read) were excluded.

`ack` is the host confirmation after `img.decode()` returns. `until` is sampled before the next change, or at the explicit final cutoff. Strict completion requires a matching new image acquired entirely within `[ack, until)`, a fresh encode, Search score ≥0.5, grid center within 16 pixels on each axis and timely completion. Strict publication also requires a post-assignment, post-signal `published_at + 1 ns < until`, matching source and generation, and an open producer. The crossing diagnostic permits captures that began before confirmation. `observed_ms` is the measurement cutoff before context exit. The exact closing time was unobserved. There is no physical display clock, independent completeness attestation or authenticated anonymous exchange.

Each row has 48 windows. Times in ms, P50/P95. Publication percentiles condition on a hit; counts below 30 ms retain all misses in the denominator. Exposure uses the original timestamps. The native summary also reports percentiles after rounding each duration to three decimals.

| Duration / schedule | Exposure | Strict complete | Strict published | Strict latency | <30 | Crossing allowed: complete / published | Crossing allowed: latency | <30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 paced | 40.580/40.807 | 25 | 25 | 33.086/38.139 | 9 | 29 / 29 | 33.086/38.087 | 11 |
| 40 priority | 40.484/40.729 | 37 | 37 | 24.587/33.299 | 30 | 48 / 48 | 22.106/33.019 | 41 |
| 75 paced | 75.484/75.786 | 33 | 33 | 22.382/30.395 | 31 | 48 / 48 | 20.731/29.287 | 46 |
| 75 priority | 75.497/76.095 | 32 | 32 | 23.943/33.572 | 25 | 48 / 48 | 21.933/31.719 | 41 |

Completion and publication selected the same frames in each window under each definition. Pairing fixes layout, nominal duration, round and window index. The sensitivity subset keeps original pairs with absolute exposure difference ≤1.5 ms. The final three columns are strict publications by layout, paced / priority. Windows share a decode and layout, so these counts are descriptive.

| Duration / set | Pairs | Both | Paced only | Priority only | Neither | Max absolute gap ms | 7650 | 7654 | 7658 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 all and matched | 48 | 22 | 3 | 15 | 8 | 1.2001 | 6 / 13 | 7 / 12 | 12 / 12 |
| 75 all | 48 | 25 | 8 | 7 | 8 | 1.8637 | 10 / 10 | 11 / 10 | 12 / 12 |
| 75 matched | 47 | 24 | 8 | 7 | 8 | 1.0770 | 10 / 10 | 10 / 9 | 12 / 12 |

The only excluded pair was window 3 of `p13-paced` / `p14-priority`. Both succeeded with exposures 75.2111 / 77.0748 ms. Allowing crossing captures yielded 29 both and 19 priority-only at 40 ms, and all both at 75 ms. Historical `pulse02` lacks publication timestamps and remains separate.

## Where time went

Six requests per cell. Acquisition covers every screenshot. Entry to encode includes pacing and possible frame replacement. The last three columns cover fresh encodes only. CUDA events measure intervals on individual streams and cannot establish concurrent kernel execution. Qwen times run from the generation call to first target release and to generation return.

| Duration / schedule | Captures / cache / published | Acquisition | Entry to encode | Reader host | Reader CUDA | Source start to publication |
|---|---:|---:|---:|---:|---:|---:|
| 40 paced | 463 / 375 / 435 | 16.164/21.662 | 13.021/34.107 | 2.685/4.040 | 1.743/2.730 | 25.974/37.229 |
| 40 priority | 473 / 407 / 467 | 16.506/21.190 | 0.278/1.772 | 2.190/3.460 | 1.433/2.482 | 19.924/23.850 |
| 75 paced | 486 / 420 / 480 | 15.981/21.217 | 0.374/0.653 | 2.207/3.262 | 1.336/2.406 | 19.166/23.841 |
| 75 priority | 483 / 417 / 477 | 16.763/21.686 | 0.285/1.640 | 2.288/3.716 | 1.447/2.528 | 19.959/26.072 |

| Duration / schedule | Fresh completion to publication | Qwen first goal | Qwen full | Qwen forward CUDA | Paced waits / frame replacements |
|---|---:|---:|---:|---:|---:|
| 40 paced | 0.027/0.049 | 132.478/142.947 | 1208.813/1357.471 | 48.498/62.476 | 41 / 18 |
| 40 priority | 0.026/0.053 | 134.787/156.627 | 1255.575/1363.003 | 50.320/67.961 | 1 / 0 |
| 75 paced | 0.025/0.043 | 140.279/153.223 | 1271.477/1311.352 | 50.797/69.754 | 0 / 0 |
| 75 priority | 0.025/0.047 | 131.574/140.061 | 1315.158/1394.390 | 51.848/76.801 | 0 / 0 |

Formal totals: 1905 captures, 240 actual encodes, 1619 cache hits, 1859 publications and 0 terminal unpublished results. All 24 initial reads returned the latest publication at the time. Generation stayed at 0. Each priority cell had 48 target-region, 6 watchdog and 6 ordinary encodes. Both Qwen first goal and full generation were below 30 ms in 0/24 requests. Fast visual publication alone cannot establish a completed decision.

## Misses and post hoc checks

Pacing at 40 ms produced 14 late predictions and 9 windows with eligible screenshots but no eligible encode. In 5 of the latter, eligible frames never returned predictions. In 4, they reused only a crossing source. The other three cells' 11, 15 and 16 strict misses all reused crossing sources. No window failed for lack of an eligible screenshot, incorrect localization or late publication after timely completion.

Example: window 5 of `p02-priority` spans `[525.3727, 565.8493)`. Frame 31 began at 522.4197, returned at 539.3480 and published at 541.6603. Frame 32 began at 539.3717, returned at 554.9904 and published a cached prediction at 556.0856, still sourced from 31. Identical pixels do not give the second publication strict credit. In the paired `p01-paced` window 5, pacing skipped eligible frame 34; entry 33 returned frame 35.

**Original pixels and weights.** All 9 distinct RGB digests verified. Both 56×56 templates agreed with all original labels. The largest winning per-channel mean absolute error was 3.047 and the smallest margin was 25.379. No inconclusive cases. A separate CPU forward with the same weights on each of the 9 images checked 250 actual CUDA predictions including warmup. CUDA outputs agreed for identical pixels. Across devices, all threshold decisions and Search cells agreed in 250/250 predictions. Entire cell arrays agreed in 218/250, complete score vectors in 0/250. Maximum absolute score difference was `9.5367431640625e-7`. Low-scoring index 13 on layout 7654, image `7b6995…`, changed cell from 281 to 158 in 32 comparisons. Both scores were below 0.00005. The discrepancies and original scores are retained.

**Hypothetical timing on fixed traces.** For the 46 known crossing-cache misses, assume constant additional work starting at the later of original publication and return of the next frame. Compare with the first capture that started after publication. This calculation checks only pixels, acquisition and available time. It uses retrospective knowledge of crossing frames. No additional encode ran, and the calculation omits contention and possible harm to other windows. These counts cannot be added to measured hits.

| Assumed ms | Next frame: timely / also <30 | New capture after publication: timely / also <30 |
|---:|---:|---:|
| 0 | 46 / 21 | 32 / 0 |
| 2 | 46 / 8 | 32 / 0 |
| 4 | 45 / 2 | 31 / 0 |
| 6 | 45 / 2 | 31 / 0 |
| 8 | 40 / 0 | 31 / 0 |
| 12 | 34 / 0 | 31 / 0 |

The next capture was in flight at 43 publications. At an assumed cost of just 4 ms, only 2 would also meet the 30 ms target. Future comparisons will separate independent observation, actual downstream reads and bounded re-encoding. An online trigger can use only pixels and model information, with no access to stimulus boundaries.

## Verification and replay

```powershell
python -B -m pytest -q tests/test_transient_study.py tests/test_paired_publication_audit.py
python -B -m openskydive.paired.archive --verify pulse01 pulse02 pulse03
python -B -m openskydive.transient.report pulse03
python -B -m openskydive.transient.followup
```

Raw SHA-256 `94176e5028b1d3eccbc260552c6cdc100ee7df0e657beb22994afb0875fc7fdf`. Public checks use stored pixel residuals and CPU outputs. On the collection machine add `--local` to check the exit receipt, 28 original JSON files, weights and PNGs. `followup --local` also runs CPU Reader. Use `python -B -m openskydive.paired.replay pulse03 --zip` only if the ZIP does not exist. Open `artifacts/paired/pulse03/index.html` and switch paired trials at the same window index. Inspect individual frames, original sources, signals and cache hits. PNGs, ZIP, device identifiers and process logs remain local.
