# Online memory: restricting the worker during Reader inference

[简体中文](ONLINE_READER.md) · English · [Preregistration](ONLINE_READER_PROTOCOL.en.md) · [Original loop](ONLINE_RECALL.en.md) · [Paired results](online/reader-study.json) · [Process receipts and digests](online/reader-processes.json)

Follow-up: [792 query-to-verification paths and three-arm replay](CAPTURE_VERIFICATION.en.md) · [Historical frame sources](CAPTURE_HISTORY.en.md)

**Restricting Reader to Windows class 1 raised correct navigations with a first dispatch under 30 ms from 41/264 to 49/264.** The paired median dispatch difference was negative on all six layouts and −2.87935 ms pooled. Incorrect visits, incorrect memory commits and stale admissions did not increase. H meets the preregistered criterion for priority in a follow-up experiment. It remains optional. The default schedule is unchanged.

The improvement has limits. Only H met the deadline in 39 pairs and only the system scheduler A did in 31. Of H's 49 hits, 17 began with a page turn; only 32 issued an open within 30 ms. All 792 navigations succeeded across the three arms. **Verified opens under 30 ms: 0/792.**

## Live experiment and evidence

Preregistration `4b07d36ea4dd820a173b10ef6459a994bde44cd6`; collector `3fe78a8bb0caa1845afc64718d240a51bd3cc96a`, identical tree to adapter `1e4c6b6`. Between 11:53:29 and 11:58:49 UTC on 2026-12-26, 18 individually supervised processes ran sequentially and exited 0. No retries or exclusions. Each batch contained 2 sessions, 22 jobs and 44 queries. Each layout used one permutation of the three arms, with each arm appearing twice in each position overall. The linked records contain frame provenance, actual logits, proposals, page inputs, verification, receipts and failed shadow predictions.

| Layout | Sessions | Order | A | H | L |
|---:|---|---|---|---|---|
| 416332 | s035, s034 | AHL | [01](online/rclass01.jsonl.gz) | [02](online/rclass02.jsonl.gz) | [03](online/rclass03.jsonl.gz) |
| 416333 | s036, s037 | HLA | [06](online/rclass06.jsonl.gz) | [04](online/rclass04.jsonl.gz) | [05](online/rclass05.jsonl.gz) |
| 416334 | s039, s038 | LAH | [08](online/rclass08.jsonl.gz) | [09](online/rclass09.jsonl.gz) | [07](online/rclass07.jsonl.gz) |
| 416335 | s040, s041 | LHA | [12](online/rclass12.jsonl.gz) | [11](online/rclass11.jsonl.gz) | [10](online/rclass10.jsonl.gz) |
| 416336 | s043, s042 | HAL | [14](online/rclass14.jsonl.gz) | [13](online/rclass13.jsonl.gz) | [15](online/rclass15.jsonl.gz) |
| 416337 | s044, s045 | ALH | [16](online/rclass16.jsonl.gz) | [18](online/rclass18.jsonl.gz) | [17](online/rclass17.jsonl.gz) |

Windows, i9-14900KF, Edge 159.0.4402.78, Python 3.12.13, Torch 2.12.1+cu132, single-threaded PyTorch, OMP and MKL. CUDA was hidden and Torch did not initialize it. Only Delta issued inputs to the owned headless Relay page. All arms used `COMMANDS`, continuous vision, original CPU weights, `latest_only=False` and explicit `ONLINE_PUBLICATION`. Cold starts, 11 conditions, revisions and natural shutdown were included. No Qwen, native client or real desktop. Each session covered 57 memory events and two bookmarks. This gives no evidence of open-world or cross-restart retention.

Only the calling worker's allowed set during `reader(x)` in `observe` varied. A performed the same readbacks and timing without setting a mask. H and L restricted execution to the 16 logical processors in class 1 and 0 respectively. Resize, pooling, other models, the event loop and the browser kept their original scheduling. A separate worker preflight exercised restoration on normal return and a synthetic exception without opening a page. For all 8829 live forwards we checked the original full set, the applied set, the set on return and restoration. Endpoint samples cannot establish residency between samples.

| Schedule and endpoints | Forwards | Same logical processor / different | Forward P50 / P95, ms | Initial query sources | First dispatch <30 ms |
|---|---:|---:|---:|---:|---:|
| A 0→0 | 727 | 105 / 622 | 26.811 / 28.512 | 68 | 0 |
| A 0→1 | 227 | 0 / 227 | 10.980 / 15.646 | 20 | 6 |
| A 1→0 | 50 | 0 / 50 | 11.829 / 15.598 | 4 | 0 |
| A 1→1 | 1968 | 310 / 1658 | 10.693 / 12.830 | 172 | 35 |
| H 1→1 | 3026 | 590 / 2436 | 10.639 / 12.310 | 264 | 49 |
| L 0→0 | 2831 | 589 / 2242 | 26.282 / 28.045 | 264 | 0 |

## Paired results

Timing starts at the initial query. Pairing uses session, job and query position. A page turn can count as the first dispatch. Correctness requires the original `job_result.navigation` checks on visits, final window, page application and action verification. Cells are both / H only / control only / neither meeting the joint criterion. Differences are medians of individual H minus control durations in ms. Both sides recorded a dispatch in all 44 pairs per layout, 264 pooled.

| Layout | Hits A / H / L | H−A cells | H−A difference | H−L cells | H−L difference |
|---:|---:|---:|---:|---:|---:|
| 416332 | 11 / 12 / 0 | 3 / 9 / 8 / 24 | −1.88720 | 0 / 12 / 0 / 32 | −29.29385 |
| 416333 | 9 / 9 / 0 | 1 / 8 / 8 / 27 | −0.21765 | 0 / 9 / 0 / 35 | −26.84815 |
| 416334 | 9 / 9 / 0 | 2 / 7 / 7 / 28 | −0.34025 | 0 / 9 / 0 / 35 | −25.26800 |
| 416335 | 7 / 11 / 0 | 2 / 9 / 5 / 28 | −0.36930 | 0 / 11 / 0 / 33 | −23.25800 |
| 416336 | 5 / 7 / 0 | 2 / 5 / 3 / 34 | −18.52720 | 0 / 7 / 0 / 37 | −25.20790 |
| 416337 | 0 / 1 / 0 | 0 / 1 / 0 / 43 | −21.46380 | 0 / 1 / 0 / 43 | −23.68075 |
| Pooled | 41 / 49 / 0 | 10 / 39 / 31 / 184 | −2.87935 | 0 / 49 / 0 / 215 | −25.29980 |

On the first four layouts the absolute H−A difference was below 2 ms. In the last two, A's initial sources in `s042`, `s044` and `s045` each showed 0→0 on all 22 queries. Despite a 21.46380 ms paired gain on the final layout, H met the deadline only 1/44 times there. Each layout ran one permutation, scheduling varied over time and queries shared sessions. These descriptive results cannot establish effects on other machines or explain scheduling in older records.

### Timing

Cells give P50 / P95 in ms and counts under 30 ms in parentheses. Query rows have 264 pairs. The receipt-to-commit event occurred on both sides in 24 of 132 jobs. Missing events miss the deadline and receive no imputed duration. Asynchronous forward and non-cache publication counts vary by arm. Only the encoding actually used for the initial query supplies a paired source duration.

| Stage | A | H | L | H−A | H−L |
|---|---:|---:|---:|---:|---:|
| Receipt to successful commit | 1.895 / 4.489 (24) | 1.992 / 4.815 (24) | 1.876 / 4.367 (24) | −0.00150 | +0.05795 |
| Initial source Reader | 10.767 / 27.287 (263) | 10.459 / 11.447 (264) | 26.187 / 27.485 (264) | −0.37555 | −15.65725 |
| Its capture to publication | 28.361 / 55.531 (183) | 27.625 / 30.406 (241) | 52.316 / 55.438 (0) | −1.73425 | −24.45020 |
| Query to first proposal | 34.924 / 67.493 (54) | 32.155 / 42.355 (60) | 56.317 / 82.165 (0) | −2.79225 | −24.59880 |
| Query to first dispatch | 35.986 / 82.461 (41) | 33.401 / 73.662 (49) | 56.795 / 136.234 (0) | −2.87935 | −25.29980 |
| Query to first open dispatch | 55.569 / 165.122 (26) | 36.911 / 108.878 (32) | 66.607 / 168.654 (0) | −4.36545 | −32.58405 |
| Query to accepted open | 130.078 / 262.422 (0) | 105.531 / 177.340 (0) | 162.131 / 268.123 (0) | −6.38445 | −63.36985 |

| Asynchronous events | A (2972) | H (3026) | L (2831) |
|---|---:|---:|---:|
| Prepare, apply and check | 0.020 / 0.049 (2972) | 0.026 / 0.189 (3026) | 0.037 / 0.154 (2831) |
| Reader forward | 11.006 / 27.550 (2968) | 10.639 / 12.310 (3026) | 26.282 / 28.045 (2824) |
| Return, restore and check | 0.013 / 0.021 (2972) | 0.019 / 0.039 (3026) | 0.028 / 0.048 (2831) |
| Entire worker scope | 11.088 / 27.652 (2967) | 10.738 / 12.568 (3026) | 26.433 / 28.265 (2822) |
| Capture to non-cache publication | 29.150 / 58.653 (1816) | 28.208 / 32.392 (2450) | 51.098 / 61.709 (0) |

### Where the time went before first dispatch

The share of cumulative dispatch time spent before the first read was 88.3587% for A, 88.2950% for H and 89.0959% for L. Each interval below has its own P50 / P95 in ms. Quantiles do not add. The final interval includes injected revisions, view changes and rereads. See `arms.*.decisions.stages` for all 14 intervals including the gaps around the hooks.

| Interval | A | H | L |
|---|---:|---:|---:|
| Query to source capture start | 5.323 / 16.230 | 4.679 / 14.669 | 5.762 / 32.139 |
| Source screenshot | 16.697 / 18.606 | 16.162 / 18.782 | 16.661 / 18.831 |
| Capture end to prediction start | 0.154 / 9.352 | 0.140 / 0.259 | 8.551 / 13.362 |
| Worker entry and resize | 0.218 / 0.385 | 0.202 / 0.310 | 0.220 / 0.392 |
| Pooling and event loop resumption | 0.250 / 0.406 | 0.244 / 0.367 | 0.307 / 0.473 |
| Prediction end to publication | 0.026 / 0.039 | 0.027 / 0.040 | 0.029 / 0.041 |
| Publication to read | 0.026 / 0.055 | 0.026 / 0.047 | 0.028 / 0.069 |
| Read to first proposal | 0.405 / 0.715 | 0.399 / 0.690 | 0.462 / 0.707 |
| First proposal to first dispatch | 0.045 / 44.199 | 0.044 / 36.157 | 0.054 / 78.178 |

| First dispatch subset | A | H | L |
|---|---:|---:|---:|
| Page first, 82 | 36.130 / 84.426 (15) | 32.130 / 75.453 (17) | 59.989 / 140.711 (0) |
| Direct open, 182 | 35.986 / 80.496 (26) | 34.110 / 70.314 (32) | 56.224 / 136.095 (0) |
| No reread, 240 | 35.282 / 67.539 (41) | 32.433 / 41.909 (49) | 56.145 / 82.373 (0) |
| Reread, 24 | 76.090 / 157.169 (0) | 74.468 / 102.914 (0) | 138.637 / 160.690 (0) |

**Post hoc:** from the same query start, H completed the source screenshot, prediction, publication, first read, first proposal and first dispatch under 30 ms in 249, 83, 82, 82, 60 and 49 cases respectively. Starting at source capture gives 241 timely publications and omits the wait for an eligible frame. A follow-up on H should measure actual savings from shortening screenshot waits or inference while retaining source boundaries and reread guards.

For query 15 in `rclass18/s044`, frame 212 started at +1.2181 ms, published at +29.2636 and was read at +29.3055. Delta proposed A at +29.8988. An injected focus and page change blocked the first attempt at +58.4101. A reread preceded the open at +107.8208, H's slowest first dispatch. The same query took +157.1832 and +157.6480 ms in A and L. Counting the earlier proposal as an authorized input would hide the delay.

## Memory, vision and ablations

Each arm passed 12/12 sessions and 132/132 jobs, with all 84/84 planned revision points reached. All 24/24 eligible writes committed with zero incorrect commits or rejections. Other outcomes included 24 `not_accepted`, 72 `obsolete` and 12 blocked before a save. All 120 duplicate, 108 prior and 12 in-flight duplicate tickets were rejected. Stale versions and changed views blocked 24 and 12 dispatches respectively. Each arm attempted 120 saves, turned 82 pages and issued 264 opens.

| Records | A | H | L |
|---|---:|---:|---:|
| Captures / Reader / cache | 4010 / 2972 / 708 | 3645 / 3026 / 606 | 5336 / 2831 / 949 |
| Published / older generation at signal | 3680 / 1755 | 3632 / 1794 | 3780 / 1627 |
| Reads / old cache sources blocked / WAIT | 1216 / 173 / 186 | 1221 / 171 / 191 | 1204 / 156 / 174 |
| Shutdown discards / cached reads / stale reads | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

In all 264 initial query pairs for each comparison, H−A and H−L, source RGB digests, command events, Reader scores and cells, raw Delta logits, first proposals, final selections and visits were identical. None of the 360 live deliveries began with a populated `producer_end`. The table replays each arm's own trajectory offline, with the same counts in all three arms. Only the first resumption per job can supply a same-image, same-command pair with different targets. The dictionary uses the same write eligibility; `terminal_only` uses the terminal verdict alone, and `no_replacements` omits subsequent replacements.

| Policy | Correct / 264 | Whole sessions / 12 | Both correct / 29 | Wait while paused / 348 |
|---|---:|---:|---:|---:|
| frame | 5 | 0 | 0 | 348 |
| GRU | 133 | 0 | 5 | 348 |
| Transformer | 243 | 3 | 21 | 347 |
| hybrid | 260 | 8 | 29 | 348 |
| additive | 178 | 0 | 29 | 348 |
| Delta | 264 | 12 | 29 | 348 |
| terminal_only | 168 | 0 | 29 | 348 |
| no_replacements | 168 | 0 | 29 | 348 |
| dictionary | 264 | 12 | 29 | 348 |

For `rclass18/s044` both the target and Delta read `GCCGAGAGGAAGAGAGGAGAKG`; hybrid gave `GCCGAGAGGAAGAEAGGAGAKG` and `terminal_only` gave `GJKGAGIGGIIGIGFGGLGLKG`. Even perfect paired-image performance can conceal wrong bookmarks on later switches. The dictionary also scored perfectly, so this experiment cannot establish a neural memory advantage.

## Reproduction and replay

Before collection 172 Python sources were compared byte for byte against Git, inventory SHA-256 `3f71ad856f21273d5571f434c66ccf089482eeaab5813660ad12494a0996d037`. All 11 frozen sources, weights and schedules matched preregistration. Each process reported the same 46 imported sources. Review covered launch, exit, CPU configuration, individual restorations, evidence and 72 raw JSON byte digests. A separate pass using original decimal timestamps and page events reproduced all 98 paired median differences and 14 contingency tables. Receipts come from a trusted local recorder with no external attestation.

Post-collection review found that the generic reader could accept an A declaration and synthetic forward intervals appended to old `memory08` data. A regression test and import checks now require one session pair, a source inventory including the adapter and recorded imports within that inventory for any declared schedule. Legacy records remain readable. The dedicated `reader_study` verifier additionally pins the complete inventory, imports, environment, process and archive digests for this particular series. The counterexample did not alter live records.

CPU replay deduplicated RGB within each batch, using 984 Reader forwards to check 8829 non-cache predictions, 1913 Effect calls, 288 Receipt calls, 1980 commands, 108 candidates (72 committed, 36 discarded) and 16524 shadow outputs. Floating-point tolerance was `rtol=atol=1e-5`, with exact cells and choices. All 18 ZIP files passed extraction and byte checks. Offline headless Edge exercised 396 jobs, 7199 events, 1235 save evidence stages, 360 deliveries, 174 paired switches and 975 packaged PNGs at widths of 1280, 930, 390 and 320 pixels. Replays include images used by reads. Full capture data, private receipts, weights and ZIP files remain local.

```powershell
python -m openskydive.online.reader_study
python -m pytest -q tests/test_online_reader_study.py tests/test_online_affinity.py tests/test_online_publication_study.py
# The checks below require full Git history, original local records and weights.
python -m openskydive.online.reader_study --git --local --weights
$ids = 1..18 | ForEach-Object { 'rclass{0:00}' -f $_ }
python -m openskydive.online.reproduce @ids
python -m openskydive.online.replay @ids
```

The public verifier pins SHA-256 `04591728229a7c3f754de22a8b9835d8240cd61db4f78d63378ed43dcbed072d` for process receipts and `a81266d912c15b9498b8d3e58cadc924d650a52cdd10295a7f89ba54a8ef6a65` for the study. `--collect` is exclusive live collection and is never needed for reproduction.
