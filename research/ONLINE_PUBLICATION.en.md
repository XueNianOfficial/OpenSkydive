# Online memory: checking visual publication at save receipt consumption

[简体中文](ONLINE_PUBLICATION.md) · English · [Preregistration](ONLINE_PUBLICATION_PROTOCOL.en.md) · [Original study](ONLINE_RECALL.en.md) · [Paired results](online/publication-study.json) · [Raw offline interventions](online/publication-perturbations.json)

**Each arm committed 8/8 authorized writes and passed 88/88 actual resume or switch queries.** On copies of successful receipts, the explicit contract blocked 80/80 constructed publication faults. The default consumer accepted 80/80. None of the five fault types was observed in live use. Neither arm completed open verification within 30 ms. The paired first-dispatch difference changed sign between the two orders, so the pooled difference cannot estimate the cost of checking publication.

## Scope and recordings

The protocol was frozen at `6f1f45f`, the adapter at `fb8d500`. Collection used `f608aa3f666eff00a1582a6e823fce3f5facf766` with identical runtime sources. All 120 Python files were checked byte for byte against Git before launch. Source inventory SHA-256: `a52a0c6efa5d52554f19b70358a34256875768a61d41f69c401210e733da466d`. Models, three schedules and six original source files matched preregistration. Five separate processes exited 0 in order on 2026-12-26, 11:24:39–11:26:08 UTC. Each retained launch and exit records and digests of four raw JSON files. No retries. Edge 159.0.4402.78, Python 3.12.13, Torch 2.12.1+cu132; single-threaded CPU inference with Torch CUDA uninitialized. Processor affinity was unchanged.

[Outer process receipts](online/publication-processes.json) collect the actual launch arguments, UTC bounds, exit codes and raw output digests retained at collection. SHA-256 `0dc1e7fc1f3ef34f94423d8d4d5d83d46348f175e74b9c895d636f7e88d7db1d`. The study verifier checks all five batches in order, actual options, each sample, each ticket and the shutdown mode. It serializes the compressed records using the original writer's rules to check the byte digests of 20 JSON files. The generic archive reader supports older formats and alone cannot exclude a wholesale downgrade or stripped inventory. Process receipts come from a trusted local recorder and provide no external authentication.

The original outer script wrote launch data before spawning each child. None of the five experienced a sampling API failure. After collection, we packaged this supervision pattern as `online.supervise` and added `placement.error.json` for future initialization errors. A synthetic API fault test preserves the stage, exception type and simulated exit code; an unavailable process status is `null`. These tests are separate from the original batches.

| Batch | Order | Layout | Sessions | Consumer | Shutdown | Evidence |
|---|---|---:|---|---|---|---|
| [memory08](online/memory08.json) | AB | 416329 | s028, s029 | A | Natural | [Records](online/memory08.jsonl.gz) |
| [memory09](online/memory09.json) | AB | 416329 | s028, s029 | B | Natural | [Records](online/memory09.jsonl.gz) |
| [memory10](online/memory10.json) | BA | 416330 | s031, s030 | B | Natural | [Records](online/memory10.jsonl.gz) |
| [memory11](online/memory11.json) | BA | 416330 | s031, s030 | A | Natural | [Records](online/memory11.jsonl.gz) |
| [memory12](online/memory12.json) | Probe | 416331 | s032, s033 | A | Reader in flight | [Records](online/memory12.jsonl.gz) |

Inputs were confined to the controlled headless Relay page. Instructions came from `COMMANDS`. The actual Reader, Effect, Receipt, learned gate and Delta used the original CPU weights. Only Delta issued page inputs. No Qwen, native client, system desktop or additional passive observer. Each session had 11 jobs, 22 queries and 57 memory events with a limit of 256. Results cover two bookmarks, this environment and the prescribed revision points.

Both arms recorded publication signals and shutdown and used `latest_only=False`. A passed `ONLINE_PUBLICATION` to `VerifiedMemory` and declared the format and both flags in live evidence with event-loop-owned lists. At admission and on candidate return the consumer checks the draft, each WAIT, terminal observation, sources and publication identity. B passed the default `None`, retaining version, one-use ticket, visual and content checks. Each delivery logged the actual mode. `producer_end` was absent at the start of 100/100 deliveries. Offline validation first removes shutdown evidence, then checks eligible observations against the final drained lifecycle. The final journal alone cannot rule out transient modifications subsequently reversed.

## Live page results

For the natural shutdown pairs, each arm passed 4/4 sessions and 44/44 jobs with zero incorrect commits or rejections. Each had 8 commits, 8 `not_accepted`, 24 `obsolete` and 4 saves blocked before dispatch. Revisions hit 28/28 intended points. All 40 duplicate, 36 prior-version and 4 in-flight duplicate attempts were rejected. Version and changed-view guards blocked 8 and 4 attempts. Each arm made 40 save attempts, 46 page changes and 88 opens. All 88 first proposals matched on original encoded image, command and exact logits across arms when paired by session, job and query position.

| Measure | A explicit | B default |
|---|---:|---:|
| Captures / Reader / cache | 1611 / 1061 / 273 | 1348 / 1058 / 214 |
| Publications / generation already behind at signal | 1334 / 639 | 1272 / 635 |
| Reads / stale cache sources blocked / WAIT | 422 / 55 / 60 | 423 / 57 / 61 |
| Same command and encoded image, different resume targets | 12 | 12 |

No publication with an older generation supplied a read. None of the 845 successful reads used a cache hit. Synthetic controls separately exercise publication of cached sources; live cache consumption remains untested in this batch.

### Fixed-trajectory ablations

Each arm replayed its own actual inputs and event order, with identical counts below. The 12 counterfactual pairs use the first resume of each job and require both sides correct. The dictionary uses the same write eligibility and foreground prediction. `terminal_only` admits by terminal verdict alone; `no_replacements` discards later replacements. Shadow policies are scored on proposals only.

| Policy | Correct / 88 | Both correct / 12 | Wait while paused / 116 |
|---|---:|---:|---:|
| frame | 0 | 0 | 116 |
| GRU | 47 | 2 | 116 |
| Transformer | 83 | 10 | 115 |
| hybrid | 72 | 6 | 116 |
| additive | 58 | 12 | 116 |
| Delta | 88 | 12 | 116 |
| terminal_only | 66 | 12 | 116 |
| no_replacements | 56 | 12 | 116 |
| dictionary | 88 | 12 | 116 |

For `memory11/s031`, the targets were `KLLKKLHLLHLHHLLHHLLGLG`. Transformer proposed `KLLKKLHLLHHHH-LHHLLGGG` and `terminal_only` proposed `KLLKKLHLLDLCCLLBJLLGLF`. The latter passed every matched resume pair but used incorrect bookmarks on other switches. The records retain all logits, failed proposals and actual page events.

### Timing and the 30 ms threshold

All times in ms, P50 / P95. The first proposal includes acquiring a fresh observation. The first dispatch can be a page change. First open is measured at dispatch and verification at the first accepted open. The clock starts at the original query, retaining revisions, external changes and rereads. Differences are medians of paired A minus B. Deadline cells are both, A only, B only and neither below 30 ms. Missing events miss the deadline and contribute no imputed duration. The first four rows use 44 jobs and the remaining rows 88 queries. Jobs without an eligible write do not require a commit.

| Stage | Both timed | A | B | Paired difference | 30 ms cells |
|---|---:|---:|---:|---:|---:|
| Receipt to consumption start | 40 | 0.241 / 1.112 | 0.166 / 0.667 | +0.05005 | 40 / 0 / 0 / 4 |
| Candidate computation | 12 | 0.703 / 1.403 | 0.617 / 1.029 | +0.10815 | 12 / 0 / 0 / 32 |
| Successful consumption start to return | 8 | 1.744 / 4.017 | 1.535 / 2.581 | +0.47175 | 8 / 0 / 0 / 36 |
| Receipt to successful commit | 8 | 2.093 / 4.216 | 1.648 / 2.764 | +0.66470 | 8 / 0 / 0 / 36 |
| Initial query source Reader | 88 | 25.787 / 28.254 | 10.598 / 26.886 | +14.85410 | 88 / 0 / 0 / 0 |
| Source capture to publication | 88 | 47.898 / 56.076 | 28.092 / 54.759 | +19.15190 | 21 / 13 / 43 / 11 |
| Query to first proposal | 88 | 54.685 / 83.969 | 34.469 / 68.160 | +18.78205 | 2 / 8 / 14 / 64 |
| Query to first dispatch | 88 | 55.739 / 152.518 | 35.866 / 79.163 | +18.80285 | 2 / 8 / 10 / 68 |
| Query to first open | 88 | 85.210 / 178.094 | 82.910 / 165.728 | +23.53485 | 0 / 4 / 5 / 79 |
| Query to accepted open | 88 | 160.452 / 283.511 | 137.736 / 254.120 | +56.57220 | 0 / 0 / 0 / 88 |

Total Reader calls differed, so forwards are not paired by ordinal. All uncached forwards took 25.849 / 28.382 in A with 1052/1061 below 30 ms, and 10.879 / 27.026 in B with 1058/1058. Uncached capture to publication took 45.772 / 62.207 and 28.841 / 56.017, with 360/1061 and 689/1058 below 30 ms. Of cumulative time to first dispatch, 89.098% and 87.929% elapsed before the first visual read. Median policy computation for the selected proposal was 0.572 and 0.409.

| Order | A first dispatch | B first dispatch | Paired dispatch difference | 30 ms cells | Paired receipt to commit difference |
|---|---:|---:|---:|---:|---:|
| AB | 60.784 / 155.176 | 33.632 / 69.695 | +25.88970 | 0 / 0 / 7 / 37 | +1.11285 |
| BA | 34.299 / 74.970 | 37.022 / 80.106 | −3.90135 | 2 / 8 / 3 / 31 | +0.30770 |

Each order has one layout, two sessions, 44 query pairs and 4 successful commit pairs. Across 8 paired commits, consumption start to worker start differed by +0.15590 and worker end to consumption return by +0.07590. Both include scheduling. Receipt commit precedes the next query, so the query latency difference cannot be assigned directly to this work. The [machine-readable results](online/publication-study.json) include all orders, sessions and individual commit breakdowns.

## Reader processor placement

Windows reported 16 logical processors each in `EfficiencyClass` 0 and 1. Samples bracket each forward. Matching endpoints cannot exclude a migration in between. The table pools both arms and groups first dispatches by the encoded source of the first read. These are descriptive observations.

| Endpoint classes | All forwards | Same / different processor | Forward P50 / P95 | Query to first dispatch P50 / P95 | Dispatch below 30 ms |
|---|---:|---:|---:|---:|---:|
| 0 → 0 | 766 | 119 / 647 | 26.748 / 28.729 | 59.719 / 158.563 | 0/64 |
| 0 → 1 | 140 | 0 / 140 | 11.272 / 16.708 | 36.302 / 45.623 | 0/9 |
| 1 → 0 | 29 | 0 / 29 | 13.556 / 19.124 | 41.980 / 45.796 | 0/2 |
| 1 → 1 | 1184 | 183 / 1001 | 10.661 / 13.341 | 32.354 / 69.787 | 22/101 |

All 534 forwards in `memory08` were 0 → 0, compared with 10/535 in `memory09`, 167/523 in `memory10` and 55/527 in `memory11`. Similar differences occurred within each arm: median forward times for 0 → 0 and 1 → 1 were 26.784 and 10.698 in A, 26.556 and 10.626 in B. Scheduling and layout vary between orders. This cannot establish causality or recover historical placement in `memory03`.

Retained tail cases: on query 5 of `memory11/s031`, frame 97 began capture 3.5199 ms before the query and finished 110.8578 ms after it. Encoding generation 26 was behind signal generation 27. The actual source was frame 98: capture started at +110.9116, publication at +172.4786 and first dispatch at +173.3519. On query 17 of `memory08/s029`, the first proposal arrived at +62.3898. An external focus and page change caused a block and another read before dispatch at +159.2730. Faster Reader execution alone cannot eliminate these delays.

## Separate probe and offline interventions

`memory12` had two sessions, 22 jobs, 44/44 actual navigation successes and 4 authorized commits. Its 513 Reader calls include two extra post-task forwards; 91 cache hits, 602 publications and 210 reads. Frames 305 of `s032` and 299 of `s033` finished their forwards at 5234.3802 and 4699.5292. Shutdown started at 5234.5614 and 4699.6725. Predictions completed at 5234.8634 and 4699.8979 and were discarded. Neither was published or read. Shutdown occurred outside candidate writes and content comparisons; the probe cannot estimate natural incidence.

Using copies of all 16 successful natural-shutdown writes, we reconstructed the original neural state before each commit. Six conditions per copy per arm used new consumers and tickets, the recorded clock and actual gate and Delta inference. The first four faults altered one terminal publication field each. The last changed the publication timestamp to prediction completion after worker computation but before return. The replacement passed standalone validation with unchanged scores. These offline trials issued no page inputs.

| Copy | A outcome | A commits | B commits |
|---|---|---:|---:|
| Unchanged | `committed` | 16/16 | 16/16 |
| Missing publication time | `publication_missing` | 0/16 | 16/16 |
| Closing | `publication_state` | 0/16 | 16/16 |
| Published 0.01 ms after read | `publication_time` | 0/16 | 16/16 |
| Signal generation incremented | `publication_state` | 0/16 | 16/16 |
| Different valid timestamp after candidate | `changed_publication` | 0/16 | 16/16 |

Of 192 consumptions, 128 computed a candidate. Every rejection preserved the original session, tick, hidden state and associative matrix. All 112 commits replaced the session and updated both tensors. All 192 duplicate deliveries were rejected. B retains its prior evidence requirements, which do not inspect these fields. The explicit contract detected additional faults in this controlled setting. The option remains available with the existing default unchanged.

## Reproduction

Deduplicating original images within each batch required 288 local Reader executions to recheck 2632 forward predictions, 575 Effect results, 80 Receipt comparisons, 550 commands, 30 candidates and 4590 shadow outputs. Locations and decisions matched exactly; floating comparisons used `rtol=atol=1e-5`. Intervention replay also checked the digest of every value. Five local ZIPs were extracted offline and exercised in a separate headless Edge instance: 110 jobs, 2087 events, 343 save evidence entries, 62 paired switches and 283 packaged PNGs. Weights, images and private launch records remain local.

```powershell
python -m openskydive.online.publication_study
python -m pytest -q tests/test_online_publication_study.py tests/test_online_publication.py tests/test_online_recall.py tests/test_recall_publication_contract.py tests/test_paired_bridge.py
# Local weights below; the final two commands also require original capture folders.
python -m openskydive.online.publication_study --weights
# Optionally add --local to check the original process receipts and 20 JSON files.
python -m openskydive.online.reproduce memory08 memory09 memory10 memory11 memory12
python -m openskydive.online.replay memory08 memory09 memory10 memory11 memory12
```

Public records support journal, publication order, intervention edit, recorded logit and statistics checks. Repeating neural state updates requires the original weights. Paired summary SHA-256 `714d2909db4d1e8654dc1bfa0ff62900331eda438b37fce83575f9d19b015f84`; interventions `2ab5477f5c3b612a2d53bb2c10435ba1086097b3806f994528da165c42615336`. Each compressed archive has a separate fixed digest. Use fresh IDs for future collection.
