# V-Mem · Fixed bucket starts beat this learned retention rule

[中文](REVISION_MEMORY_TRAIN_VMEM.md) · [Preregistration and exact definitions](REVISION_MEMORY_TRAIN_VMEM_PLAN.md) · [Aggregate results](revision_evidence/vmem/results.json) · [Lock](revision_evidence/vmem/lock.json) · [Timing](revision_evidence/vmem/timing.json)

**Dedicated space for earlier history helped when query time was unknown.** Of 748 primary queries, the latest four frames returned 115 hits. A regression model returned 402, beating the preregistered deduplication baseline by 18 but trailing a fixed bucket-start rule by 49 at the same storage budget. Of those 49, a net 44 came from sources 16–23 samples old. Keep the simple periodic comparator in future studies.

## Scope

Source images are processed [Markov AI computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) training frames under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We convert them to gray, split them into blocks and synthesize patch queries. Only anonymous aggregates are included. The 114 recordings form 78 existing similarity components, including a large one of size 37. The two 57-recording folds keep components intact. Each model trains on one fold and scores the opposite fold. Earlier exploratory studies already used these recordings. This is cross-fitting within a known training collection. Semantic understanding and performance on new users remain untested.

Every requested row had to belong to the pinned training manifest and match its stored hash. We skipped the old first, middle and last 24-frame windows and started each of the two intervening streams empty. A total of 48,611 sampled screens passed through online storage, which could not see queries or stopping times. At 456 arrivals there were 2,736 opportunities, six per arrival. Insufficient texture left 273 empty, with 90, 89 and 94 in the early, middle and recent strata. Each of the remaining 2,463 patches has a plain and a distorted version.

The primary set contains 748 distorted queries clearly absent from the current screen and spatially unambiguous in the visible 24-sample history. Each source patch is 32×32, downsampled to 28×28 and restored with a grayscale adjustment of 0.94 times intensity plus 7. A hit requires both coordinates within four pixels and the returned historical patch within RMSE 6 of the plain original. Coverage allows equivalent prior evidence. Source exclusion removes every block from the source time after selection, with no replacement.

## Results

Each of eight blocks has four slots, including the newest image. Total bounded storage is 344,320 bytes. Except for recent, the bounded methods retain up to three historical representatives per block in eight-sample buckets. Count takes the first, change rewards entry differences, depart rewards disappearing texture, dedup adds novelty, and learned uses a 45-term ridge regression from the opposite fold. Full stores 24 frames with six times the capacity. The first four counts below are out of 748. Recording and component columns give equally weighted hit rates. Search is mean blocks searched per query. Write cost is local single-thread mean wall time per screen excluding retrieval.

| Policy | Source kept | Coverage | Hits | Source excluded | Recording | Component | Search | Write ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| recent | 57 | 118 | 115 | 80 | 15.62% | 16.55% | 32.00 | 0.030 |
| count | 94 | 454 | **451** | **381** | 63.52% | 65.07% | 31.01 | 0.236 |
| change | 73 | 337 | 333 | 270 | 49.09% | 50.28% | 31.85 | 0.220 |
| dedup | 117 | 391 | 384 | 294 | 56.40% | 56.96% | 31.94 | 1.037 |
| depart | 120 | 394 | 388 | 294 | 57.65% | 57.64% | 31.93 | 0.559 |
| learned | 102 | 405 | 402 | 325 | 59.16% | 60.65% | 31.79 | 1.142 |
| full | 748 | 748 | 732 | 532 | 97.27% | 97.74% | 192.00 | 0.030 |

- The primary learned-minus-dedup differences were +2.41, +2.76 and +3.69 percentage points with equal query, recording and component weights respectively. Six recordings and three components had no primary queries. The remaining 108 recordings had 35 wins, 47 ties and 26 losses. The 75 components had 26 wins, 33 ties and 16 losses. Fold A component-equal rates were 63.67% versus 65.25%, while fold B showed 59.56% versus 53.95%. The sign varied across folds.
- In count, learned and dedup order, hits for the large component were 157, 141 and 136 out of 271. Excluding that component gave 294, 261 and 248 out of 477. The earliest stratum returned 201, 157 and 153 of 322, the middle 163, 154 and 140 of 263, and the most recent 87, 91 and 91 of 163. Count versus learned by application was 135 versus 121 of 202 for Excel, 144 versus 127 of 270 for VS Code and 172 versus 154 of 276 for Blender.
- Across all 2,463 distorted patches, count, learned and dedup hit 1,852, 1,799 and 1,768. On the plain counterparts of the primary set they hit 453, 405 and 390 respectively. Full benefits from exact self-matches in its plain 748/748 score.
- A bounded policy has 14,592 potential slots across 456 snapshots. Count, learned and dedup left 416, 119 and 24 unfilled. Exact redundant copies in occupied slots totaled 369, 475 and 973. Looking only at exact source retention conceals much of count's equivalent evidence.

## Reproduction

Both folds took 508.50 seconds combined on one CPU thread. Training A includes 21 components and training B includes 57. Each used 342 buckets and 21,888 candidates. The resulting coefficient vectors had Euclidean norms 0.575564 and 0.478829. The SHA-256 digests in little-endian float64 column order are `c10add9a5f53e7f0ed191c65a1356e5fc9b57383ceafd86f4ad03bd1cbb0eca3` and `1c43d8732bb3700af8bddab0a64f45ccbea6e01e06ffe49a354f5aa06ed0f92f`. Neither coefficient values nor images were retained. The digest of results.json is `5e2ee7a6ed37658298eb87f03fde48285673f4a2a525dcd7c4be82c3b5510bd4`.

The standard-library command checks anonymous tables, denominators and the lock without a dataset.

```shell
python -m openskydive.revision_memory.memory_video_check research/revision_evidence/vmem
```

Offline retraining requires the existing authorized cache, the desktop optional dependencies and a fresh output directory. The commands never download data. Point `PUBLIC_RGB_CACHE` to the approved cache if it is outside this checkout.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$cache = $env:PUBLIC_RGB_CACHE
if (-not $cache) { $cache = Join-Path $PWD 'artifacts/stream-public-20261228' }
$out = 'artifacts/memory/vmem-retrain'
python -m pytest -q tests/test_revision_memory_video.py
python -m openskydive.revision_memory.memory_video_run --root $cache --output $out --lock-only
python -m openskydive.revision_memory.memory_video_run --root $cache --output $out --run
python -m openskydive.revision_memory.memory_video_check $out
```
