# Online memory: paired check of explicit visual publication at consumption

[简体中文](ONLINE_PUBLICATION_PROTOCOL.md) · English · [Original experiment](ONLINE_RECALL.en.md) · [Consumer contract](recall/PUBLICATION_CONTRACT.md)

Frozen after `1a84001`, before the new batches. Does passing existing publication evidence to `VerifiedMemory.consume` preserve authorized writes and navigation while rejecting deliberately corrupted evidence? Separately sample the CPU class at the endpoints of Reader forwards to examine timing differences. Preserve `memory01`–`07`, default rejection criteria and production paths.

## Inputs and order

Use the real CPU Reader, Effect, Receipt, gate and Delta only in isolated headless Edge. Only Delta issues inputs. Explicit `COMMANDS`; no Qwen, system desktop, native client, CUDA or extra passive observer. Separate process per batch; one thread each for PyTorch, OMP and MKL. Keep normal system scheduling with no CPU pinning. Each offset uses the existing `online.run.order(1, offset)` order for two sessions with different backup targets. Each session retains the original 11 save conditions and 22 queries. A explicitly selects `ONLINE_PUBLICATION`; B retains the default `None`. Both use `latest_only=False` and record the existing publication and lifecycle evidence. Run each row once in order. Score the probe separately.

| ID | Offset | Seed | Sessions | Consumer | Shutdown |
|---|---:|---:|---|---|---|
| memory08 | 14 | 416329 | s028, s029 | A | Natural |
| memory09 | 14 | 416329 | s028, s029 | B | Natural |
| memory10 | 15 | 416330 | s031, s030 | B | Natural |
| memory11 | 15 | 416330 | s031, s030 | A | Natural |
| memory12 | 16 | 416331 | s032, s033 | A | Reader in flight |

SHA-256 throughout. Hash inventories as compact UTF-8 JSON with sorted keys and literal Chinese characters. Original `memory07` model metadata contains the training conditions and all weight digests. Reader and Effect share a checkpoint. Separately verify the adapter commit and actual sources before collection. No sample or weight selection based on scores.

| Item | Digest |
|---|---|
| `models` | `b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3` |
| `order` 14 | `5d21e54920fe07c3f41c46862d5403e2fb261ba6c81d9588620c00ba7326c423` |
| `order` 15 | `d45cc88337f190af5e6e18a5fbf02fbba7aee4273a0ed8796afaeac7acbd931d` |
| `order` 16 | `c61a29f4725289dc41f67f5c5d310f2497a0f9e2fd46b10cb8d32b5cd1c11815` |
| `recall/verified.py` | `a9ea38d7d4d3a19f9629501b77d507bee6ef5b4bc1750273c6c2297387480998` |
| `paired/publication.py` | `75da60da9c04f5b597d69222301f9664d331a5e4edfeda68d37200dc6d535ccd` |
| `duplex/streams.py` | `6a031ed5db712bb8c90f27e5a6aa154b381d09c0e6c42b994f0fea80934d17b2` |
| `paired/bridge.py` | `415fc3087ffb31b810efa41068f3bc7e5f26ce2eeb71c03d66eba51de2efd133` |
| `relay/environment.py` | `ff7c8cb181d5789af201533951904487632594eb610d5089d759e239555467bd` |
| `online/score.py` | `53b51b271edb48fbfab5ac41f941f510eaa20ab60479ab5f3b0ac58b896929b9` |

## Evidence and scoring

1. A passes the format, `publication=True` and `publication_lifecycle=True` explicitly from the manifest to the live journal. The draft, WAIT, terminal and original cached sources need timely, same-generation publications while open. The existing consumer rechecks on candidate return and discards superseded state. Keep live event lists. No `producer_end` before drain. Recheck the final lifecycle, original images and weights offline, including the consumer mode on each ticket. `memory12` uses the post-task barrier from `memory07`; a discarded result cannot be published or read.
2. Primary endpoints for each arm over 4 sessions, 44 jobs and 88 queries: authorized commits, incorrect commits, incorrect rejections, obsolete and duplicate tickets, revision placement, actual verified opens and whole sessions passed. Keep the original `job_result` including wrong content, omissions, extra visits and mistimed revisions. Other policies are fixed-trajectory replays only. Preserve raw inputs, predictions, receipts, candidates, policy logits, failures and local replays. List interruptions and missing evidence separately. No imputation, overwriting or silent reruns.
3. Report P50/P95 and counts below 30 ms for Reader, capture to publication, receipt to consumption, candidate computation, successful commits, query to first proposal, first dispatch, first open and acceptance. Match session, job and query position for median A minus B and paired counts below 30 ms. Difference estimates require both events and report their denominator. Keep all jobs or queries in attainment rates. Separate both orders; descriptive comparison only.
4. Both arms sample Windows `EfficiencyClass` immediately before and after the Reader forward using hooks. Retain only the two classes and whether the logical processor matched. Stratify by endpoint classes, observed migration, session and order. Matching endpoints cannot exclude a migration in between. No affinity intervention; no inference of historical `memory03` placement or timing causality. If the OS interface fails, preserve the failure and leave the class unknown.
5. Replay copies of actual paired-batch commits through A and B offline with original weights. Include unchanged controls, missing terminal publication time, a closing signal, publication after read, wrong signal generation and a changed valid publication timestamp after candidate computation. Pause the last case before the worker returns to test revalidation. Record dispositions and whether state changed. Score all constructed cases separately from page performance. They cannot establish occurrence of these faults in live runs.
