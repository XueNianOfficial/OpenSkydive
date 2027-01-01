# Research status and available releases

[简体中文](STATUS.md) · [Home](../README.en.md) · [Metrics](../EVALUATION.en.md) · [Research index](../research/README.md)

As of 2027-01-01, choose the Windows client for real input, a fixed replay for a complete example, or this repository to study next-action prediction. These paths have different policies, inputs and permissions.

## Windows client

[OpenSkydiveNative v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) ships source and an unsigned Windows x64 archive. Its SHA-256 is `15db86d5ac8b80d6135121862e52590a3a94b75db28a6802e8c248492c64333f`. This update concerns the research repository only.

- The client supports capture, pointer motion, drags, key and button down/up and text entry. Input checks used an isolated desktop. Review each input even with a [local vision service](https://github.com/XueNianOfficial/OpenSkydiveNative/blob/main/README.en.md#local-vision-service).
- AI draws on a transparent click-through board. The next board request includes visible marks and an editable description. Hide removes pixels from the composite. Clear removes both. Check both inputs through show, hide and clear.
- **Known risk.** A local diagnostic reused four backgrounds. When only the overlay had the requested name and the question asked for a button, 15/16 answers selected incorrectly. No answer went to the executor. This exposes confusion between annotations and controls. It cannot estimate a real misclick rate.

## Evidence in the repository

| Line of work | Evidence | Limit |
| --- | --- | --- |
| [Timing a revision](../research/TEMPO.en.md) / [Replay](../research/TEMPO_REPLAY.md) | In the paired comparison, learned movement utility minus waiting three ticks was −0.00322 [−0.00603, −0.00044]. The 144 BF16 Qwen requests took 133.27 ms at P95 from text receipt to host output, and 150.16 ms to foreground adoption. | Simulated control. The 32 parallel branches shared a response. All 144 request records passed integrity checks. Startup and process exit are unknown. |
| [Clarification and object identity](../research/REFER.en.md) / [Evaluation](../research/REFER_EVAL.en.md) | The first response identified only 19 of 48 requests that needed clarification. The correct reply was available in 40 of those 48 cases. With learned localization, 102/480 resolvable branches finished successfully. | Replies were scripted. In 8,160 branches where a question was asked but the reply was invalid or missing, none gained authorization through that reply. |
| [Stored visual evidence](../research/REFER_VISION.en.md) / [Public backgrounds](../research/REFER_TRANSFER.en.md) | On development swaps, old coordinates scored 0/128, learned ranking 92/128 and correlation 128/128. The learned ranker rejected most real-background redraws. | Two proposed boxes were supplied. Of 324 patches from consecutive public frames, 122 could be uniquely matched and all stayed still. |
| [Revising a drag](../research/REVISION_MEMORY.en.md) / [Recompute](../research/REVISION_EVAL_README.en.md) | With a request update at 200 ms, 288/288 groups passed with the full controller and 118/288 without explicit issued-command state. Waiting for Chinese classification passed 582/640 branches. | The first comparison supplies categories. The second times Qwen. The simulation starts with an object already held. Appearance shifts, ambiguity and irreversible actions still cause failures. |
| [Time references](../research/REVISION_TIME_DESIGN.md) / [Paired outcomes](../research/revision_evidence/clock/rates.csv) | With identical frames and different capture times, the learned selector completed both tasks in 211/384 pairs. Reconstructing uniform intervals passed none. | Only 3/48 scenarios passed all 16 cases. The timed test used a single one-second reference and complete Chinese text. |
| [Onset and delivery](../research/REVISION_EVAL_T3.en.md) / [Release checks](../research/REVISION_EVAL_PERMIT.en.md) | Onset selection completed 254/384 clock pairs under the same replies. In a separate set of 48 scenes, single-image block detection increased successful delayed drops from 542/768 to 768/768. | The first result replays known inputs. Only 4/48 passed every branch. The second tests a synthetic lamp that dedicated color rules also solved. These are separate experiments. |
| [Atlas](../research/ATLAS.en.md) / [Relay](../research/RELAY.en.md) | Planning in Chinese, memory updates, interruptions and save verification on fixed pages | Downloads replay past runs. Relay completed 28/28 in the end and avoided errors throughout in 23/28 |
| [Duplex](../research/DUPLEX.en.md) / [Recall](../research/RECALL_DENSE.en.md) | Concurrent work and receipt checks. Median observation-to-click fell from 73.71 to 46.96 ms in one paired study | Structured inputs, 240 queries per arm. Above 30 ms |
| [Stream Policy](../tools/stream_policy_blind.md) / [Stream Clock](../tools/stream_clock_blind_results.md) | Per-frame scoring of durations, revisions, holds and pauses on a grid | The best primary policy scored 0/96 at both 24- and 48-frame pauses. Frame intervals are simulated |
| [Flow](../research/FLOW_RETRIEVAL.en.md) / [causal audit](../research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) | Counterexamples include a stale target, release on a different control and an external effect mistaken for success. All 16 browser controls returned records | Fixed substitutes for vision, commands and judging. Default dispatch is unchanged |
| [Language verification](../research/duplex_mdeberta_nli_pilot_independent_result.md) / [transaction history](../research/duplex_transaction_ast_origin_expansion_review.md) | Checks for nested repetitions and origin history. Negative [MiniLM](../research/duplex_pretrained_minilm_preflight_negative.md) and mDeBERTa results retained | Structural validity cannot establish intent. No new verifier deployed |
| [Session handoff](../research/SESSION_WAIT.en.md) / [event accounting](../research/SOURCE_EDGE.md) | Offline checks for wait conditions and source events. The earlier interrupted study had 0/12 complete pairs | No comparison of capture speed or measured gain for native Windows streaming |

## Three desktop policy comparisons

1. **Independent V1 test.** [Twelve runs](../research/DESKTOP_RESULTS.en.md) cover three sizes, two supervision choices and two seeds. The 59,607 action steps split into 47,685 / 5,961 / 5,961 for training, development and test. Of 144 recordings for change supervision, 114 went to training. Video added 0.28 percentage points to the large policy, paired 95% interval [−0.24, +0.83].
2. **V1 and V2 development.** [Ubuntu](../research/DESKTOP_CONTINUITY.en.md) adds 3,120 complete demonstrations and 49,348 steps split into 34,439 / 7,381 / 7,528. [Scaling](../research/DESKTOP_SCALE_RESULTS.en.md) did not use the test sets. Adding Ubuntu to model X gained 13.18 points on V2 and lost 2.95 on V1. XU−LU added just 0.4683 points and missed the planned threshold. Across 7,680 V1 predictions the highest group p95 was 10.26 ms excluding capture and execution.
3. **Local frozen-feature recheck B1.** Only aggregates are available here. Of 5,961 V1 development rows, 5,013 had coordinate targets. At step 3,000, seeds 51271 and 51272 were evaluated one example at a time. Joint hits were 16.71% for fast policy A, 22.65% with frozen vision V, 16.76% with frozen text T and 22.98% with both B. With 2,000 paired draws over 1,457 connected groups, V−A was +5.945 points [4.984, 6.936] and B−V was +0.329 [−0.237, 0.904]. Cached features cannot establish live latency. Batch versus singleton inference changed 321 predicted cells in 11,922 B observations. Joint outcomes flipped from right to wrong 30 times and the reverse 28 times.

## Failed GPU study

Local dev-v01 completed only part of the first seed. On 5,961 natural-sequence rows, seven outputs and states agreed between eager and CUDA Graph replay. Host-ready to host-result p95 was 39.47 and 6.86 ms respectively. A later eager synchronization comparison across frame gaps raised `cudaErrorIllegalAddress`. The study failed. The cause is unknown. Neither a 30 ms guarantee nor attribution to CUDA Graph is justified. Three short diagnostics passed without recreating the long asynchronous run. dev-v02 did not start.

## What comes next

See the [research agenda](../research/STREAMING_RESEARCH_AGENDA.en.md), [branch record](BRANCHES.md) and [reproduction guide](REPRODUCE.en.md). Historical protocols retain their original tense and commands. Use the [handoff](AGENT_HANDOFF.en.md) for current collaboration.
