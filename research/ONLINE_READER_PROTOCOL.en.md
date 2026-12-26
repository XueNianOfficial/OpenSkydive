# Online memory: Reader thread scheduling protocol

[简体中文](ONLINE_READER_PROTOCOL.md) · English · [Previous results](ONLINE_PUBLICATION.en.md) · [Original loop and scoring](ONLINE_RECALL.en.md)

Frozen after `1e85c9a` and `6476ef0`, before implementing the experimental adapter or collecting new runs. In the previous observational study the median Reader forward was 26.748 ms with endpoint classes 0→0 and 10.661 ms with 1→1. Here we test whether restricting eligible processors for the **worker during each forward** consistently shortens query-to-first-dispatch time on a real page and increases correct navigation with dispatch below 30 ms. Write, revision, duplicate delivery and verification constraints remain in effect.

## Intervention

One Windows processor group with 16 logical processors each in `EfficiencyClass` 0 and 1. The initial thread mask must cover the entire group. Scope the experiment to `reader(x)` inside `observe` in our child process only. Resizing, pooling, Effect, Receipt, Delta and the event loop retain their affinity.

- **A**: normal system scheduling, with the same reads, checks and timing, without setting a mask.
- **H**: allow the calling thread to run on the 16 class 1 logical processors for this call.
- **L**: the same restriction to the 16 class 0 logical processors.

H and L read back the applied mask on the same thread, restore the original in `finally` and check again before returning. Record requested, effective and restored class counts, timestamps around application and restoration, the existing endpoint classes and logical processor equality for each forward. Keep processor numbers and masks private. Leave process affinity, other threads, priority, power settings and browser unchanged. Matching endpoints cannot exclude migration between samples. Actual latency includes switching, restoration, scheduling and cache effects; the forward hooks measure a separate interval. Records are trusted local instrumentation without external authentication.

## Fixed batches

Launch a separate supervised process for each ID, in sequence. Record arguments, HEAD and UTC before launch, then exit status and byte digests of all raw JSON. `order(1, offset)` gives 2 sessions, 22 jobs and 44 queries per batch. The six permutations put each arm in each position twice. Match the same session and job across arms within layout. Single-threaded PyTorch, OMP and MKL, with CUDA hidden. Use only the private headless Relay page, original CPU weights, `COMMANDS`, continuous vision, `paced`, `latest_only=False`, explicit `ONLINE_PUBLICATION`, the original 11 conditions and natural shutdown. Only Delta issues inputs. No Qwen, native client, system desktop, additional capture source or extra warmup.

| IDs in order | Offset | Layout | Sessions | Scheduling | `order` SHA-256 |
|---|---:|---:|---|---|---|
| rclass01–03 | 17 | 416332 | s035, s034 | A H L | `7f1af71449db26762af256b7bf402ef8f27155d5e5c9e4e586bad9b3fbab45bc` |
| rclass04–06 | 18 | 416333 | s036, s037 | H L A | `7a906ae209c12bff61e801cdfbc65f9f8846126670126755b4a2cabe13915a9e` |
| rclass07–09 | 19 | 416334 | s039, s038 | L A H | `4e548f593a61e394d24e554dd3524f21ae5560c546678ea182eeffaff2950677` |
| rclass10–12 | 20 | 416335 | s040, s041 | L H A | `03ef7bb25e17011fbd712858a78228f14ce40656de16fdb4185f65448ece92f3` |
| rclass13–15 | 21 | 416336 | s043, s042 | H A L | `9f59befdaff4c6071afde514de776330ff3769f67c0334e94053937b6a4bead4` |
| rclass16–18 | 22 | 416337 | s044, s045 | A L H | `407eba5fbfbdbdf25af3725193253e7753ea784cb21d1025d678bbb1bedb0f20` |

`models` SHA-256 `b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`, using `publication_study.fingerprint`. Require byte identity with `1e85c9a69b1cf0bc69f1e690f3d5f5f2f83c679d` for `online/{actor,models,score,placement}.py`, `recall/{__init__,verified}.py`, `relay/{model,environment}.py`, `studio/capture.py`, `paired/bridge.py` and `duplex/streams.py`. Freeze the adapter separately before launch, check runtime sources against a clean worktree, verify weights and schedules and log them for each batch. Exercise application, restoration and failures on a separate CPU thread without opening a page first. Those are API preflights.

## Prespecified scoring

1. Primary contrasts H−L and H−A. Each arm has 12 sessions, 132 jobs and 264 queries. Start at the original query, retaining revisions, external changes, rereads and cold starts. Match by session, job and query position. Primary measures: counts and paired contingency tables for **dispatch below 30 ms with correct navigation under the original `job_result.navigation`**, plus the median paired difference in time to first dispatch. A page turn can be the first dispatch. Report by layout and pooled. Each layout has one permutation. Queries are correlated, so no significance test treating queries as independent.
2. Retain the original scoring of sessions, injections, authorized and incorrect commits, actual visits and acceptance, evidence generations, publications, discards and stale blocks. Report P50/P95 and counts below 30 ms for first proposal, first dispatch, first open dispatch, accepted open, receipt to commit, Reader forward, application and restoration, and capture to publication. Missing events miss the deadline. Use only bilateral observations for timing differences and give denominators. Report cumulative time before the first read and break down source wait, capture, encoding, publication and reading. Separate page turns, direct opens and rereads.
3. Compare encoded images, commands, raw logits and outputs for initial proposals. Retain shadow ablations, tail cases and failures. Replay the original weights, RGB and evidence chains with the original `1e-5` absolute and relative tolerance and exact cells and decisions. Preserve per-batch raw logs, private HTML/PNG replay and public compressed records. Report API or environmental errors, incomplete batches, missing evidence and violations separately. Preserve attempted IDs. No layout replacement, score-based rerun or invented evidence. Failed restoration stops the process and pauses the series.
4. Consider H for the next experiment only if incorrect visits, incorrect commits and stale admissions do not increase, pooled deadline successes improve over A and the median paired first-dispatch time falls in at least 4/6 layouts. Keep defaults unchanged. Interpret this intervention only for these short sessions on this machine. It cannot recover historical placement, establish uninterrupted residency on a physical core or predict open-environment results.
