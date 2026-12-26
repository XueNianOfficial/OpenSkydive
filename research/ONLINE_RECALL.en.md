# Committing live memory during continuous visual observation

[简体中文](ONLINE_RECALL.md) · English · [Code](../openskydive/online/) · [Receipt rules](RECALL_RECEIPTS.en.md) · [Training and ablations](RECALL.en.md)

**All 16 `memory03` sessions passed.** Delta executed 352/352 correct resumes or switches in an isolated headless Edge page. A two-slot dictionary using the same observations and commit conditions also proposed 352/352 correct targets in replay. The evidence supports keeping version and receipt checks. It establishes no advantage over that rule. First dispatch took under 30 ms in 52/352 queries; verified opening did so in 0/352.

## Scope

The harness controlled the page, faults and revisions. Edge rendered the page and supplied continuous CDP frames. Reader, Effect, Receipt, the write gate and memory policies ran on the CPU with real weights. Only Delta sent page inputs. Commands came from the predefined [`COMMANDS`](../openskydive/recall/__init__.py) vocabulary. No native client, system desktop or Qwen was involved. Each session used 57 of `Session`'s 256 events. Retention across restarts or open-world horizons remains untested.

* Layout seeds 416317–416324 each ran twice with alternating order. Each pair shared an initial work window, layout, job order and faults. Only the initial backup differed. Each job reset focus and page, paused, selected a role, attempted one save, resumed and switched roles. Scoring required the correct sequence of actual openings, final focus, browser events and step verification. Simulator state was reserved for stimuli and scoring. The policy received foreground scores from Reader and explicit commands. Vision located page and open inputs.
* One writer checked request version and observation generation before issue. Each save ticket named a version, action ordinal and window. The draft and post-save frames went through the WAIT chain, terminal Effect and any required Receipt comparison. The experiment kept [`VerifiedMemory.consume`](../openskydive/recall/verified.py) with `latest_only=False`. After validation, a worker computed a candidate; the loop revalidated it before replacing the work window. Expiration could prevent a memory update while leaving an already applied page operation in the log.
* The consumer rejected 144 prior tickets, 160 duplicate deliveries and 16 in-flight duplicates. The writer blocked 32 obsolete versions and 16 changed views. `after_wait` included another revision after the resume proposal. `at_receipt` also displaced the window and page after that proposal and explicitly requested a refresh. This tests a signalled change; detection of arbitrary external changes remains open.
* 6,371 captures produced 4,322 Reader forwards and 5,437 publications including cache hits. There were 1,692 reads and 230 blocked stale cache sources. The writer issued 160 save attempts, 176 page changes and 352 opens. Checks included 252 WAITs. Each session used single-threaded PyTorch and finished without initializing CUDA.

### Eleven conditions, 16 occurrences each

| Condition | Observation | Memory outcome |
|---|---|---|
| Clean or delayed success | Both accepted; the delayed case first produced WAIT | 32 commits |
| Refusal or one missing character | Refusal saved nothing; corruption persisted on the page and triggered retry | 32 `not_accepted` |
| Revision before dispatch | No save issued | 16 blocked without a ticket |
| After draft, before Enter | Draft appeared; no save submitted | 16 `obsolete` |
| Delayed save, before or after first WAIT | Already issued input observed through its terminal result | 32 `obsolete` |
| During comparison, queued before consumption, after candidate computation before return | 16 hits at each stage | 48 `obsolete` |

The comparison barrier stopped the worker after the actual Receipt forward and before sigmoid. The candidate barrier followed gate and Delta inference. All 112 revision jobs hit their scheduled conditions. [Separate CPU tests](../tests/test_online_recall.py) cover repeated cancellation and worker exceptions. Their synthetic samples are excluded from the scores.

## Proposals on a fixed trajectory

After timing, each policy received the recorded observations and events. Its logits were retained. Shadow proposals could not change later frames. The dictionary maintained two windows using verified writes. `terminal_only` accepted a terminal success even if the ticket had expired. `no_replacements` kept initialization and suppressed subsequent writes. Both used Delta.

| Policy | Work /176 | Backup /176 | Total /352 | Perfect sessions /16 | Both sides of matched pairs /52 |
|---|---:|---:|---:|---:|---:|
| Frame | 16 | 10 | 26 | 0 | 0 |
| GRU | 151 | 52 | 203 | 0 | 9 |
| Transformer | 173 | 138 | 311 | 1 | 31 |
| Hybrid | 176 | 143 | 319 | 7 | 37 |
| Additive | 60 | 176 | 236 | 0 | 52 |
| Delta | 176 | 176 | 352 | 16 | 52 |
| `terminal_only` | 52 | 176 | 228 | 0 | 52 |
| `no_replacements` | 58 | 176 | 234 | 0 | 52 |
| Dictionary | 176 | 176 | 352 | 16 | 52 |

Only the first query of each job was eligible for pairing, since a second query can already show the earlier choice. In 52 pairs, the required backup differed while the actual decision command and **encoded source** RGB digest matched. Frame never got both sides right. This subset tests backup retention alone: Additive and both write ablations passed every pair while missing many work targets. All policies proposed WAIT on all 464 pause, selection or paused revision events.

## Timing and failures

P50 / P95 in ms, with all samples retained. A query starts after registering its initial request, before waiting for a new observation. This includes any revision, displacement and reacquisition. First dispatch may change the page. Policy-only timing covers the effective command.

| Stage | Count | P50 / P95 | <30 ms |
|---|---:|---:|---:|
| CPU Reader forward | 4,322 | 14.284 / 27.903 | 4,307 |
| Source capture start to publication of a non-cached prediction (possibly stale at publication) | 4,322 | 34.836 / 61.352 | 1,869 |
| Receipt comparison | 128 | 2.855 / 4.296 | 128 |
| Receipt to successful commit | 32 | 2.123 / 34.522 | 30 |
| Resume or switch policy | 352 | 0.577 / 0.698 | 352 |
| Query to initial proposal | 352 | 45.213 / 81.207 | 59 |
| Query to first dispatch | 352 | 54.169 / 88.289 | 52 |
| Query to first open dispatch | 352 | 81.127 / 181.200 | 22 |
| Query to verified open | 352 | 152.018 / 283.342 | 0 |

**88.285%** of total query-to-dispatch time elapsed before the first visual read. Median waits for the source frame, capture, capture end to prediction, prediction to read, read to initial decision and decision to issue were 5.825, 17.687, 15.631, 0.070, 0.582 and 0.069 ms respectively. Medians do not add. The last interval had a P95 of 54.185 ms, including new reads after revisions or page displacement.

A post hoc split by execution order keeps pairs intact, with eight sessions and 176 queries per half. Reader P50/P95 shifted from 26.676/28.417 (2,131 calls) to 10.487/13.908 (2,191). Median capture-to-publication shifted from 52.870 to 27.225; median first dispatch went from 60.195 to 31.389, with 1/176 and 51/176 under 30 ms. CPU placement and scheduling were unobserved. The cause remains unknown.

Two successful commits exceeded 30 ms. In `s008/delay`, candidate work accounted for 163.2530 of 166.6637 ms. In `s013/clean`, 38.3614 of 40.6277 ms elapsed before consumption started. Both remain in the [session, role and commit breakdown](online/memory03-diagnostics.json).

## Optional publication checks at receipt consumption

[Live pairs and offline interventions](ONLINE_PUBLICATION.en.md): each arm passed 88/88 navigation queries. The explicit consumer rejected 80/80 constructed publication faults and the default consumer accepted 80/80. First-dispatch differences reversed across orders. Neither arm verified an open within 30 ms. Two post-task shutdown probes are scored separately.

The default consumer is unchanged. The [paired follow-up](ONLINE_PUBLICATION_PROTOCOL.en.md) records publication and shutdown in both conditions. Only `--verify-publication` passes `ONLINE_PUBLICATION` to the consumer. It explicitly includes the format and both enabled flags in live evidence and logs the selected mode on every ticket. The event loop keeps its actual prediction, read, action and request lists live through candidate return. Offline checks add the final lifecycle after drain. The separate Windows option `--cpu-placement` samples efficiency classes and logical processor equality at both endpoints of each Reader forward without changing scheduling. Historical logs retain their original fields.

### Reader worker experiment

The [scheduling protocol](ONLINE_READER_PROTOCOL.en.md) enables a distinct intervention with `--reader-schedule A/H/L` on a Windows host with one group and 16 logical processors in each of two classes. `python -B -m openskydive.online.reader_plan` verifies Git, weights and six schedules, then exercises application and restoration on normal and exceptional returns in a dedicated worker, without opening a page. `--collect` additionally starts the exclusive series of live batches and cannot replay existing data. A is read-only. H and L temporarily restrict the calling worker to class 1 and 0 respectively after resize and before pooling in `observe`, restoring on return or error. The manifest records class counts. Replay shows forward endpoints and mask check costs for the actual encoded source.

[18 live scheduling batches](ONLINE_READER.en.md): each arm navigated correctly 264/264 times. A, H and L issued 41, 49 and 0 first dispatches under 30 ms respectively. The H−A paired median difference was −2.87935 ms, negative on all six layouts. H issued only 32 opens within 30 ms and no arm verified one that quickly. H gets priority for follow-up experiments. The default scheduler remains unchanged.

## Evidence and reproduction

| Batch | Purpose | Actual navigation | Evidence |
|---|---|---:|---|
| [memory01](online/memory01.json) | 10-condition smoke, no publication timestamps | 40/40 | [Raw](online/memory01.jsonl.gz) |
| [memory02](online/memory02.json) | In-comparison revision and signal time | 44/44 | [Raw](online/memory02.jsonl.gz) |
| [memory03](online/memory03.json) | Formal batch reported above | 352/352 | [Raw](online/memory03.jsonl.gz) |
| [memory04](online/memory04.json) | New seed after integrating worker drain | 44/44 | [Raw](online/memory04.jsonl.gz) |
| [memory05](online/memory05.json) | Shutdown, drain and signal generation | 44/44 | [Raw](online/memory05.jsonl.gz) · [Timing](online/memory05-diagnostics.json) |
| [memory06](online/memory06.json) | Natural close after integrating `75c6ea2` | 44/44 | [Raw](online/memory06.jsonl.gz) · [Timing](online/memory06-diagnostics.json) |
| [memory07](online/memory07.json) | Controlled close during real Reader return | 44/44 | [Raw](online/memory07.jsonl.gz) · [Timing](online/memory07-diagnostics.json) |

`memory05` and `memory06` recorded 669 and 709 publications respectively. In 344 and 326 the encoded generation was already behind at signal time. None supplied a read. Neither natural shutdown discarded a result. Earlier archives retain their original fields. A passive watcher is separate from consumption and was disabled in these memory runs.

`memory07` requested one additional refresh after the final job. A forward hook held the CPU worker after Reader finished computing and before `see()` returned. The event loop began closing and released the worker. There were 682 prediction records, 680 publications and 206 reads. In `s027`, frame 467 remained the last publication. Frame 468 finished its forward at 8624.5324 ms, shutdown began at 8624.7217 and the result was discarded on return at 8625.0573. In `s026`, frame 444 remained current and 445 was discarded, with corresponding times 8248.7842, 8248.9608 and 8249.2661 ms. Neither frame was published or consumed. Both were replayed with local pixels and weights. Expand the session shutdown details in the viewer to inspect them separately. The controlled schedule cannot estimate natural incidence. Diagnostic Reader counts include the extra forward.

Independent review simulated frame 347 spanning shutdown in a copy of `memory05/s023`. The initial checker accepted a closing publication with correspondingly modified terminal metadata. Lifecycle validation now requires `signal_closing is False` and publication no later than close. A final in-flight encode can drain and be discarded. Regression tests cover true and falsely cleared flags and a modified terminal list. No post-close publication occurred in the original recordings.

Two further mutations on a copy of `memory03/s004` passed the old audit: changing both copies of a refused event to `ignored`, and moving the first v11 navigation check outside the interval from command completion to proposal readiness. Each save event, truncation flag and payload is now checked against the actual Enter guards and scheduled fault. Dispatch checks are consumed in order. First navigation checks must fall within that interval, retries must follow the previous verification, and save checks must follow role selection and precede ticket acquisition. Only test copies contained these changes.

Mutations of `memory07/s027` also exposed missing checks on discarded generations, entry frames, revision command completion and acknowledgement of an external focus change. The entry frame must have finished capture before encoder entry; a newer frame may replace it while waiting. The terminal generation bounds even discarded results. Each synchronous revision must finish inside its callback, and a changed-view block must follow the page acknowledgement and precede the new read. The original evidence and scores for all seven batches remain unchanged.

Compressed archives include source and weight digests, training settings, browser events, raw predictions and times. Images and weights stay local. Formal archive SHA-256: `7fe83dfe75ac12f88d0693b3c405376240112699a9d144ae38d70797671daf68`. Edge 159.0.4402.78, Python 3.12.13, Torch 2.12.1+cu132, Playwright 1.66.1; Recall 900 steps, seed 6126. All seven batches were replayed with the original weights. In the formal batch, caching 483 distinct Reader inputs reproduced 4,322 predictions, 924 Effects, 128 Receipts, 880 commands, 48 candidates and 7,344 shadow outputs. Floats use `rtol=atol=1e-5`; cells and choices match exactly.

```powershell
python -m openskydive.online.archive --verify memory01 memory02 memory03 memory04 memory05 memory06 memory07
python -m openskydive.online.diagnostics memory03 memory05 memory06 memory07
# The following commands need local Relay and Recall weights or the original directory
python -m openskydive.online.archive --verify --weights memory03
python -m openskydive.online.reproduce memory03 --scores-only
python -m openskydive.online.reproduce memory03
python -m openskydive.online.replay --zip memory03
# Repeating the layouts requires an unused ID
python -m openskydive.online.run example_online --pairs 8 --offset 2
python -m openskydive.online.archive --weights example_online
python -m openskydive.online.run example_close --offset 13 --close-in-reader
```

Filter failures, revisions and matched pairs in `artifacts/paired/memory03/index.html`. Switch sessions to inspect the encoded source, actions, proposals and raw outputs. `--scores-only` replays policies from archived Reader scores. Full verification requires the original images. The viewer ZIP and image directories stay local.
