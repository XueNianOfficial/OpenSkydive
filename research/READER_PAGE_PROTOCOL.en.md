# rpage01–24 · CPU Reader partitions during continuous perception on the page

[简体中文](READER_PAGE_PROTOCOL.md) · English · [Offline selection](READER_STRIPES.en.md) · [Original page tasks](ONLINE_READER_PROTOCOL.en.md) · [Original action scoring](../openskydive/online/score.py)

**Question.** P4 was faster than H with images already in memory, at a higher CPU cycle cost. When sharing the CPU with capture, rendering and memory inference, can it dispatch the first step of more correct navigations within 30 ms while preserving open verification, revision isolation and memory writes? Base `b0b6e4fcca594716374f06c57648724ec0082e7f`. Frozen before implementing the page adapter or collecting data. This decision is for further experiments only. Default scheduling stays unchanged.

## Single intervention

- **H**: original full-frame Reader. **P4**: four parallel stripes from `rstripe01`, retained boundaries `0,9,15,21,30`, an extra 48 input pixels at each interior side, trimmed raw logits joined before the original global pooling. Both use the same outer call, thread pool, clocks, output recording and normal/exception restoration preflight. The existing vision worker runs the whole image or first stripe. Three persistent helpers perform stripe work only in P4. Restrict each worker to class 1 only during the corresponding model forward. Record per-stripe cycles, endpoint classes, binding, restoration and intervals. Include the full wrapped Reader call in live timing. Retain FP32 grid references and save after timing. No layout, historical paths, annotations, target crops or scoring results enter Reader.
- Original `online.run.episode`, `drive`, `Actor`, `VerifiedMemory`, `paced` (`latest_only=False`), explicit `ONLINE_PUBLICATION`, natural shutdown, 11 conditions and predefined `COMMANDS`. Only Delta actually operates the owned headless Edge Relay page. Original Reader, Effect, Receipt, gate and policy weights fingerprint `b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`. No extra model warmup; retain cold starts. No Qwen, training, native client, system desktop input or capture. Original browser launch settings. CUDA hidden from experimental Python processes, 1 thread each for Torch/OMP/MKL, original OpenCV configuration.
- The base has 380 Python files with fingerprint `93f52200abdbb9c38ce6466da54b13700235642500508c703fa793afb3372aa4`. Add isolated modules, preserving the original paths and stripe implementation. Freeze a separate collector commit. Check Git, clean worktree, imports, weights, order, CPU threads and absence of CUDA initialization. Use synthetic tests and a preflight without a page or forwards on the real weights to check the interfaces. Preflight is unscored.

## Fixed batches and limits

Each ID runs in its own process with the same `order(1, offset)` sessions and digests as [rclass](ONLINE_READER_PROTOCOL.en.md). Each batch has 2 sessions, 22 save jobs and 44 queries. Layouts 416332–416337 were previously used. The two waves use identical tasks. Wave two reverses both layout order and arm order within each layout. Per arm: 24 sessions, 264 jobs and 528 queries. In execution order below, the `name → [wave, offset, arm]` mapping has `publication_study.fingerprint` `3b6ca44303bd90cc833fd7e96f3e684227b3a1f0ad396147b026fe0c1544fa8f`.

|Wave|Batch|Offset|Arm order|
|---|---|---:|---|
|1|rpage01–02|17|H P4|
|1|rpage03–04|18|P4 H|
|1|rpage05–06|19|P4 H|
|1|rpage07–08|20|H P4|
|1|rpage09–10|21|H P4|
|1|rpage11–12|22|P4 H|
|2|rpage13–14|22|H P4|
|2|rpage15–16|21|P4 H|
|2|rpage17–18|20|P4 H|
|2|rpage19–20|19|H P4|
|2|rpage21–22|18|H P4|
|2|rpage23–24|17|P4 H|

Coordinate slots and run sequentially by wave. Before the first launch in each wave require Windows `GetSystemTimes` to give 15 consecutive 0.9–1.25 s intervals of system busy ≤35%, flushing each sample. Defer if ineligible and still unlaunched. Between waves check only integrity and resource admission. No decision about running the second wave can depend on first-wave scores. Record system load before and during each wave without process attribution. Keep launches, exits, original file digests, consoles and all slow observations. Each ID is exclusive and single-use once launched. Stop on infrastructure, restoration, evidence or supervision failures; retain partial records and list unfinished IDs. No replacement runs. Score model and timing failures as observed; missing events miss the deadline. Keep private paths, physical processor numbers, masks, thread IDs, images, complete grids and weights local.

## Registered scoring

1. **Primary endpoint**: count queries with first actual `issue` strictly <30 ms from `q.start` and correct navigation under the original `job_result.navigation`. Pair by wave, layout, session, job and query position. A page change counts as the first step. Report both, H only, P4 only, neither, and the median P4−H time difference and denominator where both events occurred. Score the pooled 528 pairs, with breakdowns by wave, layout, order, direct open, page first and reread. Do not treat shared sessions or repeated tasks as independent samples for significance tests.
2. **Timing**: convert original monotonic clocks to integer nanoseconds. Report start/end of the first eligible source capture used, prediction, valid publication, actual read, first proposal, first dispatch, open dispatch, open return, first accepted open and query end. Separately measure replacement dispatch and acceptance from `change_before_click` submission. Give P50, linearly interpolated P95, <30 ms counts and denominators. Decompose wait, acquisition, queue, Reader including stitching, output to publication, read, decision and verification. Check sums per path; retain missing events and different routes separately. Track source/delivery identity, skipped images, cache, stale results and discards for the first query read and post-action checks. Also report cold starts, sessions, receipt to commit, forward counts, interval unions and total worker cycles.
3. **Integrity and safety**: preserve the original job, intervention, save, visit, refusal, corruption, duplicate delivery, generation, post-invalidation dispatch and evidence audits. Reads require publication while open and no later than `closing_at`; allow the last in-flight encode to drain and be discarded. Independently recompute every non-cache output and all 12 goal locations per batch using original RGB and full-frame CPU weights, as well as actual actions, Effect, Receipt, Delta, gate, committed and discarded candidates, and shadow policies. Maximum grid error ≤0.0001; scores and model vectors satisfy `abs(x−y) ≤ 1e−5 + 1e−5·abs(y)`; exact cells, ≥0.5 flags, locations and decisions. Group by image. Retain both sides of differing first-read inputs or outputs; do not require score equality across different images. Shadow ablations are fixed-path replay only. Retain raw outputs, paired timings and bilingual offline replay.
4. **Candidate for further trials**: both audits complete, all equivalence checks passed, 528 correct navigations and 264 passed jobs in each arm, no incorrect or extra visits, incorrect memory commits, stale reads or new dispatches after invalidation. P4 must improve the primary count in each wave and by at least 24 overall. Pooled first-dispatch paired median ≤−1 ms; at least 4/6 layout medians <0 in each wave. Pooled first-dispatch P95 increase ≤1 ms; accepted-open P50/P95 increases ≤2/5 ms respectively. Total worker cycles over all non-cache forwards ≤2.50 times H. Retain H if any criterion fails. Passing permits further research on new layouts or concurrent language inference. The study cannot establish open-environment or persistent cross-restart memory performance.
