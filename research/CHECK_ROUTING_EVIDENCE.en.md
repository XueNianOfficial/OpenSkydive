# Relay · Frame-level evidence and replay for action checks

[简体中文](CHECK_ROUTING_EVIDENCE.md) · English · [Findings](CHECK_ROUTING.en.md) · [Tables](CHECK_ROUTING_TABLES.md) · [Protocol](CHECK_ROUTING_PROTOCOL.en.md) · [Method](CHECK_ROUTING_METHOD.en.md) · [Archive](online/check-routing.jsonl.gz)

## From a rejection to the frame actually read

The `route01` replay shows events, recorded model vectors, frame IDs and image digests. These are the first rejections in file order for each arm. Times are integer nanoseconds from each session's own origin. Do not subtract clocks across sessions. The three IDs are the cached source, rejected delivery and eventual consumed source. Both `T` and `E` refer to the middle frame.

|Arm|Batch / session|Call|Source → delivery → read|Read entry|T|E|Rejection|Consumption|
|---|---|---:|---|---:|---:|---:|---:|---:|
|H|rpage01/s035|6|22 → 23 → 24|538350700|544852800|544969300|545839300|574510200|
|P4|rpage02/s035|6|18 → 19 → 20|443935700|455314900|455431500|456366800|478932900|

In H, this check required `after = 492592200` and `min_seq = 22`. Frame 22 started at 514443800 and its real prediction published at 538059000. When frames 23 and 24 entered the encoder, both saw call 6 and the same last real source, 22. Thus `E/risk` selected both.

- Frame 23 published a cached prediction at 545804600 with source 22. Call 6 rejected this delivery 0.87 ms after encoder entry. Frame 24 had already started at 544872600 and returned at 563622100.
- Frame 24 had the same RGB as the preceding capture. The original Reader still performed a real forward at 564041400–574159300. The result published at 574487700 and was consumed shortly afterwards. Rejection to consumption took 28.6709 ms. The same outer call stayed open throughout.
- P4 frame 19 likewise carried an older source, with frame 20 already in progress since 455333600. Entry to rejection took 0.9353 ms and rejection to consumption took 22.5661 ms. These intervals describe the original events only.

## Why separate capture return from encoder entry?

These two additional H examples illustrate misses. At `T` neither attributed the rejection to the correct call. Before `E` the preceding real prediction had published and the next outer read had begun. The call and last real source at each probe come from records already visible then.

|Batch / session|Delivery|T: class, call, source|Previous real publication|New call entry|E: class, call, source|Rejection|Read frame|
|---|---:|---|---:|---:|---|---:|---:|
|rpage01/s035|27|611604400 · risk · 7 · 24|611907500|612176700|612226000 · risk · 8 · 26|613052500|28|
|rpage04/s036|76|1320306200 · check · 25 · 74|1320867600|1321409900|1321447200 · risk · 26 · 75|1322312500|77|

In the first row both probes reported `risk`, but the waiting calls differed. In the second, widening `T` to `all` would mark an extra frame for call 25. The rejection occurred in call 26. These patterns account for 20 and 5 misses under `T/risk`, respectively.

Two other boundary cases can be located by session and frame:

- **Changed frame consumed by the next call.** In `rpage09/s043`, frame 91 returned at 1636428500 while call 30 was pending. That call consumed its source at 1636593400, reading frame 90. Call 31 entered at 1636796400. Frame 91 entered the encoder at 1636826900, published a real prediction at 1648141500 and was consumed at 1648162600. The first eligible return after entry was frame 92 at 1649305700, after call exit.
- **Return without entry.** In `rpage01/s034`, call 102 had `T/all` marks on frames 283 and 284. Frame 284 returned at 4396045000. Frame 283 published at 4397290900 and was consumed at 4397314600. Frame 284 had no same-ID encoder entry. By the return of frame 285 the producer was closing. We retain `null` without inventing an encoding or publication.

## Revision and replacement dispatch

The revision screenshots show `rpage01/s035`, query 10. The query began at 2778037100. Call 57 consumed its source at 2810783000, reading frame 163. The version 24 proposal finished at 2811138200, version 25 was submitted at 2811144000 and the old proposal was blocked at 2811150700. Call 58 returned at 2841455300 with frame 165.

The page change used frame 165, passed eligibility at 2842238400 and dispatched at 2842286300. Opening used frame 169 from the page check, passed a new eligibility check at 2907416900 and dispatched at 2907453900. The final check used frame 172 and accepted at 2962273400. Original query to first dispatch took 64.2492 ms. Revision submission to replacement dispatch took 31.1423 ms. Both exceeded 30 ms. The reread did not reset the query origin.

## Recompute from the public archives

Run these read-only commands in order from the root of a complete source checkout using the Python 3.12 standard library. Stop if any command fails. Check the compressed analysis bytes first, then recompute from the two upstream archives.

```console
python -X utf8 -B -c "import hashlib, pathlib, sys; digest = hashlib.sha256(pathlib.Path('research/online/check-routing.jsonl.gz').read_bytes()).hexdigest(); print(digest); sys.exit(0 if digest == 'e9580243ae139e4267e3323dc9090c4a6c3eb644b63b6012f844cb229e5ecf5e' else 1)"
python -X utf8 -B -m openskydive.routing.archive --verify research/online/check-routing.jsonl.gz
python -X utf8 -B -m openskydive.routing.reference research/online/check-routing.jsonl.gz
```

The first command checks SHA-256 before decompression. The second rebuilds the projection with the chronological scanner and compares decompressed JSONL byte for byte. The third independently looks up events at each probe and uses `Decimal` to verify individual records, group statistics and clocks. Both recomputations verify digests of the two upstream archives and both protocol documents. These checks cover recorded evidence only. They cannot authenticate private source images, reproduce model inference or measure latency under a different schedule.

## Reading the public archive

The first line holds summary tables. Each following line holds one session. This example reads the first case and prints the batch, session, call ID, last real source at entry, cached source, delivered frame, consumed frame and four outcomes. A missing same-ID entry leaves the last source empty. Locate `readings` by batch and session in the [original page archive](online/reader-page.jsonl.gz), then follow `seq` to `source` to find the actual forward's scores and cells.

```python
import gzip
import json

with gzip.open("research/online/check-routing.jsonl.gz", "rb") as stream:
    header = json.loads(next(stream))
    assert header["format"] == "openskydive.check_routing.v1"
    session = next(row for row in map(json.loads, stream) if row["rejects"])

reject = session["rejects"][0]
frame = session["frames"][reject["seq"] - 1]
entry = frame["E"]
print(session["batch"], session["run"], reject["call"])
print(entry and entry["prior"], reject["cached_source"],
      frame["seq"], reject["read_source"])
print(reject["outcome"])
```

### Local replay

An existing HTML file opens offline. From a separate complete checkout, a reader can use the Python 3.12 standard library, both upstream public archives and the analysis archive to write a new file. The destination must be absent. The second command checks an existing file read-only. The replay tool verifies the analysis digest and needs no collection directory, weights or access to a personal desktop.

```console
python -m openskydive.routing.replay --output review.html
python -m openskydive.routing.replay --verify review.html
```

Choose a session, record type and filter, then select an ID. Include the batch because a `run` can recur across arms and waves. Frames start at 1; queries, actions, outer calls and rejections start at 0. The default condition is `E/risk`. Switching conditions updates the marks and check groups. A given frame keeps its original clocks.

1. **Rejections**: compare the delivered frame, cache source and consumed source. Select the check button to find the other candidates and rejections in the same `get`.
2. **Checks**: compare the first eligible capture, first eligible return after entry, first eligible real current-generation publication and consumed source. Select a frame ID to inspect it. `E →` shows the actual frame encoded from that entry.
3. **Frames**: expand the recorded model outputs. The 29 Reader scores and 29 cells come from the actual forward source. The source digest for a cached delivery and the current capture digest appear separately.
4. **Actions**: compare the `issue` and `sent` origins. Interrupted saves retain the draft frame ID and missing timings. Save contents, Receipt outputs and memory updates are excluded. Navigation checks include the 3 Effect probabilities and verdict.
5. **Queries**: filter by revision, displacement or timeliness. Follow the initial proposal, block, reread and frame used for dispatch. Each Delta proposal has 13 logits. Displacement retains the original proposal.

Select an event timestamp. Use `−1 ns` and `+1 ns` to inspect boundaries. Bars scale with elapsed time. The slider steps through adjacent events. Probe times use session start. Offsets use the current query start, dispatch or capture start as zero. Switching languages preserves the selection and time. On narrow screens, scroll horizontally within wide tables.

## Verification scope and file identity

- Upstream `bd1917488875601b5cb7cb8591e82340c0d2e282`, protocol `198dda51126779d119c0a46ce33f9b10f73179f9`, pre-execution implementation `57c347ba52e33ddd7852d0c8b0aded1b044b0cdc`.
- Page archive SHA-256 `8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`, [capture demand archive](online/capture-demand.jsonl.gz) SHA-256 `c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a`. Digests were checked before decompression. The demand windows were never recalculated.
- The 313 synthetic cases ran first: marking 74, independent checks 156, replay 44 and use 39. All passed without skips. These tests used invented data only. The historical projection was then written once from the two fixed inputs.
- [Independent lookup](../openskydive/routing/lookup.py) inspected the original events at each probe. [Independent statistics](../openskydive/routing/reference.py) used `Decimal` to check complete rows, 22 strata and 14 original clocks per arm. Neither used the chronological scanner. Read-only verification compared decompressed bytes. Both privacy checks reported 252 distinct strings, 9684694 bytes and SHA-256 `48d2d45a078ad392b019412c394697f118a05d7cd73c13a57d32aa28bdf64759`.
- After verification of the first four receipts, only the analysis digest changed in the [replay tool](../openskydive/routing/replay.py). The replay linked each Reader output to the source frame of the original forward pass. The 328 distinct RGB images yielded 250 distinct combinations of 29 scores and 29 cells. The replay also linked 1384 navigation Effect records and 1104 Delta proposals, comprising 1056 initial proposals and 48 replacements after revision rereads. The 48 displacement rereads reused the initial proposals. No model outputs were inferred or recomputed. The analysis archive excludes images, full grids, saved text, Receipt results, physical IDs and local paths.

|File|Bytes|SHA-256|
|---|---:|---|
|`cases.xml`|38846|`1d564f6d145bdbe8eb2ac02322aaac82213b4c24bfd0ea2f1fb222dd58641e14`|
|`check-routing.jsonl.gz`|1533543|`e9580243ae139e4267e3323dc9090c4a6c3eb644b63b6012f844cb229e5ecf5e`|
|`check-routing.html`|11521853|`6395cf056e1faf629a0aa123978e4ac32c3125ca478b4d368b3782894eb95cd6`|
|`verified.json`|3790|`af38d73fe7a107aff8d302076f17cfdc511fb20f6c3bf5bb80e6afe9c58a7575`|

Only the compressed analysis archive in this table is published. The other three files, supervision originals and screenshots remain local. Digests identify this run. Browser output and receipts from other environments need not match.

### One-time execution

2026-12-27 UTC: [Predecessor exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8116771898) · [Request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8116780302) · [Approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8116804706) · [Signed confirmation and local program hashes](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8116816688) · [Exit and release](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8116888073)

Each stage checked the implementation, deadline, discussion, predecessor receipts and file identities. Work began only after the child joined a dedicated Windows Job. The table gives the supervisor's stage start and receipt sealing times. The last process tree reached zero active members at 09:25:16.457009. No forced termination or retry occurred. A separate read-only audit checked every receipt.

|Stage|Start|Sealed|Exit|Active|Receipt SHA-256|
|---|---|---|---:|---:|---|
|tests|09:24:05.801764|09:24:07.617709|0|0|`0983979771883613f42e99699382e1865f9cd0fc8b46ab6aac41dacb98680535`|
|projection|09:24:15.830673|09:24:18.972693|0|0|`435859000a0c7742913c256ec83e4859b2024a742b12257b2b6b2c291b85314a`|
|reference|09:24:23.649262|09:24:27.838982|0|0|`f26044f196821cea3b677fe23215e8efab152789498258e481c58d4e507b69f0`|
|verify|09:24:32.803409|09:24:35.859231|0|0|`109c04fc2dcbb1dda53b7c630a9b5e6558af684d325604bcc934e97c6ed41e51`|
|html|09:24:50.386782|09:24:52.439459|0|0|`fb4bc9fcfc2869d6cd00f61e6ca05c5bfda8c1304e6ebd8f94ef2fecef235a01`|
|visual|09:25:00.438630|09:25:16.751307|0|0|`2f8ffffe365100e56fd5dde4552c0616dc61ebbc1c47bea065f52dbaf4d02281`|

### Offline viewer checks

Headless Edge 159.0.4402.78 was allowed to load only the local HTML document. The page was offline, with GPU and service workers disabled. No external page requests, script errors or additional page frames were observed. The independent checker constructed expected clocks, model outputs and filters from the original records without importing project modules.

The primary condition covered 20131 panels: 719 rejections, 2617 checks, 13875 frames, 1864 actions and 1056 queries. Checks covered 270556 clock positions (including 1 ns before boundaries), 70122 cursor probes, 813082 event rows and 79531 frame links. Across all conditions, 9792 filter results were checked, including 408 via page controls for the first and last sessions. Checks also covered 66 class tables and 88 tables grouped by the pending check.

Expanded and collapsed layouts were checked in both languages at widths of 320, 375, 768, 1024 and 1500 pixels. All 8 full-page screenshots below were inspected individually. Rejection and revision selections matched across widths. The session index follows analysis file order. Selected timestamps are in ns.

|Local screenshot|Session|Panel|ID|Time|Height px|SHA-256|
|---|---:|---|---:|---:|---:|---|
|`zh-CN-reject-375.png`|0|rejects|0|545839300|4880|`8dd6145d8809827de9218a6b697eecc391ae078b9bb48471bdcb2a6b6353bc73`|
|`zh-CN-reject-1500.png`|0|rejects|0|545839300|4073|`468e4225d0f535294d40e3c1d312fc578095e76f4c419db26b7871243930dc4b`|
|`zh-CN-revision-375.png`|0|queries|10|2810783000|4881|`37a237863b5a3ebb05d791e005f95b5954dd1589946f8745043b5dee478354bd`|
|`zh-CN-revision-1500.png`|0|queries|10|2810783000|4111|`27d8bb9ba3a40d494e4f00ca2f8486a81beca814fc00456ed1f875f65ba320f1`|
|`en-reject-375.png`|0|rejects|0|545839300|5150|`520aba79a0452520d9183be4159a7319eeaa1388693dd6d2249e4a64b431f8c1`|
|`en-reject-1500.png`|0|rejects|0|545839300|4151|`a308a2184f2c501ade19d7dccbedfc3c864f231248735b7e1a963001b9633d66`|
|`en-revision-375.png`|0|queries|10|2810783000|5154|`81b5d0f58dbfdb7a6e96f781144b8e729e1c8a617a03691697bf9ad3ff336701`|
|`en-revision-1500.png`|0|queries|10|2810783000|4189|`faa2a9f9b92d72423acefa3937ef186f0d9ca8b3891acb247a6b2ef0996535d3`|
