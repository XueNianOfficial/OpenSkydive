# Relay · Implementing and auditing same-frame inference

[简体中文](CHECK_FORWARD_IMPLEMENTATION.md) · English · [Design](CHECK_FORWARD_PROTOCOL.en.md) · [Handoff rules](CHECK_FORWARD_BOUNDARIES.en.md) · [Assignments](CHECK_FORWARD_PLAN.json) · [Scoring](CHECK_FORWARD_SCORE.en.md) · [Evidence](CHECK_FORWARD_LEDGER.en.md)

**The revision passed 1,413/1,413 artificial cases, process supervision and independent review. The first supervision failure stands.** After a save check returns `wait`, a new frame may reuse an observation too old for the next check. Does running the Reader on that frame immediately increase the fraction of all external requests completed correctly before their deadlines? `force01` keeps continuous capture in both arms. It separately measures rejected reads, excess inference and any delay to replacement commands.

**Real CPU models processed one artificial image.** All five forwards ran once. The original independent review failed an interpreter path check. A separately approved read-only diagnostic verified the path difference and sealed outputs. Both artificial replays also passed offline Edge checks. There are no formal C/F sessions yet. We cannot estimate a speedup or recommend F. [Historical evidence](https://github.com/XueNianOfficial/OpenSkydive/blob/d203aae7edc54728bf6aef8b2f9108b3ced0c634/research/CHECK_ROUTING.en.md) motivates the hypothesis. All six layouts have been used before. They cannot establish performance on unseen tasks. The baseline, client and default scheduler remain unchanged.

## Versions and scope

|Item|Frozen reference|
|---|---|
|Research base|`8a70d50d4884f90086b73c5a363ce2406c263186`|
|Design and assignments|`8da844747c86b5e33d3a4291549b504cb67d159c`, seven original files|
|Common handoff and authority rules|`6ada9eac0e61c7acac5e79145f182db64fe5c96f`, two original files, record format `openskydive.check_forward.boundaries.v1`|
|Implementation|Separate branch `research/relay-check-forward`. The review identifies the immutable commit and tree. Each admitted run must record its full revision, file manifest and runtime digest.|
|Assignment SHA-256|`619f4a44e53d5451b4a990814d374a62f14452ea795682b055aae8803abf2f78`|
|CPU model metadata SHA-256|`b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`|

[plan.py](../openskydive/check_forward/plan.py) verifies the bytes of all nine files and expands separate instructions for the policy and target assignments for offline scoring. [supervise.py](../openskydive/check_forward/supervise.py) also requires a clean, dedicated Windows worktree whose complete source matches the Git objects. A selective checkout for static work cannot run the study. The replay scripts are read from that same source tree. The baseline package manifest is unchanged.

The formal path is confined to the project's own network-blocked headless Edge Relay page, full-frame H, `paced`, `latest_only=False`, `ONLINE_PUBLICATION` and lifecycle evidence. Only Delta acts on the fixed `COMMANDS`. There is no language generation, training, native app, personal desktop, audio recording or external write. Torch, OMP and MKL each use one thread, with CUDA hidden. The Reader worker uses Windows class 1 only around the original forward, recording entry, both endpoints and restoration. This constraint does not apply to all capture, CPU decode or browser threads.

## Following a request

1. **Arrival and registration.** [authority.py](../openskydive/check_forward/authority.py) anchors 41 messages once: ten setups, twenty external requests, ten slot closures and an end. `a_in` is stamped inside the mailbox lock. Three initializations, twenty requests and ten closures produce 33 versions per session. [drive.py](../openskydive/check_forward/drive.py) registers each arrival immediately on the event loop and queues work separately. The policy cannot see future requests.
2. **Marking and reuse.** [eyes.py](../openskydive/check_forward/eyes.py) observes `entry_seq` at the first `Journal.at()` of the original `Instrumented.encode`. [marker.py](../openskydive/check_forward/marker.py) uses only the waiting call and latest real publication strictly before entry, plus the frame number and capture start. Closure takes precedence; ties never trigger. The original cache conditions are recorded separately, with at most one pixel comparison. C keeps the original decision. F hands the frame to the original Reader once only for `risk` where the old source would have been reused, the same call still waits on the same frame, version and generation are valid, and shutdown has not started. Both arms recheck eligibility before handoff.
3. **Reads and actions.** The original `get` can reject a read, request a refresh and continue within one call. A `wait` advances only the minimum sequence. Late initial reads and rereads are discarded. Draft and verification reads of an issued action can only finish cleanup after expiry. Both paths retain the return and its disposition. Stale use requires evidence that the expired observation reached a proposal, dispatch or commit. Unpublished work still contributes to cost.
4. **Single writer and revisions.** [actor.py](../openskydive/check_forward/actor.py) stages command updates. The final state exchange shares a short lock with insertion. A new arrival revokes the preceding request even before registration; the host clock enforces slot closure independently. Input, commit and forced inference retain the interval from permission check to delivery. The original `desk.settle()` runs before handoff. Its blocking time counts toward the successor's response. Sending and registration continue during the drain.
5. **Page and memory.** [page.py](../openskydive/check_forward/page.py) passively observes trusted clicks and Enter on the owned page. It snapshots queue records, applications, visits, writes, paints and delayed tasks as they occur. Verification retains the original Effect and the save-specific Receipt. `VerifiedMemory` validates live evidence before and after the candidate, with a final authority check before commit. [visible.py](../openskydive/check_forward/visible.py) reconstructs the seven visible list lengths, excluding later invalidation and shutdown. A comparison drained after verification times out keeps its raw outputs and drain time, with no verdict or completion credit.

For example, in `N1`, V revises O after 12 ms. O's read may return on either side of V's registration. Once V is in the mailbox, neither return can start a new O proposal. An extra visit caused by O vetoes the group. For `X → U`, distinguish a legally delivered write that takes effect later, delivery after revision, and unresolved order. The write remains X's. U must independently visit Z. See [handoff rules](CHECK_FORWARD_BOUNDARIES.en.md).

## How the audits detect errors

|Question|First pass|Cross-check and failure handling|
|---|---|---|
|Is the call valid? Which pixels supplied it?|[timeline](../openskydive/check_forward/timeline.py) and [provenance](../openskydive/check_forward/provenance.py) reconstruct messages, registration, generations, entries, sources, signals and use.|[witness](../openskydive/check_forward/witness.py) recounts from original times, intervals and event identities. A hit belongs to its own call. Entry and eventual encoding frames remain separate.|
|Who acted and who owns the result?|[flow](../openskydive/check_forward/flow.py), [policy](../openskydive/check_forward/policy.py) and [truth](../openskydive/check_forward/truth.py) reconstruct guards, the writer's stopping point, input and actual scenes.|[findings](../openskydive/check_forward/findings.py) independently derives harms, effects in flight and endpoints. `sent` records the dispatch return only. Unresolved delivery across an authority boundary remains unknown and vetoes promotion.|
|Are the numbers reproducible?|[observe](../openskydive/check_forward/observe.py) retains online JPEGs, RGB, FP32 grids, grayscale pairs, vectors and timings.|[numerics](../openskydive/check_forward/numerics.py) checks original bytes and model outputs and independently recomputes pooling, Effect and probabilities in FP64. Absolute logit error ≤`1e−4`; probability and score error ≤`1e−5 + 1e−5·abs(reference)`. Cells, thresholds and decisions must agree. Offline calls count separately.|
|Are failures and work accounted for?|[outcome](../openskydive/check_forward/outcome.py), [cost](../openskydive/check_forward/cost.py), [detail](../openskydive/check_forward/detail.py) and [paired](../openskydive/check_forward/paired.py) score every position and account for 21 fixed-window segments and the full lifetime.|[recount](../openskydive/check_forward/recount.py) independently expands the assignments and uses integer convolution and Decimal to check enumeration and quantiles. Harms are deduplicated by event and all nine `harm / clear / unknown` cells remain visible.|

The fixed denominator is 240 request pairs in 12 session pairs over two reversed rounds. `Y` means independently evidenced correct completion. `T_a` starts at actual insertion; `T_d` starts at the scheduled time and also enforces the planned boundary. Cancellation earns no completion credit. First dispatch, first open, verification acceptance, memory commit and joint completion are separate endpoints. The population P95 needs a 228th qualifying endpoint; otherwise it is unreached. Strict `<30 ms` is reported separately. Net additional forwards are the difference of measured arm totals over the same window. The F trigger count alone cannot measure this difference.

Combine both rounds per layout, enumerate 46,656 ordered resamples with replacement, and report nearest ranks 1,167 and 45,490 and six leave-one-layout-out results. Each arm needs at least 200 correct completions. Each clock needs a net gain of at least eight timely completions, including four D requests. [All protection and cost criteria](CHECK_FORWARD_SCORE.en.md) must also pass. Missing evidence vetoes promotion. No result automatically changes a default.

## Interruptions, public evidence and replay

- [job.py](../openskydive/check_forward/job.py) assigns the suspended child to its own Windows Job with breakaway disabled before resuming. It records parent and child identity, startup, CPU at both endpoints, exit, active counts and final closure. Fixed-window endpoints must fall within ±5 ms. Root exit, last-handle closure and forced cleanup cannot establish natural zero.
- [chain.py](../openskydive/check_forward/chain.py) checks pre-directory launch intent, surviving directories, the session receipt chain and monitoring intervals separately. Only bound streams are admissible. A truncated suffix permits review only of a contiguous, independently proven prefix. No gap can be skipped or used to declare the suffix unstarted. A claim of no side effects requires an unlaunched suffix backed by intact supervision. A missing directory following launch intent remains unknown.
- [audit.py](../openskydive/check_forward/audit.py) retains the failure stage and all 480 positions. [salvage.py](../openskydive/check_forward/salvage.py) keeps attributable facts individually in an unverified session. Competing identities are excluded, a bad clock removes only its interval, and invalid registration cannot claim page events. A damaged or contradicted sender prefix cannot establish non-arrival. Known errors remain visible and unknowns cannot count as harmless.
- [disclosure](../openskydive/check_forward/disclosure.py) and [projection](../openskydive/check_forward/projection.py) select enumerated task fields, relative times, vectors and digests. [rebuild](../openskydive/check_forward/rebuild.py) translates the entire session clock, reconstructs events, recomputes and projects again. [release](../openskydive/check_forward/release.py) compares canonical JSON bytes and the private report digest and requires a separately supplied receipt digest. `fingerprint` hashes canonical JSON alone; stored records include a trailing newline. The public archive cannot independently reproduce private pixels, weights or OS measurements.
- [replay.py](../openskydive/check_forward/replay.py) separates the public-field viewer from the private local image edition. Metadata mode opens no raw pictures. Image mode references only verified sessions and checks each lossless PNG. Each edition has an exclusive directory and read-only review. Images, complete grids, replay ZIPs, raw machine telemetry, paths, command lines, identifiers and weights stay local.
- The [bilingual viewer](../openskydive/check_forward/viewer.js) offers session and request selection, 17 filters and two origins. Arrow keys step by timestamp; P/N changes requests. Frame and source links lead to pictures, 29-class outputs and raw events. Unverified sessions disable time navigation. The [independent checker](../openskydive/check_forward/replay_check.py) compares assignments, counts and the [DOM](../openskydive/check_forward/replay_check.js) in a separately admitted offline headless browser.

## First artificial run and supervision failure

On 2026-12-28 UTC, `synthetic01` ran the [first implementation](https://github.com/XueNianOfficial/OpenSkydive/tree/8eee5b214f25729b2385b7e13a6b937f5764ebee) under [one-time approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8135982641). The worker resumed at 01:56:29.293997, exited with code 0 at 01:57:04.223705 and the supervisor sealed the record at 01:57:04.237776. A function-level JUnit and source recount found 14 files, 118 functions, 989 unique cases and zero failures, errors, skips or unrun cases. The original estimate of 977 missed two `*VISIBLE` expansions, six cases each. After correction there were no missing or extra cases. The supervisor failed before the JUnit comparison. A separate read-only review supplied the counts.

The base interpreter used `CREATE_NO_WINDOW` and joined a private Job at creation with an active limit of one. Total, active and limit-terminated counts were `1/1/0` while suspended and `2/0/0` in both post-exit samples and at cleanup. The supervisor exited with code 1 on `ValueError: unverified natural exit`. It closed the handle without forced termination, with `natural=false` and `passed=false`. The [original failure](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136124574) stands. The [accounting definition](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_accounting_information) allows a rejected attempt to increase the total. The identity of the second entry and whether it ran application code remain unknown. [Independent empty launches](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8137202941) informed the next supervision design; they cannot identify that entry.

|Local first-run material|SHA-256|
|---|---|
|533-file source manifest|`6c0a07715ea6ed0d4e1f91339775e9ea25122a0f33f90ef7d65affffa56bfdc0`|
|Start record|`737f269f327db8626fdab022e82ff94da1eae79001ce853f2d0ca8e9d9f3b14d`|
|Console|`a20bbf7cc4d8f87af52009f165699e2b136e0cd40120da0b458fc11a8d2276e5`|
|JUnit|`79e8391657fa38231f996a34e26aab6dd8d5f25544ad984df508c880aa01eb9a`|
|Exit record|`1aee40dd034f8a04ff2739482806b61708359f93f1a44ecafa97dc5272830b6f`|

## Checks in the revision

- [Replacement commands](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136071872): both passes independently check the successor's actual insertion and the first guard denying authority. An interception requires that this successor stopped the old request while the slot remained open. `before_input` means zero calls. X stopped after selecting the old text or inserting a draft but before Enter is `partial_input` and qualifies as prevention before delivery. O requires prevention before any input. Ordinary `wait`, setup failure, other stops, delivery, expired delivery and uncertain delivery are separate. Vision reuse or handoff denials cannot establish interception. A later guard at the same timestamp cannot replace the first reason. `Y`, deadlines and denominators are unchanged.
- [Interrupted attribution and cutoffs](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136163651): ownership requires the registered version, sender serial, slot, writer, dispatch grant and actual dispatch identity. Removing the first or middle `journal.actions` item cannot move an Enter, visit or write. Duplicate or reversed inputs and increments lose both conflicting claims. Safe fields remain in session-level `unclaimed`. Other harms must match granted uses and compatible labels. An exchange crossing the cutoff after permission inside the lock retains the published state and receives a retrospective veto. Artificial clocks cover `h−2`, `h−1`, `h`, `h+1` ns before and after the exchange and the next request's view.
- [Missing evidence and workload](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136216721): only a consistent contiguous sender prefix supports non-arrival. Check `journal.requests`, guard `latest`, receipt, registration and closure. Without host T0, relative release intervals cannot supply request or page times. Report planned, observed and missing counts separately, plus requests with any call, a returned read and a valid initial read. Each arm retains 240 positions, 120 successors, 24 U and 12 each for U180, U220 and V. The 39 stage intervals, waits, drains and paired differences retain missing values. Total minus active cannot decrease between Job samples.
- [Replay](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136281653): artificial D returns at 481 ms, 320 ms after insertion and 321 ms after scheduled release, missing both strict deadlines. R's read aborts at 2,624 ms. Publication at 2,631 ms cannot fill that read. Python and the browser separately verified the sets below, with 240 pairs per filter, 17 filters with matches and 16 with exclusions. Only Python checked five additional empty sets for `late`, `timeout`, `difference`, `gap` and `uncovered`.

|Filter (each)|Matched|Excluded|
|---|---:|---:|
|`all`|240|0|
|`failed`, `missing`|239|1|
|`partial`|220|20|
|`revisions`|72|168|
|`unknown`|20|220|
|`difference`|2|238|
|`late`, `timeout`, `harm`, `eligible`, `forced`, `reject`, `gap`, `uncovered`, `wait`, `cleanup`|1|239|

## Second artificial run and independent review

`synthetic02` used [tested commit 3146010](https://github.com/XueNianOfficial/OpenSkydive/tree/31460104f37c903163f7278ee197e947d8a115aa), tree `60174acb82fa1a1f456bc0172349af78c89a5d1e`. [Proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139735601) · [Approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139782287) · [Confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139807999) · [Exit report](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139835976). On 2026-12-28 UTC a single offline CPU pytest worker resumed at 05:05:44.413135 and exited with code 0 at 05:06:12.061354. The Job closed at 05:06:12.064773 and sealing finished at 05:06:12.426803. The supervisor and a separate read-only review both exited with code 0. Other non-performance work could run concurrently. These times document process accounting only.

Across 14 files and 167 functions, the planned, collected, unique JUnit, executed and passed counts were all **1,413**. There were zero failures, errors, skips, unconfirmed executions, missing cases or extra cases. The independent review reconciled console output, JUnit, function-level expansion, 533 inputs and five local scripts. The two revisions share cases, so the counts cannot be added. Counts below follow file order within each row.

|Scope|Passed|Artificial material|
|---|---|---|
|Time and authority|74, 62, 49, 75|[Arrivals](../tests/test_check_forward_arrivals.py), [control flow](../tests/test_check_forward_flow.py), [memory](../tests/test_check_forward_memory.py), [visible prefixes](../tests/test_check_forward_visible.py)|
|Vision and environment|71, 47, 94, 71|[Pixels and marking](../tests/test_check_forward_vision.py), [provenance](../tests/test_check_forward_provenance.py), [verification](../tests/test_check_forward_checks.py), [page](../tests/test_check_forward_page.py)|
|End-to-end recount|121, 109, 98, 448|[Handwritten traces](../tests/test_check_forward_trace.py), [population scoring](../tests/test_check_forward_accounting.py), [supervision](../tests/test_check_forward_seals.py), [damage and disclosure](../tests/test_check_forward_disclosure.py)|
|Replay|41, 53|[Packaging and pixels](../tests/test_check_forward_replay.py), [full artificial input and expected counts](../tests/test_check_forward_dom.py)|

The tables also describe a C rejection and recovery, an F same-frame read, O returns before and after V registration or an ordinary WAIT, X with 0/1/2 input calls or a complete Enter, failed setups and unstarted positions. Inputs include invented timestamps and vectors, solid-color images and expired tickets. Some checks use the original CPU tensor operations, consumer and validators without loading weights or historical samples. The artificial replay identifies itself as `artificial_fixture`, carries its own content digest and stays outside official directories. The tests never automatically open a browser.

For example, U arrived at 6,381 ms and blocked X at 6,385 ms. Zero calls qualified as prevention before input, one or two as partial input. The overlap with U's wait for draining was 2 ms in each case. In another case Enter had already been lawfully delivered. The write at 6,551 ms remained an in-flight effect of X, with 159 ms of overlap for U. A delivery interval straddling the revision or an untrusted delivery remained unknown. O ending with WAIT before V did not count as an interception. All times in these examples were hand-authored.

The base interpreter used `DETACHED_PROCESS`, explicit standard handles, atomic Job assignment at creation and an active limit of one. The supervisor checked image and creation time using only the root process handle obtained at creation. Signals, membership and surrounding accounting agreed across 108 samples: one suspended, one resumed, 105 working and one at drain. The total stayed at one and the final counts were `1/0/0`, without forced termination. This single-worker rule applies only to artificial pytest. The original local records are retained separately.

|Second-run material|SHA-256|
|---|---|
|533-file source manifest at the tested commit|`2bca9c12087635d8da7eb81b07e7b541273d2adf8bbb75e5aee3643fa076aa30`|
|Static expansion by function|`98f2bb443c453ae38fcdbd9fe4ee16fc3eb8141550d7ab92497638838caa3b9d`|
|Start record|`8d0d2a0834dab15cc71d9b997051dcd399abad2e0132425e50034df692dc8715`|
|Console|`d1d45435a562e9d4b7bcb66eb79f8303f0d0d81ae3504dc7388ab95cec7b1823`|
|JUnit XML|`d9087290433f180f8cf37ce6a03830f7db7ca7591fdb8ab97cacc7eaf401bf2f`|
|JUnit reconciliation|`d7187878ddc24402f717e3d9794cfefcdaaf155ca899da738e55774a071373b1`|
|Sample stream|`709191fc59395a700d020357feb381538bad307e64f44af4c45c777abf031529`|
|Job receipt|`235c0f6c0539486e269e90ad5f46f9b5759876cc3565656a6fa12442707b3bc8`|
|Exit record|`0c9a47b7f2dadbccd2aafcb9c05762c32ef266f65702f228beab56c3201d99ab`|

## Artificial replay results: `dom01`

2026-12-28 UTC, [tested commit e02a2fe](https://github.com/XueNianOfficial/OpenSkydive/tree/e02a2feb254bcabccf3fef4f7c129d66a2a69a32), tree `6ed801113312c78768ae340daf7310887cfa53d3`. Only the two implementation notes changed since `3146010`. Each run retains its own manifest. [Proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140202000) · [Approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140252521) · [Confirmation within the window](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140298751) · [Exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140322642). GitHub recorded the [first confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140289634) at 05:28:57, three seconds early. The worker started only after the confirmation at 05:29:25.

One worker built the [metadata and solid-color fixtures](../tests/test_check_forward_dom.py#L141-L185) in sequence. Each used its own content digest and one call to [exercise](../openskydive/check_forward/replay_check.py#L312-L455). Playwright `1.66.1` ran headless Edge `159.0.4402.78` with GPU disabled and an offline context allowing only the current HTML and listed PNGs. Both languages and both replays produced identical counts. **Each row below covers one language of one replay, summed over the two origins.** The same request appears in multiple views.

|Check|Observed|
|---|---|
|12 session pairs × 20 request pairs × two arms × two origins|960 panels including 880 unverified; 57 clock cells per panel, 54,720 in total|
|Timeline and links|1,942 steps, 3,884 cursor checks, 3,425 timestamp jumps and 472 frame jumps|
|Frames and raw fields|30 frames, 870 class values, 1,527 raw record expansions and 800 event rows|
|Call and action displays|46 read calls, 12 actions, 14 Effect, 34 Delta and 4 gate entries|
|Partial evidence|Two unclaimed event displays, two sender prefix displays and eight messages|
|Filters|Full membership, next and previous checked for 17 filters; only `all` excluded nothing|

For example, `P02F` retained four relative release messages and lacked host T0. The first request displayed the release prefix and unclaimed click. Other requests linked back to the session evidence. Missing clocks stayed empty and unverified seeking stayed disabled. Each final page also passed layout checks at widths 390, 820 and 1440. Injecting one image error in the color replay stopped playback and the warning survived a language change.

|Local artificial material|Metadata|Solid color|
|---|---|---|
|ZIP entries / distinct local URLs observed / external requests|1 / 1 / 0|34 / 11 / 0|
|Content SHA-256|`064026f99e491645c965464cbc78714845c412cb92e89b0f604da2552828eb98`|`76795b44d9cf7b89167b98388d7f84f07cb38b555729b1e62198c79449e9147f`|
|ZIP SHA-256|`c146c510a9a6c7806a3901b26b7651e76447558b5db1c66d74429be599012255`|`41165210832a62c3fbdbbf367430dafb6b3d9e5df5e02019f317a65630899bcc`|
|DOM result SHA-256|`99a1d9a693afe3a5d7be33ce3c0a56063367ed82b93abe7e8a5216895bbb84af`|`2fcf8cc4c8459ca9e2fc3dc3efd6f03dd28f6ccc80e664ab84c5745435310459`|

URL observations cannot establish that the browser decoded every image. A separate read-only standard library review checked the HTML, ZIPs, pixels of all 33 PNGs and 65 source files. Restoring the artificial asset identifiers left identical canonical bytes for all other evidence. The reviewer recounted jumps from events and control definitions without a second browser launch or fixture build.

The worker resumed at 05:29:46.963699 and the root exited at 05:29:57.097116. The Job closed at 05:29:57.126537, sealing finished at 05:29:57.517942 and read-only review passed at 05:30:06.492455. Worker, supervisor and reviewer all exited with code 0. The browser required several processes, so the private Job had no active-process limit. Samples comprised one suspended, one resumed, 74 working and two draining, with a sampled peak of 12 members. Both final lists were empty with total/active/limit-terminated counts `24/0/0` and no forced cleanup. The observations establish natural drain for this Job. Individual identities between samples remain unverified. Timestamps document supervision only.

|Local record|SHA-256|
|---|---|
|533 inputs at the tested commit|`e0e825ac2f35d77f2efa4ad0cd9d648aee61d189e433e5cbf8eaf71472679019`|
|Nine private scripts|`b4f601234b67458236f19a36d22d96912248f64832b1590f4cf8f7876085d296`|
|DOM checker|`ae2802b9e44cb9804963103b626726d0a145b5288ca3795afad0c30a6e06020b`|
|Sample stream|`6e85a00577fed337b519d35d15d414d81b29803ea8a5e0cf12405a9ee421c01f`|
|Job receipt|`8e9c6b36f06e1414a74254b5be31fdfd7c2a60bae22e75d8d6e5b174fe0c355a`|
|Exit record|`01bf8ef74a6d1809713943683b3e730bd58daa81444f134be1f7469393c14ea0`|

## CPU model preflight: `preflight01`

**The worker and supervisor passed. Independent review in the same window failed.** 2026-12-28 UTC, [tested commit 45612c5](https://github.com/XueNianOfficial/OpenSkydive/tree/45612c5a610cb66c491657af24bcd675a2ebc99f), tree `da9aead802ecfa5489303fb2c076c94705d6737a`. [Proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140650510) · [Approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140669857) · [Confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140702390) · [Exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140725215). Only the two implementation notes changed since the two preceding tested revisions. Each manifest was checked against its own Git bytes.

One worker read nine checkpoints and four training metadata files and verified the original fingerprint before making separate local copies. The [original loader](../openskydive/check_forward/collect.py#L31-L73) loaded ten CPU modules. Reader, Effect, Receipt, gate and Delta each ran once. Each byte of a fixed 240×144 array expanded into a 4×4 tile with equal RGB channels. Effect compared the same observation with target A and `save`. Receipt compared the same image. Delta took an empty event from an empty state; its output state was discarded. There was no Relay scene, command release, collection, training or task scoring.

The worker recorded CPython 3.12.13, Torch 2.12.1+cu132, OpenCV 4.14.0, NumPy 2.5.5, Pillow 13.0.0 and Playwright 1.66.1. The installed Edge file reported version 159.0.4402.78. No browser launched. CUDA remained uninitialized. Torch, OMP and MKL each used one thread, OpenCV 32. The Reader worker started with 16 logical processors in each class. During the [forward](../openskydive/check_forward/observe.py#L90-L119) it used the 16 in class 1, with class 1 at both endpoints and the original set restored afterward.

The worker resumed at 05:49:28.923233. The root exited with code 0 at 05:49:35.175410, the Job closed at 05:49:35.205674 and sealing finished at 05:49:35.509042. The supervisor exited with code 0. The 50 samples showed a peak of four members. The last two lists were empty with total/active/limit-terminated `22/0/0`, with no forced cleanup. Records establish the root identity and natural drain of this Job. The seven local Git calls cannot identify all historical members.

At 05:49:42.056899 the standard library reviewer exited with code 1. After passing the input, seal and Job checks, it raised `ValueError: incorrect worker program or venv`. This condition combined invocation, interpreter and dependency checks. The reviewer did not record each individual value at the time. Checks of staged copies, pixels and model outputs remained incomplete in this review. The original failure and evidence stand.

|Local record|SHA-256|
|---|---|
|533 inputs at the tested revision|`7b5532ff51cbc8ee0901b9b8891329789183774c5f258a743ee710f63095cc75`|
|12 private scripts|`b2ff256ae08cdce1e98d87608f6ee05784855015c4a607819f9a250f07d2f5eb`|
|Model metadata|`b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`|
|Manifest of the 13 isolated copies|`0ef130852840f3d2ddee9faf244d5451a724217b0c8f64a1c3514deb459a42b9`|
|Original 960×576 image|`0a451c7202d3790ef11fa5152eb081d4073f7d9cb54f17a8734a92b9a0cff615`|
|480×288 Reader input|`19cb9484a5f9f4deb3afcf6a8d7cc7c0b95d3bb715dca5d7ff73438c89b9f3b0`|
|Full FP32 Reader grid|`75368315c0757c12d05dcd6a5965a3e67e692aebed2fc43d4ef94c4cae5871f6`|
|Two Receipt grayscale planes|`c5c15885f2a2e4a3c38d17879436ef37f5f5ed439eac1c21f4a3368862884ca5`|
|Worker record, including or referencing all five inputs and outputs|`fda6cb4bf4294850685e49bacdfc4f8ec22e6f57dea9f082cbbe69c043b0b357`|
|Job receipt|`1ce27e71fcf2f21b0509fc8ec8df766f08d5adfcce788a7699399cf24a1e41d9`|
|Supervisor exit record, sealed before independent review|`fa508e52c587dae8231dc61f3bcd58673ad11f36c571528ddd9122d3bcbe73a3`|

## Interpreter paths and raw outputs: `path01`

**One separately approved read-only diagnostic passed. The original review still counts as failed.** The diagnostic used `45612c5`, the same 533 inputs, the original 12 scripts and unchanged numerical criteria. Only the diagnostic entry point was added. [Proposal](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140784321) · [Approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140930043) · [Confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140952348) · [Exit](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140971101).

The worker used the strictly resolved base interpreter. The original reviewer launched through the configured `home`, a Windows junction pointing to a directory whose name includes the patch version. An early check resolved the path; a later one compared path objects directly. The diagnostic compared the recorded virtual environment launcher, environment directory, base directory and base interpreter in order. The current alias gave `true/true/false/false`; the resolved path gave `true/true/true/true`. `samefile`, strict resolution, binary digest, version, six dependency names and launch arguments all matched. This difference suffices to trigger the original error. Individual predicate values in the earlier reviewer cannot be recovered.

Under the same physical interpreter the original `extra()` checks passed. Standard library code expanded the artificial bytes row by row. The original RGB image, half-resolution input and both grayscale planes matched byte for byte. Checks of the 13 isolated copies, training conditions, six software entry files, font, call order and thread restoration passed. All 16,200 FP32 values in the 30×540 grid were finite. Recomputing softmax at every location reproduced all 29 winning cells and threshold decisions.

|Recomputed from sealed data|Maximum absolute difference|
|---|---:|
|Reader normalization and max pooling|`1.927144814171597e-10`|
|Softmax of the three Effect logits|`5.228187471839618e-08`|
|Sigmoid of the single Receipt logit|`8.65652341475176e-12`|

All scores and probabilities met `1e−5 + 1e−5 × abs(reference)`. The Effect inputs and verdict matched. Checks also covered gate and Delta input and logit correspondence and the format and finiteness of the 32 hidden values and 8×12 matrix. The diagnostic loaded no weights and ran no further inference. It did not independently reconstruct the mapping from pixels to the grid or evaluate real scenes. All UTC intervals here serve supervision only.

The diagnostic resumed at 06:02:02.418519, exited at 06:02:02.694963, closed the Job at 06:02:02.722277 and sealed at 06:02:02.871906. Root and supervisor both exited with code 0. Suspended, resumed, working and drain samples numbered 1, 1, 2 and 2. Cumulative membership stayed at one. The last two samples read `1/0/0` with empty lists and no forced cleanup.

|Local record|SHA-256|
|---|---|
|13 private scripts|`0f790739ea3a6dbbc82f0441b229a84ca72ed4508a1bbac082020402dcca74ab`|
|Diagnostic record|`3623f6ca40546a5aa4591057eea3a84d16d418ba4c9cac0cede0e25487472328`|
|Job receipt|`ab958ca82a4ab009e05cdc98faf519d1a65142a5a5e41563549bf35245149224`|
|Exit record|`dbcc35aac4372be763d7f4d1ba0c470fca2de8fc4f9f076bbeddb653f9cf9460`|

## Next gates

Synthetic checks, preflight, formal collection, post-seal audit, release preparation and browser review require separate coordination. Each stage requires explicit approval, confirmed prior exit or cancellation, a conflict check, separate confirmation, adequate remaining time and an unused destination. A well-formed ticket alone grants no permission. Formal collection reserves at least 1,320 seconds: up to 180 seconds for cold admission, 24 sessions of 45 seconds each and 60 seconds to close. No retries, backfill, recycled time slots or retrospective receipts.
