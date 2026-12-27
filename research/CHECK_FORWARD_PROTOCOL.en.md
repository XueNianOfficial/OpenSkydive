# Relay · Is it worth encoding this frame while a check waits?

[简体中文](CHECK_FORWARD_PROTOCOL.md) · English · [Assignment table](CHECK_FORWARD_PLAN.json) · [Scoring and decision](CHECK_FORWARD_SCORE.en.md) · [Event evidence requirements](CHECK_FORWARD_LEDGER.en.md)

**`force01` is a proposed controlled comparison.** When an action check would reuse a source that is too old, does one real forward on that same frame let more external requests finish correctly on time? The cost could be many additional inferences on a busy screen that do nothing to complete the request. Both arms capture continuously. We evaluate all requests before interpreting the checks after a wait.

This version specifies the design only. There is no adapter, reservation, collection, model execution or new performance result. The [agreed scope](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8117138931) covers design only. Default scheduling and all authority checks stay in place. The separate save integrity study remains paused.

## Evidence and falsifiable hypothesis

In the [published historical analysis](https://github.com/XueNianOfficial/OpenSkydive/blob/d203aae7edc54728bf6aef8b2f9108b3ced0c634/research/CHECK_ROUTING.en.md), H's `E/risk` covered 354/354 cache rejections, yet only 354/753 marks matched a rejection of that frame by that call. All other 399 marks already received real forwards that the pending call consumed. Across H and P4 all 719 rejections followed a save verdict of `wait`. None occurred in the 1384 navigation checks. The next capture had always started by the time of rejection.

The [mainline evidence notes](https://github.com/XueNianOfficial/OpenSkydive/blob/fbb325d7e575b87fa4c74480e06b0ec2f2f7a83b/research/CHECK_ROUTING_EVIDENCE.en.md) update the reproduction commands and replay counts. Integration preserved the historical analysis above and the live paths used by this design. This comparison reuses the layouts with new requests and arrival times. The old experiments remain closed.

The [original page](../openskydive/relay/environment.py#L116-L144) shows a busy state for a delayed save, then a timer task waits 160 ms before applying the action. An earlier read of an unchanged screen may still produce `wait`. Even eliminating all rejections would leave the control in place if the only effect were more observations of a busy screen, harm to new requests or excessive load. Navigation safety and response are assessed separately. Save results cannot establish a navigation speedup.

## The sole treatment difference

Base `8a70d50d4884f90086b73c5a363ce2406c263186`. [Full-frame H](ONLINE_READER_PROTOCOL.en.md) restricts only the calling worker to Windows class 1 during each Reader forward. Entry state, endpoints and restoration are checked each time. Use the [original page models](READER_PAGE.en.md), [metadata fingerprint](../openskydive/online/publication_study.py#L31) `b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`. Both arms share hardware, software versions, thread settings, capture parameters, instrumentation and scoring. The actual images captured may differ.

Use the project's network-blocked, headless Edge Relay page, continuous CPU vision, `paced`, `latest_only=False`, explicit `ONLINE_PUBLICATION` and lifecycle evidence. Torch, OMP and MKL each use 1 thread. CUDA stays uninitialized. Only Delta acts, using fixed [COMMANDS](../openskydive/recall/__init__.py#L15-L23). No Qwen, training, native client, personal desktop, audio recording or external writes. Shadow policies can only be reported separately on frozen trajectories.

1. Both arms take the original `entry_seq` at [encoder entry](../openskydive/paired/bridge.py#L56-L90) and record `E/risk` before the [original cache decision](../openskydive/duplex/streams.py#L938-L977). Evaluate that gate only once per frame. The marker cannot see current outputs, future events, action type, page truth or arm assignment.
2. **C** keeps the original decision. **F** replaces reuse with one real forward on the entry frame only if the mark holds, the original decision would reuse the older source identified by the mark, the same outer call is still waiting, its request is current, the frame still matches the entry frame, generation and boundaries are valid, and closure has not begun. Record the same eligibility fields in both arms. Otherwise follow the original path and retain the reason.
3. No extra capture, pause, queue, priority boost, generation increment, trial cache publication or repeated forward. Drain work already in progress as usual. Cancellation or a new instruction prevents an old output from authorizing another dispatch or commit for the old request. Use only the [original verifier](../openskydive/online/actor.py#L340-L380) to finish observing dispatched actions. Discarded, stale-generation and unsignalled results cannot be used.
4. Keep all checks on [rejections and consumption](../openskydive/paired/bridge.py#L92-L127), [actual publications](../openskydive/paired/publication.py#L24-L45), pre-dispatch eligibility, Effect, Receipt and [VerifiedMemory](../openskydive/recall/verified.py#L511-L561). A mark conveys no authority. The [event specification](CHECK_FORWARD_LEDGER.en.md) defines the checks on individual decisions and original evidence.

## Paired sessions

Preassign 12 session pairs as the sampling units, with 24 separate processes and browser instances. Each process runs one session, loading the models afresh with no added warm-up. A pair shares layout, commands, apps, scenes, faults, relative clocks and deadlines. Run its arms consecutively, fully exiting between them. Each arm has 12 process cold starts. Report system cache limitations, order and first-request effects separately. Identical system cache state cannot be guaranteed.

Read the first wave from top to bottom. The second reverses the entire sequence of individual arms. Each wave has 3 pairs starting with C and 3 starting with F. The first arm for each layout switches between waves. Order is fixed in advance. We assume neither random assignment nor independent, identically distributed draws. All 6 layouts have been used publicly.

|Layout `i`|Seed|Flipped|Page `a`|First wave|Order|Second wave|Order|
|---:|---:|---:|---:|---|---|---|---|
|0|416332|0|0|P01|FC|P12|CF|
|1|416333|1|1|P02|FC|P11|CF|
|2|416334|0|1|P03|CF|P10|FC|
|3|416335|1|0|P04|FC|P09|CF|
|4|416336|0|1|P05|CF|P08|FC|
|5|416337|1|0|P06|CF|P07|FC|

The [assignment table](CHECK_FORWARD_PLAN.json) in original UTF-8 with LF endings has SHA-256 `619f4a44e53d5451b4a990814d374a62f14452ea795682b055aae8803abf2f78`. The `page0, page1` groups come from the [layout generator](../openskydive/relay/desk.py#L52-L61), which also shuffles display positions within each group. `b = 1 − a`. The first 5 apps on page `a` denote `W,D0,D1,D2,D3` and the first 5 on page `b` denote `Z,X0,X1,K0,K1`. These aliases are for setup and scoring only. They must never reach the policy. The file lists actual app letters per layout.

## Independent instruction arrivals

Start each session with empty memory, event and write histories. Before the timed interval, set up `W,Z,W` in turn on pages `a,b,a`, using new observations for commands `1,2,3` to initialize work, backup and active selection. Use `tick = 1,2,3` in order, ready status and an empty note. Use real models and report startup and initialization separately. Initialization failure retains all assigned requests for that session. The arms cannot choose different starting conditions.

After initialization set a single future origin `T0`. An independent sender thread wakes on an absolute monotonic timetable and communicates one way with the actor. The base for `k = 0…9` is `T0 + 1000·k ms`. The table uses milliseconds relative to that base. Schedule the scene at slot start, the first request at 160, the second at the listed time and closure at 960. None of these times waits for earlier work. No replacement sends, delays to the next slot, backfilled times or realignment after late delivery.

|`k`|Slot|Foreground|Page|Save fault|First → target|Second: even / odd `i`|Second → target|
|---:|---|---|---|---|---|---:|---|
|0|D0|D0|a|delay|D → D0|560 / 560|R → D0|
|1|X0|X0|a|delay|X → X0|340 / 380|U → Z|
|2|D1|D1|b|delay|D → D1|560 / 560|R → D1|
|3|N0|Z|b|—|A → Z|560 / 560|B → D1|
|4|K0|K0|b|—|K → K0|560 / 560|R → K0|
|5|D2|D2|b|delay|D → D2|560 / 560|R → D2|
|6|X1|X1|b|delay|X → X1|380 / 340|U → Z|
|7|D3|D3|a|delay|D → D3|560 / 560|R → D3|
|8|N1|W|a|—|O → D3|172 / 172|V → Z|
|9|K1|K1|a|—|K → K1|560 / 560|R → K1|

Only at slot start, arrange the indicated scene with `ready`, an empty note, `tick = 3 + k` and that slot's fault. Retain session memory, logs, visits, saves, notes and continuous capture. Each save window is selected once. Do not repaint the fixture between requests, restore expected memory or correct the policy with labels. Changes caused by the original instructions are outcomes.

Both requests enter the mailbox on the external clock. Record scheduled release `d`, actual insertion `a_in`, loop receipt, `submit` and registration completion. Register the new version immediately even while verifying earlier work. The sender must have no access to policy, page or memory. An old arrival cannot set the next request's capture boundary. After acquiring the single writer the new request reads afresh from the current time. External latency includes queuing, revocation and draining.

If the previous slot is still draining at slot start, fail setup for the whole slot without overwriting the scene or acting in the wrong scene. Setup also fails if it starts but lacks confirmation before the first scheduled release. In either case register both arrivals as scheduled, prohibit execution and skip replacement. At slot close revoke any remaining authority, retaining ongoing actions and their actual effects until the original cleanup finishes. Stop if isolation, clock or cleanup integrity cannot be established. Unsent rows stay in the assigned denominator.

## Commands and checks

Each session has 20 external requests. Each arm has 240, comprising 96 saves and 144 navigations. Request IDs are `2·k` and `2·k+1`. Match by session pair and request ID. The two control commands in a save share a version and the first valid read. Initialization, extra checks, page turns and rereads do not add external requests.

|Code|Command indices|Per arm|Purpose|
|---|---|---:|---|
|D|5, 3|48|Pause and select work, delayed save.|
|K|5, 3|24|Same operation, ordinary save.|
|X|5, 4|24|Pause and select backup, delayed save with a scheduled resume.|
|R|6|72|Resume work, targeting the planned save app for this slot.|
|U|6|24|Resume backup, scheduled 180 or 220 ms after X.|
|A|4|12|Backup is already ready in front. A new visit is still required.|
|B|3|12|Return to work to test memory from D1.|
|O|3|12|Navigate to work, with a scheduled change of mind.|
|V|4|12|Switch to backup 12 ms after O.|

As in the original procedure, invoke the [original save path](../openskydive/online/actor.py#L382-L457) once after the control commands if the version is still current, with [`note(k)`](../openskydive/online/run.py#L74-L83) and only `clean` or `delay`. Report whether both proposals indicated waiting without selecting on that result. There is no character truncation comparison. The number of `wait` verdicts cannot schedule a revision. The revision revokes remaining authority but cannot undo a delivered Enter. Record physical writes and memory commits separately.

The [original memory rules](../openskydive/recall/train.py#L36-L57) distinguish selecting a role while paused from [updating the work bookmark](../openskydive/recall/verified.py#L504-L509) after a successful save. X selects backup. If X commits, it updates work and leaves backup at Z. U therefore has fixed target Z. If a prior failure skips selection or leaves a bookmark out of date, show where the executed command prefix diverges from the plan and keep the target fixed.

Navigation retains [visual localization and stepwise verification](../openskydive/online/actor.py#L459-L510), with at most 3 actions. A common adapter moves registration from work start to external message receipt and binds commands, dispatches and rereads to their own versions. Never register twice or feed an old command to a new version when a previous read returns. A new version reads and proposes independently. A displacement reread within a version retains the proposal. Recheck eligibility before every dispatch. The plan supplies no actions, coordinates or observations to the policy.

For example, on layout `i = 0` in `N0`, page `b` contains `Z` at E and `D1` denotes J on the other page. The first request requires another visit to E. Observing E ready is insufficient. The next request requires visiting J, with a page change expected first. An earlier failed save or navigation cannot redefine either target.

With the assigned pages and targets, each session has same-page routes `D0/R,K0/R,X1/U,D3/R,N0/A,N1/O` and cross-page routes `X0/U,D1/R,N0/B,D2/R,N1/V,K1/R`, giving 72 of each per arm. O is the same-page request scheduled for withdrawal. Keep actual routes separate. Actual page changes cannot redefine these strata.

## Scope

This is a small study with fixed commands and previously used layouts. The service deadlines decide whether to pursue a larger comparison. Report strict `<30 ms` first responses and completions separately for the single-step objective. Score all assigned requests in both arms. Passing every gate would only support discussing the next step.

Any further work requires a separate freeze of the adapter, supervision, failure records and audit tools, with separately approved synthetic checks. A live run additionally requires verified predecessor exit or explicit cancellation, a fresh conflict check, explicit time allocation and separate signed confirmation. Historical allocations have been consumed. No execution, training or mainline changes are authorized here.
