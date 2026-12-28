# Relay · Offline first-dispatch diagnostics

[简体中文](SESSION_WAIT_DIAGNOSTICS.md) · English · [Timeline design](SESSION_WAIT_DISPATCH.en.md) · [Scope](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150008693)

**`dispatch01` passed 136/136 artificial checks.** This group tests the calculations for timing, authority and credit. The [original task table](CHECK_FORWARD_PLAN.json) and [frozen scheduler](../openskydive/check_forward/plan.py) expand the assignments. Input, calculations and output stay in memory. There is no archive reader; the caller checks custody and permission first. Artificial cases require `artificial_fixture`. The historical path accepts only the tested `force01` revision and the digest of canonical content including its trailing newline listed in the [original report](https://github.com/XueNianOfficial/OpenSkydive/blob/92d7d3b20dafa049f052c0a732e507a1ee01fe75/research/CHECK_FORWARD_RUN.en.md). This version excludes `wait01` observations.

## Reading the output

- The [report](../openskydive/dispatch_study/report.py) keeps `study, pair, arm, request` for all 480 positions across both arms. Each F minus C interval requires that same interval on both matching positions. Denominators cover arm, code, position in the slot and assigned route. Incomplete paths, no dispatch and unverified positions have separate categories. Verified absence of a launch has its own status within the unverified group. No other position can fill a pair.
- The [clocks](../openskydive/dispatch_study/clocks.py) locate the first interval reaching 30 ms under `cuts` for scheduled time and actual insertion separately. `under30` describes time alone. Equality belongs to the interval ending at the threshold. For each stage, `progress` distinguishes earlier, exactly at the limit, reached later, never reached, missing evidence and confirmed non-launch. Authority has separate `live`, `planned_live` and phase fields. A withdrawn request may both lose authority and never dispatch.
- In `stages`, `allowed`, `timely` and `authorized_under30` successively require authority, the service deadline and strictly less than 30 ms. `first30_a` and `first30_d` also require eventual correctness. `p50_x100, p95_x100` use linear interpolation over observed signed nanosecond differences, stored as integers scaled by 100. Extrema and original timestamps remain in nanoseconds. Empty samples have no quantiles.
- The [writer analysis](../openskydive/dispatch_study/writer.py) checks guards against registration event order, the latest position under lock, version and closure. It distinguishes first denial from first policy stop. Overlaps before registration finishes are separate. Only the actual wait after registration contributes to previous processing, drain, handoff and the remainder. The interval without a previous writer can include scheduling and other work.
- [Vision](../openskydive/dispatch_study/sources.py) links each call to its first candidate, first publication, consumed source, delivered frame and encoder entry. A rejected cache delivery can clear the frame number floor while its source stays at or below it. Rejection to raw return and to valid return are separate; cleanup provides only the former. Valid initial reads have their own component distributions. If the threshold lies inside the journal capture and outside the host interval due to endpoint calibration, `outside_host_interval` preserves both differences and the original threshold.
- [Actions](../openskydive/dispatch_study/actions.py) check Delta ownership, state exchanges, dispatch observations, page logs and trusted inputs. A save has two successive commands, while displacement rereads keep the original proposal. Delivery spans the last input invocation through the page queue read. Expired, ambiguous and authorized deliveries remain separate. For successors, signed offsets from the schedule, actual insertion and registration cover old actions and the new dispatch. The original `revision.stage` supplies verified context; interception criteria and the consistency of the in-flight flag are checked separately.

## Artificial check results

|File|Passed / assigned|Boundaries|
|---|---:|---|
|[Clocks and handoff](../tests/test_dispatch_clocks.py)|37 / 37|Equality, adjacent nanoseconds, gaps, withdrawal, overlaps and drain.|
|[Events and report](../tests/test_dispatch_report.py)|56 / 56|Artificial `X → U` and `O → V`, command exchange, delivery brackets, crossings and both unmatched and matched assignments.|
|[Visual sources](../tests/test_dispatch_sources.py)|43 / 43|Return before call entry, replacement at encoding, cache delivery, generation changes, rejections and cleanup after expiry.|

Following the [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150552301), [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150611232) and [in-window confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150738540), revision `a0f0d4e0370bd30850341113406801860e19d387` ran once in an isolated, single-threaded standard-library environment. An independent read-only review extracted method names from a fixed file list and compared the assigned, started and passed sequences item by item. There were no failures, errors, skips, expected failures, unexpected successes or out-of-scope operations. Both processes exited with code 0 and the [reservation was released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150759817). This group is closed.

|Item|SHA-256|
|---|---|
|Combined manifest of 13 files and ordered method names|`a0b1e96a68e5041f56236a341d562b7fa03ded7f81a85bc685d347d9d921b238`|
|Ordered full names of 136 methods|`2424a5efd0ccfec8fcd7082da3f2b035d0f986e020b096f077e376e13534c77a`|
|Local receipt|`e65383d047bf588b92806077ee4aa9695d27d728d24fcb589e74148d8aa270da`|

### Three artificial examples

1. An X request in arm F dispatches 29.8 ms after insertion. Its scheduled time precedes insertion by 0.5 ms, so dispatch takes 30.3 ms from the schedule. The threshold falls between the second command ending and the dispatch guard. X later loses authority and earns 0 correct first-dispatch points under both clocks.
2. The successor U waits 40.82 ms after registration ends. This covers 31.82 ms of previous processing, 2 ms of handoff, 6 ms of drain and a 1 ms remainder. At 30 ms from insertion, the previous writer is still processing. Another 0.18 ms of processing overlaps the period before registration ends and cannot count again toward the wait.
3. A cached delivery of frame 3 uses frame 2 as its source with a floor of 2. Frame 4 returns 22 ns after rejection. When that same raw return serves only cleanup after expiry, the time to a valid return is absent.

The artificial records supply only fields used by the diagnostics, including prescribed success labels and intentionally incomplete scenarios. They cannot validate the entire closed loop. The example times come from artificial clocks. There was no collection, training, inference, host scheduling study or performance measurement. Reading the existing image-free projection requires separate approval. Images, replays and all other evidence remain sealed. The interrupted study retains 20 verified requests, 460 unlaunched positions, 0/12 complete pairs and the original veto.
