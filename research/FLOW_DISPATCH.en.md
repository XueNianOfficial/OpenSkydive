# Flow · Should a pending action change position or leave the queue sooner?

[简体中文](FLOW_DISPATCH.md) | English · [Index](CLOUD_REVIEW.en.md) · [Frozen plan](FLOW_DISPATCH_PROTOCOL.md) · [Policy](../openskydive/flow/pending_action.py) · [Records](flow/dispatch_study.json.gz)

**Neither primary intervention met the adoption requirements.** Cutting the queue from 8 to 2 ms added 570 timely successes on balance. However, 237 correct dispatches became wrong and 61 previously preempted windows now dispatched incorrectly. Revising coordinates at the original deadline introduced 44 errors. Defaults remain unchanged.

## Two possible endings for one proposal

In the [original experiment](FLOW_INSTANT_VETO.en.md), dense layout 0, first return, intact delivery, the capture at +2 ms shows D at (160, 17). D moves to (95, 56) at +4. The next capture starts at +8. The first proposal arrives at +9, still pointing to the original location. The new reading arrives at +13. Dispatch is due at +17.

- If D stays at the new location, changing coordinates fixes the mistake.
- If D returns at +15, the revised position is wrong. The first proposal would have succeeded.
- Cutting the queue to 2 ms sends at +11 and misses in both cases. No frame distinguishing the two endings has arrived by +17.

## How it works

We froze the generator and tests for adoption at `28944cd` before implementing the study and its independent checker. The 4,608 older windows are diagnostic. The new panel contains 128 separate synthetic layout and clock draws, 64 per cadence. Each has two nested returns, eight visible interventions and two delivery conditions. There are 512 additional hidden controls. Repeated observations of these inputs do not add independent trials.

The [incremental reader](FLOW_TILES.en.md) checks the same-frame marker on every synthetic source. A stack retains the revised target across interruptions. Return commands carry no target label. The first eligible fast result fixes the deadline. Lock8 and lock2 keep its coordinates. Refresh8 takes the most recent fast source delivered by that same 8 ms deadline. It can change coordinates, abstain or recover without extending the deadline. A later callback from an older source cannot overwrite the latest observation. Commands and session end win ties. The simulated world supplies rendering and retrospective scores only.

## Held-out outcomes

Each entry lists **correct, wrong, and correct strictly before 30 ms**. Each row contains 1,024 visible windows per arm. A suffix of 1 drops the first source after each return. Totals exclude the hidden controls.

| |lock8|lock2|refresh8|
|---|---:|---:|---:|
|dense / 0|392 · 478 · 390|588 · 296 · 588|389 · 381 · 387|
|dense / 1|358 · 338 · 297|433 · 339 · 415|349 · 239 · 288|
|sparse / 0|433 · 356 · 400|554 · 276 · 536|423 · 324 · 388|
|sparse / 1|321 · 127 · 84|384 · 155 · 202|324 · 112 · 83|
|Σ|1,504 · 1,299 · 1,171|1,959 · 1,066 · 1,741|1,485 · 1,056 · 1,146|

- Lock2 fixed 531 errors and introduced 298. It gained 792 timely successes and lost 222. With one source dropped, both cadence groups had more errors.
- Refresh8 used a newer source in 1,366 windows. It changed coordinates 157 times, rescuing 113 decisions and spoiling 44. Its 262 abstentions prevented 174 wrong dispatches and discarded 88 correct ones. It gained 98 timely successes and lost 123.
- Each arm had 1,004 windows without a proposal. Preemptions in column order were 289, 67 and 289. Hidden twins and steady scenes yielded identical decisions regardless of actual permission. The archive includes all three descriptive arms, affected layout counts and intervention breakdowns.

## When another look cannot help yet

A [post-hoc diagnostic](../openskydive/flow/dispatch_prefix.py) examines the 132 previously correct dispatches lost to refresh8. Keep the entire preceding history and replace only this return's transient change with a permanent one. Each of the three transient interventions lost 44 successes on shared clocks. In each group 18 had no new capture after recovery by dispatch, and 26 had a new capture with no delivered result yet. The delivered RGB prefixes were indistinguishable. Capture cadence and readout delay should be varied separately in a follow-up.

## Verification

Run at the repository root with Python 3.12. Regenerate the record, then use an [independent implementation](../openskydive/flow/dispatch_audit.py) to check the geometry and clocks for 9,216 windows, 55,296 arm decisions and 96 arm summaries. The digest covers the decompressed bytes. Only virtual dispatch is scored. No training, device input, hardware latency measurement or completion test took place.

```sh
python -B -m openskydive.flow.dispatch_study --verify research/flow/dispatch_study.json.gz
python -I -B -S openskydive/flow/dispatch_audit.py
python -I -B -S openskydive/flow/dispatch_prefix.py
python -B -m pytest -q -W error tests/test_flow_dispatch.py tests/test_flow_dispatch_audit.py tests/test_flow_dispatch_prefix.py
```

SHA-256 · `b02e1632c2bab6caf5f166833e81ac2db8ac1dbcbdeb9a4f5aecf2bcb7fb062f`
