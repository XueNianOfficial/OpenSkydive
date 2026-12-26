# Flow · Can a resumed task trust a delayed frame?

[Next experiment · Arrival-driven decisions and dispatch deadlines](FLOW_DEADLINES.en.md)

[Previous experiment](FLOW_RECONFIRM.en.md) · [Delivery traces](../openskydive/flow/delivery_trace.py) · [Filters](../openskydive/flow/delivery_model.py) · [Replay and scoring](../openskydive/flow/delivery.py) · [Archived predictions](flow/delivery.json.gz)

**Discarding evidence drawn before the latest resume was the strongest simple rule when objects persisted.** With four Reader threads and a fixed resume occlusion, this reduced false proposals from 352 to 181 with the same 383 missed actions. Neither recurrent filter improved on this rule in either persistent world. When objects changed rapidly, always waiting matched or beat every filter under the chosen penalty. No filter completed a whole episode without an error.

## What was measured

The [one-thread](flow/one/video.json.gz) and [four-thread](flow/four/video.json.gz) video runs each supply eight recorded timing traces, paired by layout seed 27501–27508. The replay takes only page draw and Reader completion times. Each trace starts at the first draw after warm-up and retains sources from the next 2,048 ms. Completions beyond that window remain in the trace and contribute to no decisions.

The `reordered` stress test modifies the four-thread traces. Every fifth original delivery gets 80 ms of extra delay. Every seventh also generates a duplicate due 120 ms after its **original** completion. The replay sorts by resulting arrival time. These delays and retransmissions are injected.

| Trace | Packets | Due outside episode | Source to delivery p50 / p95, ms | Slots with no evidence | Slots expired at 32 ms |
|---|---:|---:|---:|---:|---:|
| One | 562 | 9 | 38.4 / 43.9 | 20 | 1,004 |
| Four | 1,383 | 14 | 21.0 / 29.4 | 9 | 224 |
| Reordered | 1,578 | 41 | 22.7 / 141.3 | 9 | 358 |

Packet percentiles include late completions. Slot counts use the newest source over eight traces × 128 decisions before reuse across episodes. At the end of each 16 ms slot, only deliveries through its last microsecond are eligible. The source time selects the synthetic state for its own slot. Age is measured from that source to the decision cutoff, including time spent waiting for the next decision. On one thread, the youngest available observation was already 34.399 ms old at a decision. The 32 ms rule therefore suppressed all evidence.

The source timestamp comes from instrumented page draws matched by frame ID. This gives an optimistic upper bound on **timestamp information** available to a controller. A desktop client would need a comparable source clock. Reader completions use the [benchmark's clock alignment](../openskydive/flow/benchmark.py). The [estimated clock error](../openskydive/flow/metrics.py) reached 0.5411 ms across these trials. Replay rounds to microseconds and applies no extra uncertainty margin, so assignments near a slot edge can change. These timings omit physical display presentation, policy computation, input dispatch and feedback.

## What was simulated

The visual classifier assumes a clear reference obtained during pre-roll. Two of the eight one-thread traces never deliver a source from slot zero. These results therefore depend on a warmed-up visual memory and do not evaluate a cold start.

Each world has 32 pairs of 128-step episodes. The two members share the same clock, visibility and commands after different initial focus bindings. Each trace serves four pairs. The event-driven [resume policy](../openskydive/flow/resume_model.py) receives commands and focus cues on time. Only the four launcher availability bits are delayed. They come from the [archived visual classifier](flow/reconfirm.json.gz) using the opaque reference at frame zero and local illumination with band correction thereafter. The simulator chooses the rendered state. The recorded video pixels never supply the task content.

- **Rapid** reuses the [occlusion histories](../openskydive/flow/resume_cases.py) with independently sampled visibility between scripted events and three hidden slots at resume.
- **Persistent** redraws each object's state with a per-pair probability sampled between 3% and 16% per slot. A redraw enables it with probability 72%. Resume hides all objects for three slots.
- **Variable** uses the same persistence process on a separate draw and hides objects for zero to seven slots at resume.

All six filters feed the same occlusion-trained policy within a seed. **Last** keeps the most recent arrival. **Newest** keeps the greatest source time seen so far. All remaining filters start from Newest. **TTL32** expires evidence older than 32 ms. **Boundary** suppresses observations drawn before the start of the latest resume slot. A late packet from before that boundary cannot reopen the gate. Other commands do not reset it.

**GRU** shares a 12-unit recurrent head across objects with separate state per object. It sees the delivered bit, whether any observation exists, whether the selected source changed, and the immediate resume pulse. **Timed** adds source age and signed source time relative to the latest resume. Both use the same six input channels with the two timing values zeroed in GRU. Both can only suppress a positive bit, keeping it at predicted availability ≥ 0.8. Each head trains for 400 Adam updates on 384 synthetic pairs of 56 steps with simulated delays and drops, supervised by current visibility. The measured clocks enter evaluation only. Even the untimed head benefits from timestamp-based source selection.

## Cost and missed opportunities

Each cell covers 8,192 decisions per seed. Lower cost is better. Each proposal while a wait was required or on the wrong target costs four, and each wait when an action was required costs one. **The 4:1 ratio is an experimental assumption.** Waiting forever costs one per required action and is derived from the archived counts. There were no wrong-target proposals on actionable frames. Triples follow seeds 5191, 5192 and 5193 on the same evaluation histories. A single value holds for all seeds.

| World | Trace | Always wait | Last | Newest | TTL32 | Boundary | GRU | Timed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rapid | One | 5743 | 8613 | 8613 | 5743 | 7290 | 7291/7290/7292 | 7050/7290/7290 |
| Rapid | Four | 5743 | 8065 | 8065 | 7510 | 7413 | 7374/7394/7407 | 7207/7413/7415 |
| Rapid | Reordered | 5743 | 8228 | 8084 | 7298 | 7396 | 7371/7377/7382 | 7216/7393/7397 |
| Persistent | One | 5647 | 3693 | 3693 | 5647 | 2307 | 2309/2307/2307 | 2787/2307/2307 |
| Persistent | Four | 5647 | 1791 | 1791 | 2348 | 1107 | 1108/1108/1112 | 1155/1107/1109 |
| Persistent | Reordered | 5647 | 2555 | 1960 | 2860 | 1232 | 1237/1234/1232 | 1290/1233/1234 |
| Variable | One | 5515 | 3482 | 3482 | 5515 | 2314 | 2335/2328/2333 | 2552/2320/2319 |
| Variable | Four | 5515 | 1692 | 1692 | 2196 | 1093 | 1154/1123/1153 | 1162/1119/1109 |
| Variable | Reordered | 5515 | 2794 | 1862 | 2716 | 1230 | 1293/1275/1293 | 1309/1258/1251 |

On the rapid four-thread trace, GRU beat Boundary by 39, 19 and 6 cost units. Timed saved 206 units for seed 5191, tied for 5192 and lost two for 5193. Even the best of these results cost 1,464 more than always waiting.

On the reordered variable trace, Newest cut false proposals from 567 to 374 and misses from 526 to 366 compared with Last. Boundary reduced false proposals further to 210 but raised misses to 390. TTL32 reduced false proposals to 160 at the cost of 2,076 misses. The value of this exchange depends on the application.

Boundary also missed **every first opportunity** after resume. In the variable four-thread run, it eliminated the 123 false proposals Newest made on 160 hidden resume slots, while first-opportunity hits fell from 19/132 to 0/132. The first opportunity is the first slot with the requested object available from resume through the slot before the next command. Of 174 resumes, 42 had no such opportunity. This metric scores the current simulated state, so a stale proposal can earn credit by coincidence. Zero errors on hidden resume slots leaves other slots exposed.

## Reproduction and limits

This is open-loop replay. Proposals never alter future frames. A missed action is a missed slot, and the scores do not measure the duration of a real task or the success of a dispatched click. The source clock, immediate event stream, initial reference and object identities are supplied. A useful next test would replace the instrumented source clock with client-observable timestamps and measure the cost of requesting a fresh frame at resume.

Run from the repository root. The first command checks archive dependencies, reconstructs schedules and deterministic controls, recomputes scores, checks that learned filters only suppress observed positives, and compares decisions on identical input histories within each seed. The second also retrains the policies and heads on one CPU thread and compares the entire regenerated report.

```sh
python -B -m openskydive.flow.delivery --verify research/flow/delivery.json.gz
python -B -m openskydive.flow.delivery --verify research/flow/delivery.json.gz --refit
```
