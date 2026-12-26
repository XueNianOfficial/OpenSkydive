# Flow · Should a pending action be withdrawn when the picture changes?

[简体中文](FLOW_REVISIONS.md) · [Previous deadline study](FLOW_DEADLINES.en.md) · [Queue and scoring](../openskydive/flow/revisions.py) · [Recurrent gate](../openskydive/flow/revision_gate.py) · [Archived attempts](flow/revisions.json.gz)

**At 24 ms of simulated dispatch lag, the learned gate recovered two additional correct actions overall and avoided 5–10 false actions per seed.** Automatically revoking and retrying prevented 22 false actions but lost 12 correct actions. The newest delivered picture could already be out of date by dispatch. Which rule to prefer depends on the cost of a missed opportunity.

## What the queue can see

This replay fixes the [earlier arrival policy's outputs](flow/deadlines.json.gz). It uses synthetic task histories and four visual availability bits from archived predictions. Commands and focus arrive immediately. Eight measured video traces per Reader configuration supply page draw and Reader completion timestamps. The one-thread and four-thread traces are unchanged. A third condition injects delays and duplicates into the four-thread traces. The scene either changes rapidly, persists with a three-slot occlusion at resume, or persists with a variable zero-to-seven-slot occlusion.

Each of these nine combinations replays 32 pairs of 128 slots at 16 ms per slot. Each pair differs in initial focus. Each condition has 174 resume windows. Per seed, the pooled total is **1,566 windows, including 1,371 with an opportunity**. A target becomes available at least once in 174 rapid, 151 persistent and 132 variable windows per clock. Conditions and seeds reuse histories, so these are correlated comparisons.

A resume starts a new window. A positive proposal needs evidence drawn at or after that resume. One proposal can be pending at a time. Its due time equals proposal time plus the specified lag. The next command or episode end at or before that time cancels it, even for the same target. A new resume can start its own attempt immediately. Otherwise, the queue inspects the newest observation delivered **through the due time**, including ties. A contradiction requires a strictly newer source that no longer shows the proposed target.

- **Keep** ignores visual contradictions and respects cancellation.
- **Veto** withdraws a contradicted proposal and stops for that resume.
- **Retry** withdraws it and can try again on a positive decision strictly after the deadline. Every retry incurs the full lag.
- **Learned** follows Retry only when the predicted probability of availability at dispatch is below 0.5. It consults the predictor only on a live contradiction.

Each proposal log preserves episode index, resume time, proposal time, source time, action and disposition. All times use integer microseconds. Offline scoring checks the target at simulated dispatch. A false action occurs when the target is unavailable. No run selected a wrong target on an actionable frame. A miss is any opportunity without a correct dispatch, including a premature false action. Deadline hits count successes from the first actual availability in the window.

## Main comparison at 24 ms

Triples follow seeds 5191, 5192 and 5193. A single value applies to all three. First withdrawals count affected windows, while attempts include retries. The final two rows are exploratory controls.

| Rule | Attempts | First withdrawals | Cancelled | Correct | False | Misses | Within 60 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep | 1273 | 0 | 135 | 959 | 179 | 412 | 571 |
| Veto | 1273 | 100 | 135 | 893 | 145 | 478 | 516 |
| Retry | 1365 | 100 | 145 | 947 | 157 | 424 | 516 |
| Learned | 1276/1276/1283 | 5/8/12 | 136/136/138 | 961 | 174/171/169 | 410 | 571/571/570 |
| Reset | 1365 | 100 | 145 | 947 | 157 | 424 | 516 |
| Untimed | 1276/1274/1287 | 5/3/24 | 136/136/139 | 961/959/960 | 174/176/161 | 410/412/411 | 571/571/567 |

Of the 100 first proposals Retry withdrew, **66 would have succeeded**. Of these, 43 still succeeded, 11 became errors and 12 ended without dispatch. Of the other 34, 11 became correct, one remained wrong and 22 stopped. In total, 79 windows retried and the queue withdrew 116 attempts. Under the previous illustrative cost of four per false action and one per missed opportunity, Retry scored 1,052 against 1,128 for Keep and 1,106/1,094/1,086 for Learned. Lower is better under that assumption.

### A retry that turned a success into an error

In rapid/four, Retry reduced false actions from 37 to 33 but cut correct dispatches from 115 to 109 and 60 ms hits from 106 to 74. Six originally correct proposals became errors. Among withdrawn windows eventually dispatched, the extra wait was 32.58/67.76 ms at p50/p95.

In zero-based episode 7, the task resumed at 1,840 ms. The policy proposed object 3 at 1,915.438 ms. The latest observation by the deadline arrived at 1,936.311 ms and showed the object absent. Its source was drawn at 1,915.200 ms. By the original dispatch time of 1,939.438 ms, the object was available again. Retry withdrew the proposal, tried again at 1,947.297 ms and dispatched at 1,971.297 ms when the object was unavailable. Only the scorer sees those dispatch-time states.

## Memory, clocks and sensitivity

The gate shares a 16-unit GRU across objects, each with its own state. Inputs are the object's bit, mean availability, evidence validity, source age, interval since the previous decision and resume pulse. Remaining time to dispatch enters only the readout. The model can therefore answer different deadline queries without changing its history. Replay batches possible contradictions from Retry and uses only the predictions reached by each learned path.

Each variant trained separately for 320 updates on 384 synthetic pairs of 56 slots. Training simulated transport delays and drops, then sampled a prediction horizon of 0–48 ms at each step. Both positive and negative observations received supervision. Training and scoring use future availability as a label. No such label enters the queue.

**Reset** trains and evaluates a single independent GRU step at each observation. Its attempt logs matched Retry throughout. **Untimed** removes age, interval and remaining delay while retaining source ordering and the scheduler. It matched Learned's pooled counts on seed 5191 at 24 ms and varied substantially on the other seeds. These controls suggest history matters for selective withdrawal. They do not establish a consistent advantage for explicit timing features.

| Dispatch lag | Keep correct / false | Veto correct / false | Retry correct / false | Learned correct by seed | Learned false by seed |
|---|---:|---:|---:|---:|---:|
| 0 ms | 1071 / 202 | 1071 / 202 | 1071 / 202 | 1071 | 202 |
| 8 ms | 1055 / 188 | 1055 / 188 | 1055 / 188 | 1055 | 188 |
| 48 ms | 843 / 170 | 774 / 98 | 817 / 118 | 843/845/847 | 163/140/132 |

At 0 and 8 ms no eligible contradiction triggered a withdrawal. All six variants agreed. Correct dispatches within 30 ms fell from 488 to 125, then to zero at both 24 and 48 ms. At 48 ms none met 60 ms either. Adding a delay to allow more observations would consume the same deadline budget.

## Reproduction and limits

This is open-loop replay with instrumented source timestamps. A simulated dispatch never changes subsequent observations. The lag is a parameter. The study measures no wall-clock inference time, OS dispatch or real desktop effects and changes no default route.

The first command reconstructs the queues and scores using stored probabilities. The second also refits all three gate variants on one CPU thread. Both reuse the earlier policy outputs.

```sh
python -B -m openskydive.flow.revisions --verify research/flow/revisions.json.gz
python -B -m openskydive.flow.revisions --verify research/flow/revisions.json.gz --refit
```
