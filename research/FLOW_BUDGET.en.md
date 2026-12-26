# Flow · Can the policy keep up with incoming frames?

[简体中文](FLOW_BUDGET.md) · [Previous deadline study](FLOW_DEADLINES.en.md) · [Worker queue](../openskydive/flow/budget_queue.py) · [Proposal checks](../openskydive/flow/budget_actions.py) · [Replay](../openskydive/flow/budget.py) · [Archived results](flow/budget.json.gz) · [Command-time precomputation](FLOW_PRECOMPUTE.en.md)

**With 16 ms per recurrent update, replacing pending visual jobs raised correct simulated dispatches from 362 to 941 of 1,371 opportunities.** Giving commands priority cut their queue wait further but yielded 940 correct dispatches. None of the three queues met a 30 ms deadline in this condition.

## Timing model

The replay uses synthetic tasks and [archived visual predictions](flow/reconfirm.json.gz). The one-thread and four-thread Reader runs supply measured page draw and Reader completion times. A third clock injects delays and retransmissions into the four-thread traces. An optional 4 ms publication delay shifts every completion before scheduling. Source times and command onsets stay fixed. A command or an advance in the newest available source triggers an update. Simultaneous arrivals share one update.

A single simulated worker takes 0, 8, 16 or 24 ms per update. A running job always finishes with its original input. Arrivals at the exact completion time enter the queue before the worker selects another job. All modes preserve command order.

- **FIFO** processes every arrival.
- **Latest** replaces a pending visual job at the back of the queue when a newer visual job arrives.
- **Interrupt** also removes that pending visual job when a command arrives.

The recurrent policy runs on the retained input sequence. Dropping an update changes subsequent memory. The policy receives no service-time input. Each resume can release one positive proposal using a visible target from a source drawn at or after that resume. A new command invalidates pending results immediately, even if the worker has yet to process the command. Results finishing at or after that boundary or the 2,048 ms episode end count as stale candidates. The queue drains for accounting. A released proposal incurs **another 8 ms** before dispatch, with a second cancellation check at the same boundaries.

## Results at 16 ms per update

Each of three scene dynamics (rapid change, persistent objects and variable occlusion) runs on all three delivery clocks. Each condition contains 32 pairs of 128-slot histories and 174 resumes. The pooled total per seed is 1,566 windows, including 1,371 where the requested object becomes available. Seeds 5191, 5192 and 5193 produced identical archived groups on the same histories. The tables count each condition once.

With zero added publication delay there were 79,224 arrivals, including 6,768 command updates. Stale counts refer to eligible job results before a first proposal. Several may belong to one resume. Cancelled counts refer to released proposals.

| Queue | Dropped | Stale | Released | Cancelled | Correct | False | Missed | Correct within 60 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FIFO | 0 | 6377 | 469 | 21 | 362 | 86 | 1009 | 0 |
| Latest | 15408 | 123 | 1164 | 51 | 941 | 172 | 430 | 370 |
| Interrupt | 15456 | 78 | 1166 | 53 | 940 | 173 | 431 | 374 |

A false dispatch occurs when the requested target is unavailable. No dispatch chose a wrong target on an actionable frame. A miss counts any opportunity without a correct dispatch. Deadlines start at the first actual target availability in that window. FIFO's lower false count came with 579 fewer successes than Latest.

The four-thread traces produced 11,704 arrivals per scene. Command queue wait p50/p95 was **364.39/908.42 ms** under FIFO, **15.13/28.39 ms** under Latest and **7.87/15.13 ms** under Interrupt. This measures arrival to service start and includes the final drain. On the one-thread traces, all three policies processed the same 5,176 updates per scene without dropping any.

### When the faster result failed

On rapid/four, Latest achieved 111 correct and 33 false dispatches. Interrupt achieved 110 and 34. In zero-based episode 24, a resume arrived at 1,824 ms. Interrupt selected object 2 from a frame drawn at 1,878.8 ms, finished at 1,919.134 ms and dispatched at 1,927.134 ms. The object had become unavailable at 1,920 ms. Latest used a frame drawn at 1,945.4 ms and dispatched at 1,997.695 ms, when the object was available again. Only offline scoring used that availability timeline.

## Sensitivity to service and publication delay

Cells show correct / false dispatches with the same 8 ms dispatch lag. The zero-service, zero-publication case reproduces the [earlier arrival policy](flow/deadlines.json.gz), including raw actions and proposals.

| Service ms | Added publication ms | FIFO | Latest | Interrupt |
|---:|---:|---:|---:|---:|
| 0 | 0 | 1055 / 188 | 1055 / 188 | 1055 / 188 |
| 8 | 0 | 1007 / 193 | 1007 / 193 | 1007 / 193 |
| 16 | 0 | 362 / 86 | 941 / 172 | 940 / 173 |
| 24 | 0 | 236 / 52 | 849 / 178 | 850 / 179 |
| 0 | 4 | 1020 / 194 | 1020 / 194 | 1020 / 194 |
| 8 | 4 | 978 / 193 | 978 / 193 | 978 / 193 |
| 16 | 4 | 348 / 84 | 915 / 180 | 907 / 183 |
| 24 | 4 | 232 / 47 | 834 / 176 | 832 / 178 |

Even with instant service, adding 4 ms before publication cut 30 ms hits from 125 to six. Every positive service budget yielded zero 30 ms hits. Delaying publication also changed which frames arrived before the episode ended, reducing the pooled arrival count to 79,008.

## Reproduction and scope

The replay assumes instrumented source timestamps, immediate command invalidation and constant service costs. It measures no wall-clock inference or OS input latency. No real actions were sent, no feedback changed later observations and no default scheduling behavior changed.

From the repository root, the first command reconstructs the queues and scores using stored actions. The second also refits the policies on one CPU thread and compares the regenerated archive contents.

```sh
python -B -m openskydive.flow.budget --verify research/flow/budget.json.gz
python -B -m openskydive.flow.budget --verify research/flow/budget.json.gz --refit
```
