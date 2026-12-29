# L2 · Three instructions during one drag

[中文](REVISION_LANGUAGE_BURST.md) · [Protocol](REVISION_LANGUAGE_BURST_REGISTER.zh-CN.md) · [Counts](revision_evidence/language_burst/counts.json) · [Intermediate requests](revision_evidence/language_burst/intermediate_windows.json)

**Under rapid replacement, serving the newest message first cut median time to receive the final intent from 354 to about 200 ms.** Dropping superseded work saved one third of the calls. Serving every message in newest-first order produced a similar response time.

One non-preemptive Qwen3.5-4B worker classified complete replacement instructions in a synthetic editor. Each script used three distinct instructions drawn from first flash, second flash, hold and cancel. All 24 permutations ran in both schedules under each queue policy. Four trajectories shared one language service in each run. The foreground updated every 50 ms, sent WAIT while pending and accepted only the current version. Previously dispatched actions remained in flight. All 144 final classifications were correct. No stale response was adopted, and no control slot missed its 50 ms deadline.

| Message spacing and queue | Inferences | Final intent adopted | All four passed | Passing branches | Final intent median / P95 ms |
|---|---:|---:|---:|---:|---:|
| 50 ms, FIFO | 72 | 24/24 | 12/24 | 64/96 | 353.52 / 386.96 |
| 50 ms, merge pending | 48 | 24/24 | 17/24 | 82/96 | 199.25 / 228.90 |
| 50 ms, newest first, keep all | 72 | 24/24 | 16/24 | 80/96 | 199.70 / 224.28 |
| 250 ms, FIFO | 72 | 24/24 | 4/24 | 16/96 | 151.36 / 162.61 |
| 250 ms, merge pending | 72 | 23/24 | 4/24 | 16/96 | 153.56 / 167.82 |
| 250 ms, newest first, keep all | 72 | 24/24 | 5/24 | 20/96 | 151.11 / 162.31 |

Passes require correct final classification, actual adoption before the final dispatch deadline and a successful physical outcome. The dense merge strategy gained five full scripts over FIFO with no losses. Compared with newest-first processing of all jobs, it won two and lost one. These are 24 paired scripts built from four fixed phrases.

With the wider spacing, the last instruction arrived only 250 ms before the deadline. Each policy had already authorized a correct irreversible action in 48/96 trajectories. Of these, 28, 28 and 32 respectively had taken effect, leaving 20, 20 and 16 in flight. The three policies succeeded on 16, 16 and 20 of the 48 jointly reversible trajectories. All final placement requests failed. One final message in the merge arm was still computing at the deadline.

An independent check covered both intermediate instruction intervals. Every arm had 48 hold and 48 cancel windows per schedule, with no new unauthorized action. In the dense schedule **every intermediate cancellation was superseded before ESC could be sent**. In the spaced schedule all 48 sent ESC. Commands issued earlier still took effect. These rules allow a new complete instruction to replace the last one. They provide no guarantee for an unconditional emergency stop, a reference to a skipped message or an incremental edit.

Run the standard-library check at repository root to reconstruct the counts from the [anonymous command table](revision_evidence/language_burst/dispatch.csv.gz).

```text
python -m openskydive.revision_memory.language_burst_compact
```
