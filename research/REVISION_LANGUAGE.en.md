# L1 · Revising a drag while language inference runs

[中文](REVISION_LANGUAGE.md) · [Protocol](REVISION_LANGUAGE_REGISTER.zh-CN.md) · [Independent replay](REVISION_EVAL_LANGUAGE.en.md) · [Counts](revision_evidence/language/rates.csv)

**Waiting for the new instruction improved complete eight-branch success from 32/80 to 51/80 Chinese requests.** Waiting also lost time. Of the 32 requests that kept the original destination, only 17 still passed all branches, down from 32.

The synthetic editor starts with a duplicate held midway. A frozen local Qwen3.5-4B classifies an incoming Chinese request in one forward pass. The foreground policy keeps observing the screen, updating its recurrent state and tracking sent actions. While waiting for language, it either follows the old request or dispatches WAIT at every decision. Commands already in flight remain active. Neither arm moves a real mouse.

Each request runs twice, once per policy. The same result drives two serial groups of four trajectories, covering two arrival times, opposite flash orders and a possible card swap. Each group has its own controller. The route changes at the first common decision boundary that can use the answer. Scoring starts at **text arrival**. Eight correlated trajectories are a single language case.

| Outcome among 80 explicit requests | Continue | Wait |
|---|---:|---:|
| Successful branches | 352/640 | 582/640 |
| All branches successful | 32/80 | 51/80 |
| Wrong drops | 96 | 0 |
| Extra actions after hold or cancel | 634 | 0 |
| Of those, button releases | 58 | 0 |
| No required commit | 8 | 42 |
| Late commit | 2 | 16 |

Waiting passed 320/320 at tick 2 and 262/320 at tick 4. The two runs made identical semantic choices on all 92 texts. Explicit classification reached 79/80, with 80/80 action-equivalent choices because returning to the first flash and retaining the current request coincide here. Only 5/12 ambiguous prompts received an uncertain response. The top raw token agreed with the restricted six-way choice on 184/184 calls.

Giving the measured predictions immediately yielded 640/640 in offline replay. Holding the actual decision boundaries from the continue run fixed gave 352 versus 590. Reusing those from the wait run gave 334 versus 582. These comparisons isolate dispatch behavior under the same semantic timing.

Median / P95 was 153.37 / 178.80 ms to receive semantics, 201.55 / 205.23 ms to the first subsequent dispatch including possible WAIT, 1.87 / 6.19 ms for one four-way foreground decision and 3.62 / 9.35 ms for two serial four-way decisions including dispatch. No deadline was missed in 3,312 shared 50 ms slots. These figures describe one local setup and a closed task. They do not estimate full desktop response time.

Run this from the repository root to check the anonymized counts. The [Chinese report](REVISION_LANGUAGE.md) details the full local replay and timing prerequisites.

```text
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
```
