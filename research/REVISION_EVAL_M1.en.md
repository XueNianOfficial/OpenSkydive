# M1 results | Memory and motion under revision

[中文](REVISION_EVAL_M1.zh-CN.md) · [Design](REVISION_DESIGN.en.md) · [Simulator and outcome rules](REVISION_PROTOCOL.en.md) · [Reproduction guide](REVISION_EVAL_README.en.md)

**An explicit record of issued movement mattered more than the GRU state here.** When the request changed at tick 4 on matched screens, the complete controller passed every branch in 288/288 groups. Removing its explicit movement and send information reduced this to 118/288. Dropping the cross-tick GRU state left 288/288. Reading historical evidence became the main problem after a style change. Even true cue indices yielded only 162/288.

The agent begins with a copy already held at the center. A scripted preparation handled pickup. The four requests are to place on the first or second card that flashed, keep holding without further movement, or cancel. The agent receives a resolved request class. The experiment excludes audio processing. The original item and blue annotation are invariant under the available operations. Their survival cannot measure learned protection. All activity is confined to a synthetic editor.

## Count scenes before counting requests

Each domain contains 48 base scenes. Four histories share the same fork pixels. The same two stored frames are used for all four requests and both possible exchange conditions. Each initialization pair sees all 48 scenes. There are 4,608 outcomes, 1,152 four-request groups and 288 sixteen-branch groups. One exchange stratum contains 144 groups, one initialization has 96. Memory metrics use 576 history streams. Only the 48 scenes are independent sampling units.

| Main policy | Branches | All four | All sixteen | Stable / exchanged | Three seeds | Both events retained | Both directions correct | Wrong drops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 4608 | 1152 | 288 | 144 / 144 | 96 / 96 / 96 | 576 | 576 | 0 |
| Time | 4608 | 1152 | 288 | 144 / 144 | 96 / 96 / 96 | 576 | 576 | 0 |
| Style | 4100 | 773 | 158 | 79 / 79 | 34 / 68 / 56 | 488 | 387 | 504 |
| Joint | 4140 | 808 | 165 | 82 / 83 | 26 / 82 / 57 | 495 | 406 | 460 |

Across training, development and the four held-out distributions, 3,712 complete RGB histories were distinct. All 36 tested matched layouts and all 32 time-shift layouts occur in training. Both style-shift domains have zero of 33 layouts in training. The style intervention changes color and position together. The two-frame-duration variant reuses the underlying scenes and has separate memory training.

## Which pairs are useful?

All tables below show groups passing every one of sixteen branches, out of 288. The main learned score combines pair value and frame potential. The two individual components are trained separately for the pair and additive comparisons. Direct supervision identifies actual cue frames. The gap heuristic additionally avoids adjacent frames. The training proxy abstains from placing when it cannot see two distinct event marks, making pair utility non-additive by construction. A simple ranking can still identify a good pair. The first four methods saturate the matched single-image task.

| Method | Matched | Time | Style | Joint |
| --- | ---: | ---: | ---: | ---: |
| learned | 288 | 288 | 158 | 165 |
| pair | 288 | 288 | 62 | 48 |
| additive | 288 | 288 | 132 | 128 |
| direct | 288 | 288 | 162 | 177 |
| gap | 276 | 126 | 156 | 45 |
| recent | 0 | 0 | 0 | 0 |
| periodic | 0 | 0 | 0 | 0 |
| time | 0 | 0 | 0 | 0 |
| random | 0 | 0 | 0 | 0 |
| change | 0 | 0 | 0 | 0 |
| pixel | 288 | 288 | 162 | 177 |
| full | 288 | 288 | 108 | 104 |
| privileged | 288 | 288 | 162 | 177 |
| visible_read | 288 | 288 | 287 | 286 |
| constant | 0 | 0 | 0 | 0 |

The pixel method chooses images using this editor's marker convention. The full method stores all 24 frames. The privileged method gets both actual cue indices. All three still use the learned historical reader. The visible_read variant uses pixel rules for both selection and reading, then passes the answer to the same learned controller. The constant variant always answers initial left. It achieves 3,456/4,608 matched individual successes and zero fully correct groups. Recent, periodic, time-based and fixed random selectors also score zero complete groups. Random priorities were fixed for a single draw.

With a style change the main writer retained both cues in 488/576 histories, and both answers were correct in 387/576. True indices only increased the strict count from 158 to 162. A rule-based reader on visible cues brought it up to 287. A separate fully rule-based controller verified solvability on all 12,288 reference trials.

### Each event lasts two frames

| Method | Matched | Time | Style | Joint |
| --- | ---: | ---: | ---: | ---: |
| learned | 288 | 288 | 60 | 48 |
| pair | 176 | 180 | 48 | 48 |
| additive | 54 | 52 | 0 | 2 |
| direct | 6 | 26 | 2 | 0 |
| gap | 288 | 256 | 196 | 159 |
| pixel | 288 | 288 | 194 | 199 |

The learned score ties the gap heuristic on matched scenes. With a timing shift it gains 11.11 percentage points over gap, with a 95% paired percentile interval of 4.86 to 18.06. Style changes reverse the result to −47.22 points, interval −52.08 to −42.36. The joint shift gives −38.54 points, interval −46.53 to −30.90. M2 tests varying event durations separately.

## What happens while commands are in flight?

The suffixes t2, t4 and t8 mean that the initial request was to use the first flash, followed by one of four requests at the stated tick. At tick 4 at least one initial movement has settled. Previously issued commands due at that tick settle before the updated request and before a new action. The raw controller removes protocol interlocks. The no_queue ablation removes explicit movement and send information. The no_recurrence variant stops propagation of the GRU state. The double ablation removes both. Other state, including the initial visual reference and previous commitment, can still be available.

| Method | Matched | Time | Style | Joint |
| --- | ---: | ---: | ---: | ---: |
| learned | 288 | 288 | 158 | 165 |
| raw | 288 | 288 | 158 | 165 |
| no_queue | 222 | 238 | 58 | 57 |
| no_recurrence | 288 | 288 | 158 | 165 |
| double | 33 | 54 | 39 | 22 |
| learned_t2 | 288 | 288 | 157 | 165 |
| learned_t4 | 288 | 288 | 157 | 165 |
| raw_t4 | 288 | 288 | 157 | 165 |
| no_queue_t4 | 118 | 108 | 16 | 18 |
| no_recurrence_t4 | 288 | 288 | 157 | 165 |
| double_t4 | 0 | 6 | 16 | 4 |
| learned_t8 | 66 | 81 | 46 | 41 |

On matched screens the complete controller gains 22.92 percentage points over no_queue, interval 16.32 to 28.82. At tick 4 the gain is 59.03 points, interval 51.39 to 66.67. At that receipt there were 4,608 earlier commands settling on the same tick and 5,568 more scheduled to settle later. Those commands remained in force. Interlocks did not change the primary matched actions at baseline, t2 or t4. The explicitly tested raw variants for baseline and t4 passed all groups. These conditions do not establish the safety of unguarded deployment.

### Remaining physical options at tick 8

Matched tick-8 trials delivered 2,724/4,608 accepted outcomes and 66/288 complete groups. This includes 1,152 successful repeats of the original request. The table below describes the other 3,456 branches. Switching to the second reference requires a new release even when the same card flashed twice. Whether a person would accept an earlier equivalent placement is outside the scoring rule.

| Distribution | Already took effect | Committed in flight | Still held but too far | Reachable | Successful | Reachable failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 1008 | 720 | 156 | 1572 | 1572 | 0 |
| Time | 1044 | 684 | 126 | 1602 | 1602 | 0 |
| Style | 1332 | 396 | 149 | 1579 | 1533 | 46 |
| Joint | 984 | 744 | 130 | 1598 | 1525 | 73 |

This post-hoc diagnostic conditions on the actual issued prefix. By tick 8, both exchanges and the permission gate are observable. Apply old movements in order to project the remaining offset. Earliest possible landing is tick 8 plus remaining movement distance in steps plus actuator lag. Landing after tick 16 misses the deadline. Holding requires no further commands. Cancellation requires one cancel. A prior release cannot be withdrawn. The controller never receives this hindsight analysis and no failures were removed.

At tick 8, matched hold and cancel each achieved 576/1,152. No illegal new action or new release was issued after those requests. Their failures came from earlier commitments. On matched screens the controller completed every request that was still physically reachable. A change earlier in the path or in commitment timing would be needed to raise that ceiling. Under the joint shift, 73 failures were still physically recoverable.

## Audit and service times

The frozen evaluation lock has SHA-256 3086ec65cebe0047aae6f62435c001b2969ed8704da45adcb700b011dff269f0. It covers 18 checkpoints, eight code files, three study documents and the fixed parameters. The main policy and every revision branch had independent control runs. Across 589,824 scores there were 183,702 actual controller executions and 406,122 action-path reuses under a proven identical discrete input and environment. Every target received its own physical verdict. All 26,496 prespecified audit reruns and 768 single-example checks agreed. An independent pass then regenerated the physical ledger for every one of the 589,824 outcomes. The rule-based references are counted separately.

For a single warmed development stream on two CPU threads, median / 95th-percentile times were 1.44 / 1.95 ms for 352 writes, 1.70 / 2.17 ms for 16 reads, 0.64 / 0.93 ms for 256 controller steps, and 2.54 / 3.08 ms for a read plus the first step. This excludes capture, language processing and actual input delivery. The simulation tick is a separate 50 ms interval. Pairing resamples 48 scenario clusters 2,000 times using seed 29122026. Intervals address this sample of scenes and have no adjustment for multiple comparisons.

[Counts](revision_evidence/m1/compact.csv) · [Paired effects](revision_evidence/m1/paired.csv) · [Commands](revision_evidence/m1/commands.csv) · [Lag strata](revision_evidence/m1/lag.csv) · [Reachability](revision_evidence/m1/late.csv) · [Masks](revision_evidence/m1/masks.csv.gz)
