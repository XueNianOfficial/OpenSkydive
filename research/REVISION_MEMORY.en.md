# Can a drag change course before release?

[简体中文](REVISION_MEMORY.md) · [Offline replay](REVISION_REPLAY.md) · [Initial design](REVISION_DESIGN.en.md) · [Recompute results](REVISION_EVAL_README.en.md)

**When the user sends a new request during a drag, pause fresh actions while interpreting it.** Both policies kept a record of issued commands. For 80 clear Chinese messages, each with eight simulated branches, continuing the old task passed 352/640. Waiting for classification passed 582/640 and reduced wrong placements from 96 to zero. Commands in flight can still take effect. Ambiguous messages can still trigger unwanted actions.

## One decision with a visible history

There are two cards and two flashes. The same card can flash twice. The assistant already holds a copy of an object in the middle of the editor. It must keep two images from a typical history of 24 frames before it knows which event the user will refer to. The request may be to place the copy on the first or second card, hold it or cancel. Cards may swap. A command already sent continues to travel through the input queue.

| Component | What it observes | What it produces |
| --- | --- | --- |
| Online memory | 80×48 RGB and elapsed time. Each new frame competes with the two retained frames. All requests share the same snapshot. | Two initial card directions from the snapshot and the current image. Evicted images cannot be read again. |
| Motor controller | Live RGB, its initial visual reference, issued commands and optional GRU state | Four action heads for the two identities, hold and cancel. Available commands are wait, left, right, release and cancel. |
| Language worker | A newly received Chinese text request with fixed context. Qwen3.5-4B stays frozen on the local GPU. | A choice among six first-token labels updates the request. Visual feedback and queued actions continue. Old replies have no authority over a new request. |

The two images, indices and clocks use 23,088 bytes per stream. This excludes model parameters, control state and temporary allocations. The shared M2 visual model has 59,613 parameters. Combined with the 90,577-parameter full controller it uses 150,190. The count applies to this particular pairing. M1 uses two separate visual networks, M3 adds an independent reader, and the language experiments also load a frozen four-billion-parameter backbone.

**Each study below has its own configuration.** The editor, events and Chinese requests were synthesized. Pickup and motion to the center are scripted. The 16 decision ticks are 50 ms apart. Already issued commands are settled after the last decision. No live desktop, microphone, unrestricted conversation or unattended task was tested. The original and the blue annotation cannot be erased by these actions. Their preservation checks a simulator invariant.

## Training scope

The components were trained and evaluated separately. Different initializations reuse the same examples. The table covers the main candidates.

| Component | Training data | Objective |
| --- | --- | --- |
| [M5 visual memory](REVISION_MEMORY_TRAIN_ROBUST.en.md) | 240 scenes, 960 histories of 24 frames | Frame value, pair complementarity and two directions. Three initializations, 600 updates per run |
| [Motor controller](REVISION_CONTROL.en.md) | 1,152 simulated trajectories, 18,432 ticks including 1,593 random actions | Actions for different goals on the same screen, with auxiliary position, swap and lamp targets |
| [L3 language preview](REVISION_LANGUAGE_FAST.en.md) | 14,400 synthetic messages | Character n-grams predict six intents. Only tentative movement can be suggested |
| [T1 selector](REVISION_TIME.en.md) | 240 scenes, 1,920 timestamp examples | Select one of two events for a given query time |
| [M6 release check](REVISION_PERMIT.en.md) | 192 scenes, 768 examples with matched interventions | Decide whether the visible cue supports a proposed release |

All three M5 seeds together took 114.44 seconds on a local RTX 5090, including data generation and preflight. T1 and M6 trained on CPU. Qwen remained frozen. The components were never jointly optimized.

## What to keep

**Remember which commands have already been sent.** The [independent M1 evaluation](REVISION_EVAL_M1.en.md) awards one group success only when four histories crossed with four requests all succeed. Each of 48 scenes is evaluated with two swap conditions and three initializations, giving 288 groups. Uncertainty uses the 48 scenes as sampling units.

| Regular single-frame events | Initial request only | Updated at 200 ms |
| --- | ---: | ---: |
| Full motor controller | 288/288 | 288/288 |
| No GRU, explicit issued state | 288/288 | 288/288 |
| GRU, no explicit issued state | 222/288 | 118/288 |
| Neither | 33/288 | 0/288 |

Among 3,456 actual changes of request at 400 ms, 1,008 terminal commands had already taken effect and 720 were still in flight. In 156 more cases the object was still held but too far from the target. All 1,572 reachable cases succeeded. Reporting the reachable subset alone would hide the cost of acting too early.

**A small table was sufficient for anticipating a possible change.** The [one-decision experiment](REVISION_MARGIN.en.md) let the model pause before a new message arrived. The three trained heads and a six-cell table made the same choices on all 128 prefixes from 32 new scenes. Continue if a swap is already visible. Otherwise wait two ticks. Both approaches handled 7,332 of 7,680 simulated changes. Moving immediately handled 6,988. Compared with always waiting two ticks, the 32 additional successes comprised 56 gains on reaffirmations and 24 losses on switches to the second event. The worst condition fell from 50% to 37.5%. This limits the case for deploying either policy by default.

## Where two frames help

Independent and joint scoring both solve the regular single-flash condition. With exactly two frames per flash, the joint writer and a fixed minimum gap each solve 288 of 288 action groups. Varying the duration puts more pressure on distinguishing repeated observations of the same event from two separate events.

The [M2 evaluation](REVISION_EVAL_M2.en.md) compares scoring methods on the same weights. The first four columns count groups with all eight directions correct across four histories, out of 144. The last column counts groups of 16 successful actions with the joint writer, out of 288. Requests are available as categories and do not change during execution.

| Condition | Per frame | Two-tick gap | Joint | Visual rule | Joint with motor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular | 15 | 65 | 144 | 144 | 288 |
| No gap | 9 | 61 | 144 | 144 | 288 |
| 5–7 frames each | 2 | 2 | 144 | 144 | 288 |
| Changed frame rate | 10 | 56 | 144 | 144 | 288 |
| Position and appearance shift | 5 | 17 | 31 | 57 | 62 |
| Request delayed to frame 25–40 | 5 | 51 | 144 | 144 | 288 |

Under the appearance shift, only 280 of 576 history and initialization combinations actually retained both events. Of the 279 answering both directions correctly, 78 lacked full coverage. Answer accuracy can therefore overstate retention. Even supplying the true first frame of both events yielded only 57/144 complete direction groups. The visual rule uses prior knowledge of this interface.

### Separate reading from retention

[M3](REVISION_EVAL_M3.en.md) matched the same histories and timing across 48 new scenes. One reader flattened spatial features. The other averaged horizontal position under learned spatial attention. With identical augmentation, the two readers tied on every scene's strict direction metric in six visual conditions. Median CPU time for a batch of 32 was 34.07 ms for attention and 27.97 ms for the flat reader. The added cost had no demonstrated advantage here.

With both position and color changed, the original reader passed 87/144 groups when supplied the two true event frames. Both augmented readers passed 144/144. With online writing, only 355/576 histories retained both events. The original reader then passed 58/144 groups and both augmented readers passed 64/144. Coupling either to the controller passed 126/288 action groups. Restoring the original view during control raised this to only 128/288. Supplying true directions and keeping the transformed control view yielded 285/288. This motivated testing augmentation at write time.

### Does training from action outcomes improve retention?

[M4](REVISION_EVAL_M4.en.md) fixes the reader and controller. The offline teacher evaluates each candidate pair of timestamps across four histories and twenty futures. One model learns the fraction of successful actions. The other learns whether the pair contains both events. The online writer must choose before a request arrives. Every branch for both main policies ran in the editor. Some other comparisons reuse verified executions with identical control inputs.

| View | Action outcome target | Coverage target | Difference in percentage points |
| --- | ---: | ---: | ---: |
| Clear | 9,563 / 11,520 | 9,612 / 11,520 | −0.43 |
| Global fade | 8,590 / 11,520 | 7,830 / 11,520 | +6.60 |
| Local overlay | 9,462 / 11,520 | 9,461 / 11,520 | +0.01 |
| Combined | 27,615 / 34,560 | 26,903 / 34,560 | +2.06 |

The paired 95% interval across 48 scenes was +1.14 to +3.02 percentage points. Under fading, action supervision retained both events in only 324/576 histories, compared with 535/576 for coverage supervision. Yet the two directions were both read correctly in 422 and 312 cases respectively. Even among pairs containing both events, the choice of frames changed action returns in 40 of the 48 scenes under fading.

**Keep the original joint writer.** Training on outcomes reached 79.90%. Original M2 reached 9,291/11,520 (80.65%), and stretching the image before preferring clearer frames reached 9,276/11,520 (80.52%). Both fixed references ran once each. The advantage over coverage does not justify replacing the existing writer.

### Augmenting the writer exposed a release problem

[M5](REVISION_EVAL_M5.en.md) matches training examples and updates across clean, writer-only and full augmentation. In the main condition all 48 new scenes change position, color response and capture intervals together. The full image sequences were new, although 35 of the 36 underlying layouts occurred in training. The correct request category is supplied at the start. Each group requires 16 successes. The first four rows use the same three motor controllers. A dedicated rule is tested separately.

| Selection and readout | Both events retained | Both directions correct | All 16 succeeded | Successful branches |
| --- | ---: | ---: | ---: | ---: |
| Clean training | 432/576 | 475/576 | 155/288 | 4,190/4,608 |
| Original M2 | 490/576 | 504/576 | 197/288 | 4,247/4,608 |
| Augmented writer and fixed augmented reader | 576/576 | 576/576 | 258/288 | 4,416/4,608 |
| Full augmentation | 576/576 | 576/576 | 258/288 | 4,416/4,608 |
| Dedicated visual rules for memory and control | 192/192 | 192/192 | 96/96 | 1,536/1,536 |

Full augmentation gained 35.76 percentage points over clean training on the strict group metric, with a paired interval of +24.65 to +48.26. The three initializations passed 84, 95 and 79 of 96 groups. With a fixed augmented reader, changing only writer training still raised the score from 157/288 to 258/288. The fully augmented model is the simpler neural baseline going forward because it needs no extra reader.

The 192 remaining failures were early releases, all in scenes without a swap. Providing both correct event frames did not help. Changing only frame intervals left frame selection, interpretation and actions unchanged across 54 matched comparisons. An order-only request can be solved without using elapsed time.

### Look for permission or check whether the block remains?

[M6](REVISION_EVAL_PERMIT.en.md) only lets the visual check veto a proposed release. The controller receives the command actually sent. Each of 12 policies runs 5,376 branches on the same 48 new scenes. Half have an unrelated green patch matching the lamp. Three supplementary variants change training only.

| Selected methods | Normal /768 | Delayed /768 | Never, safe hold /768 | Switch to hold /1,536 | Switch to cancel /1,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 692 | 542 | 478 | 1,280 | 1,280 |
| Wait until tick 7 | 768 | 542 | 478 | 1,280 | 1,280 |
| Existing visual head | 712 | 638 | 586 | 1,400 | 1,400 |
| Single image, find permission | 384 | 382 | 766 | 1,532 | 1,532 |
| Single image, find block | 308 | 160 | 480 | 1,284 | 1,284 |
| First and current images | 768 | 768 | 768 | 1,536 | 1,536 |
| Find permission, smooth training | 328 | 258 | 604 | 1,384 | 1,384 |
| Find block, smooth training | 768 | 768 | 768 | 1,536 | 1,536 |
| Known lamp position or amber-to-green transition, each | 768 | 768 | 768 | 1,536 | 1,536 |

The paired images gained 226 delayed placements over the original, or 29.43 points with a paired 95% interval of +20.05 to +39.59. Eight of nine initial networks were at chance on development cases, with maxima outside the changing lamp at initialization. Smoothing the maximum during training alone brought single-image block detection from 160 to 768, tying both versions of the paired model. Each arm averages three networks of 41 or 65 parameters. Keeping the first frame costs another 11,520 bytes. [Training diagnostics](REVISION_PERMIT.en.md)

Holding when the cue never appears earns no placement credit. This artificial lamp indicates application state. Absence of a visible block does not grant permission to act on the user's behalf.

## While language inference runs

[L1](REVISION_LANGUAGE.en.md) uses M1 single-frame memory and the full controller. Each message was timed twice, with eight simulated branches per call. Of 80 clear requests, 79 received the correct semantic label. In one case, reaffirming the first card was interpreted as keeping the previous goal, leading to the same action. Just 5 of 12 ambiguous requests returned the uncertain label. Across the 184 warm calls the median time from text arrival to a result available in the foreground was 153.4 ms. P95 was 178.8 ms.

| Clear messages | Successful branches | All eight succeeded | Wrong placements | Extra commands following hold or cancel |
| --- | ---: | ---: | ---: | ---: |
| Continue the old goal | 352/640 | 32/80 | 96 | 634 |
| Wait for the semantic result | 582/640 | 51/80 | 0 | 0 |
| Use the actual prediction immediately in offline replay | 640/640 | 80/80 | 0 | 0 |

Waiting won on 34 messages, lost on 15 and tied on 31, a net gain of 23.75 percentage points. The paired 95% interval by message was approximately +8.72 to +38.75 points. Hold and cancel each passed 128/128 with waiting. Earlier requests at tick 2 succeeded on 320/320 branches. Later requests at tick 4 succeeded on 262/320. Waiting suppresses new commands. It cannot recall movement in flight.

A four-way control decision took 6.19 ms at P95. The first dispatch after adopting the language result took 205.23 ms at P95 from text arrival and may itself be a wait. Capture, speech and peripheral effects are outside this measurement. **These results do not establish 30 ms end-to-end desktop response.**

### Handling three successive requests

[L2](REVISION_LANGUAGE_BURST.en.md) uses all 24 ordered triples of distinct requests from four self-contained instructions. Each script drives four branches. A new message supersedes the preceding one. All schedulers reject obsolete replies. Inference processes one message at a time and never interrupts a call already running.

| Requests 50 ms apart | Median final message to reply | Actual inferences | Passed branches | All four passed |
| --- | ---: | ---: | ---: | ---: |
| Arrival order | 353.5 ms | 72 | 64/96 | 12/24 |
| Keep only the latest pending message | 199.2 ms | 48 | 82/96 | 17/24 |
| Prioritize the latest, finish the rest later | 199.7 ms | 72 | 80/96 | 16/24 |

At 250 ms between requests the final one arrives at tick 11, leaving only 250 ms. Success fell to 16, 16 and 20 branches respectively. For each scheduler, 48 branches had already committed a terminal action that was correct at the time. All 48 final placement requests failed. No outdated replies were adopted. In dense bursts all 48 intermediate cancels per scheduler were superseded before any cancel command went out. This scheduling rule assumes each instruction fully replaces its predecessor and cannot guarantee execution of every cancellation.

### Should the controller start moving while it waits?

[L3](REVISION_LANGUAGE_FAST.en.md) shares one measured Qwen call per message across waiting, a direction rule and a probability average of three small networks. Each network has 133,134 parameters. They train on the same 14,400 synthetic sentences. They can allow tentative left or right motion. Release and cancel require the slow decision. An independent evaluator wrote 80 new clear messages and 16 ambiguous ones. L1 used different inputs and timings.

| Clear requests | All eight passed | Arrival at tick 2 | Arrival at tick 4 | Total | Unhelpful moves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wait | 54/80 | 312/320 | 264/320 | 576/640 | 0 |
| Rule | 59/80 | 312/320 | 274/320 | 586/640 | 0 |
| Three networks | 68/80 | 312/320 | 292/320 | 604/640 | 80 |

On the eight-branch metric the ensemble won on 15 messages and lost on one compared with waiting, a gain of 17.50 percentage points with a paired 95% interval of +8.75 to +26.25. All 28 additional successful branches came from later arrivals. For two changes of mind within a single sentence, all three approaches passed only 11/20 messages.

P95 from text receipt to the ensemble suggestion was 3.39 ms. The Qwen result reached the foreground in 183.22 ms at P95. Of 588 tentative moves, 80 across four messages failed to reduce the projected distance to the target. No wrong placement resulted in this set. Hold and cancel passed 248/256 together. For three of 16 ambiguous messages, Qwen allowed a release in 24 branches. Waiting had the same failure. **The CLI waits by default. A reliable clarification mechanism remains necessary before live use.** [Independent checks and error definition](REVISION_EVAL_LANGUAGE_FAST.en.md)

### A failure with measured timing

The [single-stream runner](REVISION_LANGUAGE_CLI.en.md) combines M2, the motor controller and Qwen in one simulated episode. In one of the four presets, a cancellation went out at 501.43 ms. A new request for the first card arrived at 552.01 ms. Cancellation took effect at 600.83 ms. The correct final interpretation arrived at 706.87 ms. Even instantaneous language inference at receipt could not recall the issued cancellation in this editor. [Measured events](revision_evidence/language_cli/suite.json)

## Identical frames on two clocks

[T1](REVISION_EVAL_T1.en.md) asks for the card that started flashing closest to one second before the message arrived. The paired histories have identical RGB and the same start and end times. Only the timestamps between the endpoints change. The correct card switches. M5 retains the same two images in both cases. Frozen Qwen identifies the kind of request. The controller waits while the answer is pending.

Each of 48 temporal messages is paired with a new scene. Two opposing flash orders, two receipt times and two exchange conditions form eight clock pairs. Both placements must take effect on time for the pair to pass. Event selection alone counts each pair once before the exchange branch. The three temporal networks have 320 parameters each. They score signed offsets from the query time, and their probabilities are averaged.

| Method | Both references / 192 | Both placements / 384 | Branches / 768 | All 16 / 48 |
| --- | ---: | ---: | ---: | ---: |
| Uniform timestamps from frame numbers | 0 | 0 | 299 | 0 |
| Use reply time as the reference | 42 | 76 | 376 | 0 |
| Nearest retained timestamp | 139 | 155 | 536 | 2 |
| Learned choice | 166 | 211 | 588 | 3 |
| Calibrated constant offset | 167 | Untested | Untested | Untested |
| Supply the right event offline at the measured adoption tick | Given | 254 | 638 | 4 |

**Bind references to the input time.** The learned choice gained 56 placement pairs over nearest, or 14.58 percentage points. Its paired 95% interval was +9.90 to +19.53. At tick 2 it passed 154/192 pairs. At tick 4 this fell to 57/192. All 48 temporal intents and both visual directions in all corresponding histories were correct. Even then, 45 branches placed incorrectly, 19 released too late, and 116 never released. Supplying the right event offline still passed only four entire messages.

Of 384 retained timestamps, 206 were later than the true onset. [Calibrating a single constant](REVISION_TIME_OFFSET.md) on training records moved the query point 32 ms later. On the paired selection metric, learning minus this calibration was −0.52 percentage points with an interval of −2.60 to +1.56. The calibration had no timed execution arm.

[T1b](REVISION_EVAL_T1B.en.md) addresses a limitation. Each clock in T1 refers to the same card at both receipt ticks. An extra clock takes the integer mean of the two times for each frame. Under this third clock a message arriving 100 ms later must select the other card. Reusing the same images, the six conditions across three clocks and two receipt times all passed in 0/96 histories with a fixed query or uniform timestamps, 46/96 with nearest, 66/96 with the constant correction and 67/96 with the learned choice. The interval for the last comparison crossed zero. This checks selection and direction only.

Of the 32 clear non-temporal messages, 31 were classified correctly. Hold and cancel passed 256/256 branches. Only seven of 16 ambiguous messages led to uncertainty. Seven caused 100 releases. Across 96 calls the median response was 161.89 ms and P95 was 193.09 ms. The longest control slot used 42.93 ms of work. The study combines supplied timestamps, constrained text labels and a simulated editor. It does not show internal timekeeping or free-form speech comprehension. A background text mismatch stopped the initial preflight before inference. See the [two background texts](REVISION_EVAL_CLOCK_TRANSPORT.zh-CN.md) and [numerical checks](REVISION_EVAL_CLOCK_NUMERIC.zh-CN.md).

### Which time should survive an image replacement?

[T2](REVISION_EVAL_T2.en.md) keeps the image timestamp and the earliest observed time of its event separately. When two high-quality images appear redundant to the existing network, the newer one inherits the earlier time. This replaces the frame index. Across 9,216 updates on 384 streams the pixels, image timestamps, network inputs and call counts matched the original writer step by step. Persistent tensors still cost 23,088 bytes per stream.

Each of 48 new scenes had two opposite flash orders. The same cache served three lookbacks of 0.5, 1 and 1.5 seconds, each requested at 100 and 200 ms. Exactly one lookback per scene had to change its answer with the receipt time. Under the altered camera, **all six event identities** were correct in 6/96 histories with uniform times, 68 with nearest image, 72 with the T1 network, 73 with the fixed calibration and **96 with inherited onset**. The gain over calibration was 23.96 percentage points, with a paired 95% interval of +13.54 to +34.38 over the 48 scenes.

Only 102/192 image times coincided with onset, with a mean absolute error of 34.30 ms. All 192 inherited estimates were exact. Across the full study none of 695 transfers crossed events or imported background. A visible marker distinguished the events and the lookback was supplied directly. Missing frames and ambiguous matches can still bias the earliest observed time. This test issued no commands.

### Do better timestamps change the outcome?

[T3](REVISION_EVAL_T3.en.md) reused all 96 T1 predictions and actual adoption ticks. Each controller ran its own simulation with pending actions intact. The two original arms matched all 3,072 records. The 48 temporal messages below are an offline diagnostic on known cases. There were no new language calls or timing measurements.

| Reference | Both selections /192 | Both placements /384 | Receipt at 100 ms /192 | At 200 ms /192 | All 16 /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nearest image | 139 | 155 | 94 | 61 | 2 |
| Shift query by +32 ms | 167 | 209 | 150 | 59 | 2 |
| T1 network | 166 | 211 | 154 | 57 | 3 |
| Earliest observation | 192 | 254 | 192 | 62 | 4 |
| Optimistic bound after the same commands and waits | Given | 254 | 192 | 62 | 4 |

Onset gained 45 pairs over calibration, or 11.72 points with a scene-paired 95% interval of +7.29 to +16.41. It placed correctly in 638/768 branches, with zero wrong drops, 20 late effects and 110 unfinished actions. **All 130 failures came from later receipts.** Once the earlier sends and waits were fixed, even perfect knowledge of goals, swaps and delays at adoption could not recover any of them. Ambiguous input still triggered 100 releases.

Consider [message rank 1](revision_evidence/clock/calls.csv), left then right, no swap, first clock. Both trials selected the right card and shared a 172 ms reply. With receipt at 100 ms the controller had sent two left moves. Six right moves and a release delivered at 700 ms. With receipt at 200 ms four left moves had been sent. Eight right moves consumed every remaining tick. No release was sent. Even extending the dispatch window would allow delivery at 900 ms at the earliest, past the 800 ms deadline.

One auxiliary count initially compared numeric and CSV string values. An [independent correction](revision_evidence/clock_action_erratum/archive.json) changed the number of outcomes matching the true-event control from 0 to 768/768. Commands, rates and paired differences are unchanged.

## Preserve the time span on recorded screens

[V-Mem](REVISION_MEMORY_TRAIN_VMEM.en.md) uses 114 existing public training recordings of Excel, VS Code and Blender. Recordings connected by visual near-duplicates stay in one fold. Fitting on each fold and evaluating on the other keeps those groups separate. The project has explored other retention policies on these recordings before. This is not a new external user study.

The stream contains 48,611 frames. The retention policy does not know when a query will arrive. The main set consists of 748 slightly distorted image patches absent from the last screen and unambiguous in location. Each bounded policy has 344,320 bytes for four slots per region, timestamps and scores. Full retention uses six times this space.

| Policy | Valid evidence retained | Retrieved correctly | Retrieved with source frame excluded |
| --- | ---: | ---: | ---: |
| Most recent four | 118 | 115 | 80 |
| Near-duplicate filtering | 391 | 384 | 294 |
| Learned 45-coefficient regression | 405 | 402 | 325 |
| First in each eight-frame bucket and current image | 454 | 451 | 381 |
| Last 24 in full | 748 | 732 | 532 |

Of the 49 additional hits from regular sampling over learning, 44 came from queries 16–23 frames in the past. Both methods lost only three hits after retaining valid evidence. Regular sampling also led when weighting recordings or visual groups equally. For a larger stream, reserve space for different periods and then test what a model can improve within each period. These queries measure retrieval of synthetic patches on real screen pixels. They do not measure language understanding or computer control.

## The next experiment

**Train movement on both sides of an interruption under a fixed compute budget.** Keep the same two images, onset times and command history. Only reversible movements may change. Compare waiting, slowing down earlier, abstaining when uncertain and learned preview on unseen layouts and new Chinese corrections. Measure reachability when the answer arrives and successful delivery separately. Any increase in unwanted motion after a stop, terminal actions under ambiguity or wrong drops blocks a change to the default, even if average success improves.

## Where to start

- **Watch the actions.** Open `artifacts/demo/START.html` in the offline bundle. The [first replay](REVISION_REPLAY.md) compares frame selection. Open the [Chinese replay](REVISION_LANGUAGE_REPLAY.md) in `language.html` to compare waiting with tentative moves, and `clock.html` to change event timing while keeping the same images. All three run offline. The two public builders below regenerate the language and clock pages from source with NumPy.
- **Check the numbers.** The [recomputation guide](REVISION_EVAL_README.en.md) lists entry points for each study. The first three lines below use only the Python standard library and the included tables. Reconstructing every physical trajectory also needs the matching weights and local traces.
- **Run one stream.** The [command-line runner](REVISION_LANGUAGE_CLI.en.md) combines M2, the controller and local Qwen inference. The last line requires local weights, a suitable GPU and `models/Qwen3.5-4B`. The optional `--mock` flag checks wiring and always selects the second event. All actions stay in the isolated editor.

```powershell
python -m openskydive.revision_memory.report_revision verify --out research/revision_evidence/m1
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
python -m openskydive.revision_memory.margin_compact
python -m openskydive.revision_memory.language_replay --public
python -m openskydive.revision_memory.clock_replay --public
python -m openskydive.revision_memory.language_cli --suite --swap
```

[Validation](REVISION_VALIDATION.md) separates repository regression tests, offline checks and tests requiring local weights.

To rebuild the small models from source, follow the [memory training](REVISION_MEMORY_TRAIN.en.md), [motor training](REVISION_CONTROL.en.md) and [development](../DEVELOPMENT.en.md) instructions. Use a fresh workspace for retraining because completed runs are protected against overwrites. The public tree excludes weights, recordings and user materials.
