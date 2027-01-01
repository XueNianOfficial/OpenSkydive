# OpenSkydive

[简体中文](README.md) · English　｜　[Status](docs/STATUS.en.md) · [Reproduce](docs/REPRODUCE.en.md) · [Research index](research/README.md) · [Support](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)

OpenSkydive studies how a local model can watch a screen, act and revise a plan while work is in progress. One question connects the experiments. If the model found the right button, will it still be there when the mouse goes down?

## Start here

| Goal | Entry point | Requirements |
| --- | --- | --- |
| Try the Windows assistant | [Native v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) · [Local vision service](https://github.com/XueNianOfficial/OpenSkydiveNative/blob/main/README.en.md#local-vision-service) | Unsigned x64 client in its own repository. AI features need a separate local service. Review each keyboard and mouse action |
| Compare two reactions to the same request | [Chinese replay](research/REVISION_LANGUAGE_REPLAY.md) · [Research findings](research/REVISION_MEMORY.en.md) | Rebuild from the repository with Python and NumPy. Measured outputs on 96 synthetic messages. No GPU or desktop access required. |
| Watch a correction | [Relay ZIP](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) · [Atlas ZIP](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) | Extract the whole archive and open `index.html` offline. No GPU or desktop control involved |
| Train or check a policy | [Development](DEVELOPMENT.en.md) · [Architecture](docs/INTERNALS.en.md) · [Evaluation](EVALUATION.en.md) | Python 3.12. Start with a synthetic CPU example. Each study describes the data and weights it needs |

**The AI draws the overlay.** Clicks pass through its vector shapes and text. The next board request includes visible marks in the model image. Hiding the layer preserves its editable description. Clearing it removes both representations. The client does not run the experimental policies in this repository.

## Start with a cancellation

From the repository root, build a local replay with the Python 3.12 standard library. The page has no control of the desktop, keyboard or mouse.

```powershell
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html
```

Open `artifacts/tempo/viewer/compare.html` as described in the [replay guide](research/TEMPO_REPLAY.md). It starts at case 77. Both controllers identify a cancellation. The left one has already sent a release, and the copy lands 50 ms after receipt. The right one waited a few more ticks and can still cancel. Scrub the timeline and compare proposed, issued and applied actions. Case 126 shows another failure. The user is quoting someone else, yet the model acts on the quote.

![At tick eight the left release lands while the right controller can still cancel](docs/tempo.png)

[Results on 144 requests](research/TEMPO.en.md) · [Per-request records](research/tempo_evidence/results/calls.csv) · [Verification and recovery](research/TEMPO_EVAL.en.md)

**These results come from isolated experiments.** All 144 individual requests passed recovery checks, but the original process summary is missing. Loading, warmup and exit status remain unknown. Every trajectory starts with a copy already held. These research policies are separate from the desktop client.

### When a better aim makes mistakes more likely

Select **C · Clarify** in the same file. In case 5, one controller cancels too soon. Another asks and gets the answer but cannot find the target. The third tracks down the card and releases on it. Click an earlier snapshot to compare the marked image with the current canvas. In case 22, accurate localization turns a quote into an unauthorized drop. The page shows eight selected examples. The [full comparison](research/REFER.en.md) covers all 96 dialogues.

## Findings · 2027-01-01

| Question | Observation | Scope |
| --- | --- | --- |
| Should the model choose when to move? | [Tempo](research/TEMPO.en.md) found that a fixed three-tick wait completed ordinary tasks in 494.0 ms and slightly outperformed learned pacing. Requiring agreement between two classifiers cut ambiguous terminations from 42.25% to 18.68%, but clear completion fell from 91.40% to 71.69%. | 144 synthetic scenes and 144 messages. Unclear cases can end in either a drop or a cancellation. Neither learned policy replaces the baseline. |
| Is it enough to find the right object? | In [Refer](research/REFER.en.md), switching from learned ranking to image correlation increased strict completions from 484 to 576 and incorrect terminations from 140 to 180. | 1,152 matched branches per method. The 40 additional errors were all unauthorized drops. Earlier boxes and scripted replies were provided. |
| Does a stored image still identify a moving object? | [Real-background transfer](research/REFER_TRANSFER.en.md) found 38/712 and 38/584 correct learned localizations on redraws with controlled motion. Simple correlation scored 268/712 and 306/584. | Public training partitions. All 122 confirmed natural repeats were static. [A new test](research/FOLLOW_DESIGN.en.md) holds cue frames and final images fixed while varying the intervening motion. |
| Can a drag change course mid-action? | [Two-frame memory and asynchronous control](research/REVISION_MEMORY.en.md) completed 582/640 branches when waiting for the new instruction, up from 352/640 when continuing. Wrong placements fell from 96 to zero. [See the measured outcomes](research/REVISION_EVAL_LANGUAGE.en.md) | 80 clear Chinese requests, each with eight simulated branches. Only 5 of 12 ambiguous messages triggered uncertainty. No policy here is authorized to drive the desktop. |
| Do larger policies help? | Across [12 training runs](research/DESKTOP_RESULTS.en.md), moving from 0.77M to 24.66M parameters with action data alone raised joint hits from **15.27% to 18.19%**. With video, the larger model reached 18.47% | 4,923 targets in the AgentNet Windows/macOS test split. A hit requires the right action and a predicted location within 0.05 normalized distance |
| Should we scale again? | [98.48M parameters](research/DESKTOP_SCALE_RESULTS.en.md) added 0.47 percentage points. The 95% interval included zero and training took roughly twice as long | Equal weights for two development splits. Defaults stay unchanged. See [complete Ubuntu trajectories](research/DESKTOP_CONTINUITY.en.md) |
| Can it revise and stop? | The best raw [Chinese duration policy](tools/stream_clock_blind_results.md) completed 5,874/6,720 synthetic tasks. Compliant recovery was 94/96, 49/96, 0/96 and 0/96 at 8, 12, 24 and 48 frames respectively. Two large mixed desktop runs recognized only 19 and 22 of 312 stops | The first study closed the loop on a grid. The second predicted human actions. Neither supports unattended control |
| How long can we reuse a position? | In one [Flow](research/FLOW_RETRIEVAL.en.md) condition with a new layout each frame, all 192 first choices were correct. Only 15 still hit 20 ms later | Synthetic stress test. [Isolated browser controls](research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) also distinguish press, release, effect and visual confirmation |

[Feasibility](FEASIBILITY.en.md) · [Latency and an incomplete GPU study](docs/STATUS.en.md) · [Next experiments](research/STREAMING_RESEARCH_AGENDA.en.md) · [Sources](SOURCES.en.md)

## Watch a correction

In **Relay replay 23**, the page says a note was saved, yet the last character is missing. Compare the draft with the first save and the corrected note. **Replay 15** shows how a new instruction interrupts work. The Stage 14 download contains 28 tasks and 306 frames.

![Relay replay with the screen, verification scores and concurrent timeline](docs/relay.png)

The [178 Relay traces](research/RELAY.en.md) cover fixed tasks in isolated Edge pages. Final completion was 28/28 with verification and 15/28 without it. In 23/28 runs the agent avoided wrong opens or writes throughout. It handled 10/10 corrections and stops. Median end-to-end latency was 1,361 ms in parallel and 1,090 ms in serial. Serial finished faster here.

<details>
<summary>Atlas replay and earlier experiments</summary>

[Atlas](research/ATLAS.en.md) explores memory across pages and planning in Chinese. [Duplex](research/DUPLEX.en.md) studies scheduling, [Recall](research/RECALL.en.md) checks receipts across windows and [Flow](research/FLOW.en.md) studies evidence age. Browse the [full index](research/README.md).

![Atlas replay with a desktop and memory update](docs/atlas.png)
</details>

## Contribute

We welcome reproducible failures, measurements on different devices and documentation fixes. Read the [handoff](docs/AGENT_HANDOFF.en.md) and [branch record](docs/BRANCHES.md). Keep personal screenshots, source instructions and model caches private.

[Discussion](https://github.com/XueNianOfficial/OpenSkydive/issues/2) · [Equipment and sponsorship](SPONSORS.en.md) · [Support on Afdian](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)
