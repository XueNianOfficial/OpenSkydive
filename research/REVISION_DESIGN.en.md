# When the user changes course during a drag

[中文](REVISION_DESIGN.md) · [Research agenda](STREAMING_RESEARCH_AGENDA.en.md)

Design decisions recorded on 2026-12-29 against `d46818a`, before opening the reserved evaluation. The training plans, generator, scorer and results have their own records. All actions stay inside an isolated editor. This study has no access to a native input device.

## Three decisions within a single action

Two cards have distinct identities. A card flashes twice or the two cards flash once each. A copy of a document object has been dragged to the middle and the button is still down. Only then does the user say “drop it on the first card that lit up”, “use the second”, “keep holding”, or “cancel without leaving a copy”. The cards may trade places. Permission to release, movement that has been sent but is still invisible, and the request can arrive at separate times.

**The first comparison starts from a shared held state.** It separates remembering the requested card, deciding where to move now and choosing when to release. Picking up the object from a free-form request and finishing an entire document need separate tests.

| Decision | Information available | Comparisons |
| --- | --- | --- |
| What to retain before the update | Observed pixels and times, with two historical images. Make one selection for all possible requests | Recent, periodic, changed, random, learned per-frame selection, explicit event supervision and joint scoring. Report full history and privileged evidence separately |
| Where to go after the update | Stored evidence, the current image and requests already received | Change the referenced past alone and expect the choice to change. Change irrelevant history alone and expect it to stay fixed. Score remembering both events separately from executing both drops |
| What to do while commands are in flight | Observations, time, the model's own commands and the current request. The judge's queue is private | Raw and guarded policies, removal of recurrence, removal of explicit command compensation, and a simple controller. Inspect swaps, holding, cancellation and the actual position at release |

## Make one selection before asking different questions

Given a visible prefix h, compare retention choices A and B. Freeze the continuation policy. Try the same authorized requests and the same external timeline with both choices. Average the difference in on-time success with no damage across requests. Keep the counts of saved and lost outcomes as well. If a teacher approximates the outcomes, disclose the approximation and how it differs from execution.

- **Branch only for training and diagnosis.** Each candidate must be ready before the question arrives. Once actions differ, each branch observes its own subsequent screens. Previously sent inputs settle normally, including after revisions.
- **Separate reading and acting.** Check evidence coverage, both ordinal answers, both placements, and cancellation. If a store works with privileged reading but fails with the actual reader, investigate the reader.
- **When pair supervision helps.** If all pair values are sums of individual scores, improved retention alone cannot show complementarity. Where two images can substitute for one another, compare explicit supervision and simple duplicate suppression under the same capacity. Keep offline optimal choices separate from online performance.
- **Information check.** With two independent uniform binary directions, only one bit across all channels, no rereading and no clarification, at most two of the four histories allow both questions to be answered correctly. Random single-question accuracy is at most 75% in expectation. Extra information from indices, timestamps, commands or representations invalidates that bound.

## First evaluation

1. Use training and development only to select architecture, training seeds, weights and execution mode. Lock those choices, the environment and judge. Check solvability from public observations and failure without history. Preserve and version any revision needed because of scoring, causality or split errors.
2. Reserve an in-distribution `test` split plus timing, appearance and joint stress conditions. Each has 48 base scenes. Cross all four histories with four requests per scene. Score stationary and swapping layouts separately. This yields 1,536 trajectories per domain per model seed. Report individual trajectories, all four requests within a history, and all 16 branches within a scene. Repeated scenes remain paired.
3. The primary measure is **16 of 16 successful** on `test`. Average both layouts and three model seeds, paired by index, within a scene. Weight scenes equally. Report individual seeds and stress conditions separately. For paired differences, resample scenes with replacement 2,000 times using seed 29122026. Use the 2.5th and 97.5th percentiles of the difference. This interval quantifies only variation across these scenes.
4. **Compare retention first.** Hold the reader and controller fixed. Compare joint value, per-frame learning, explicit event supervision and nonlearned selection. Treat comparisons with a winner chosen after looking at test results as descriptive. Beating only the recent baseline supports time coverage and leaves simpler alternatives in contention.
5. **Compare action policies next.** Keep storage and readout constant. Report no recurrence, no explicit compensation, no guard, and a visible-information reference. Count incorrect inputs, late effects, missed deadlines and changes to protected originals or annotations. Mark a constraint untested if no possible action could violate it.
6. **Evaluate revisions separately.** Supplying the full correct class upfront measures conditional execution. Deliver another request after movement has started. Report proposals, dispatched commands and effects on both sides of delivery. Break out arrivals after the irreversible boundary while keeping the failures in the overall user outcome. Then compare an oracle intent, frozen local Qwen3.5-4B on Chinese with instant delivery of its actual answer, and its actual answer with computation time included. A text timestamp and a microphone timestamp measure different paths.

## Promotion

Prefer the simpler model that improves grouped success at the same budget without introducing harm to holding, cancellation or the original work. Retain more complex alternatives as controls if they fail against strong baselines. Before expanding, require the right changes under independent interventions on history and request, on-time effects, and complete denominators. Confirm revisions in fresh scenes before considering a change to the desktop policy. A 50 ms simulation step says nothing about inference duration. Timing an individual module cannot establish end-to-end latency on a real desktop.
