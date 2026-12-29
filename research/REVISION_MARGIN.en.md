# Preserving the option to revise a drag

[Chinese report and protocol](REVISION_MARGIN.md) · [Anonymous outcomes](revision_evidence/margin/summary.csv)

**All three neural heads and the six-cell training table made identical choices on all 128 reserved prefixes.** When the frozen controller's visual estimate already indicated a swap at tick 2, they continued immediately (28 cases). Otherwise they paused for two ticks (100 cases). This experiment provides no evidence that the extra neural head is necessary.

The controller had already issued two movement commands. Before a new request appeared, a policy made a single choice to continue or pause for one or two 50 ms ticks. We saved these choices before revealing the continuations. Each of 32 scene seeds contributed four prefixes. Every candidate faced normal execution plus 60 paired continuations with varied request timing, intent and simulated interpretation delays. The motor controller kept receiving frames and actual sends during pauses. No language model ran in this experiment.

| Policy | Ordinary mean / p95 ms | Revisions passed / 7,680 | Switch to second / 1,920 |
|---|---:|---:|---:|
| Continue | 486.72 / 750 | 6,988 | 1,414 |
| Pause one tick | 483.59 / 700 | 7,158 | 1,528 |
| Pause two ticks | 496.88 / 650 | 7,300 | 1,666 |
| Estimated motion lag | 486.72 / 650 | 7,152 | 1,546 |
| Lookup table or learned | 475.00 / 650 | 7,332 | 1,642 |

All policies passed 128/128 ordinary tasks. The learned policy gained 56 first-target repetitions and lost 24 second-target changes against the strongest fixed baseline. Its worst revision condition reached 37.5%, versus 50% for the two-tick pause. Its ordinary completion was 8.59 ms faster than even the fastest fixed policy, so an exact speed match by mixing fixed policies was unavailable.

The registered utility gave equal weight to ordinary and revised success, minus 0.01 per ordinary completion tick with a failure cost of 17 ticks. The difference from the two-tick baseline was 0.00646, with a 95% paired scene bootstrap interval of [0.00391, 0.00940]. The difference from the simple table was zero. These are results for one synthetic editor with a fixed command queue. Run `python -m openskydive.revision_memory.margin_compact` from the repository root to verify the compact evidence using the standard library.
