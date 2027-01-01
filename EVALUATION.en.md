# Evaluating screen policies

[简体中文](EVALUATION.md) · [Status](docs/STATUS.en.md) · [Reproduction](docs/REPRODUCE.en.md) · [Index](research/README.md)

Choose the claim before choosing a sample and clock. A correct prediction, a delivered input, an attributable effect and a completed task each need different evidence.

## Scoring units

| Question | Denominator and rule | Failure to preserve |
| --- | --- | --- |
| What action comes next? | Confusion matrix over all actions, macro F1 and stop recall per seed | Non-clicks predicted as clicks and missed stops. Repeating a dataset across seeds does not double its independent sample size |
| Are action and location both correct? | All rows with a true position. Require a correct action, an emitted point and normalized Euclidean distance ≤ 0.05 on the padded canvas | Missing coordinates fail. Only drag starts count. Text, key values and drag endpoints are unscored |
| Can a new instruction interrupt the old plan? | For each revision record arrival, last reversible point, first correct new action and final effect | In-flight writes, late receipts, endless waits, forgotten state and incorrect resumes |
| Did the task succeed? | Per task, report final state, error-free completion, wrong actions, recovery and abstention separately | Save banners may disagree with content. An external write can produce the expected image |
| How long did it take? | Name events, clock, queues and synchronization. Report p50, p95, timeouts, missing observations and counts | Success-only timing hides stalls. Inference alone omits much of the interaction |

For example, on a padded 384×224 image normalized offsets of 0.04 and 0.03 give distance 0.05. A wrong action still scores zero. The tolerance can cross a widget boundary or extend into padding. Actual input also requires a valid image region, correct target and observed effect.

## Comparisons

- [V1 test](research/DESKTOP_RESULTS.en.md) has 5,961 steps, 4,923 position targets and 312 stops. The 12 models were evaluated with 2,048 paired group resamples. See [per-seed counts](research/DESKTOP_CLASSES.md).
- [Scaling development](research/DESKTOP_SCALE_RESULTS.en.md) uses 5,013 V1 and 5,661 V2 position targets. Average two seeds within each dataset and weight the two datasets equally. Resample groups 10,000 times independently per dataset. These intervals omit retraining uncertainty. The [scaling criteria](docs/desktop-scale.en.md) require XU−LU ≥ 1 point, a positive lower 95% bound, positive means for both seeds and nonnegative means in both domains. The comparison missed this threshold. Keep the V1 test separate.
- [Duration blind evaluation](tools/stream_clock_blind_results.md) uses 64 layouts × 5 durations × 7 task types × 3 training IDs per policy. Pair by layout. Report raw policy and guarded reruns separately. Include long pauses, distractor numbers and instruction swaps.
- [Relay](research/RELAY.en.md) tracks final and error-free completion on fixed tasks. [Causal controls](research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) test the ability to distinguish actual input, effect and acceptance. Sixteen complete records say nothing about a 100% success rate.

## Latency and attribution

| Measurement | Start → end | What it covers |
| --- | --- | --- |
| Single decision | Host input ready → usable action back on host | Model and result transfer. State batch size, warmup, cache and device |
| Revision | Instruction arrives → first correct action still eligible to execute | Version propagation, queues and cancellation |
| Screen to effect | Target frame capture → attributable effect accepted by the app | Interaction path. Keep unobserved effects unconfirmed |
| Task duration | Request received → verified end state or stop | User wait including recovery, retries and timeouts |

Record frame time, pointer update time and publication separately. A pointer update cannot refresh the target image. Preserve original denominators and incident details after partial GPU runs, abnormal exits and missing pairs. See [current limits](docs/STATUS.en.md).

## Scoring an interruption

Consider a release issued at tick 6. A cancellation arrives at tick 7. The copy lands at tick 8. The model correctly predicts cancel at tick 9. The semantic decision was correct, the earlier command took effect after the new request, and faster inference starting at text receipt could no longer prevent the drop. [Trace 77](research/TEMPO.en.md)

| Question | Evidence to keep together |
| --- | --- |
| Was there still time? | Record speech onset, detection, first transcript, final transcript, prediction, adoption and the last chance to prevent issuance. Attribute effects both to actual onset and to evidence the policy could see |
| What does pausing cost? | Include ordinary completion, revisions, silence and false triggers in [movement comparisons](research/TEMPO_DESIGN.en.md). Separate new commands, in-flight effects, inactivity, timeouts and completion. An explicit hold differs from no answer |
| Did a question help? | Split [two-turn trials](research/REFER_DESIGN.en.md) by initially clear, resolvable through a question, and still unclear. Record actual questions, valid answers, waiting, appropriate abstention and the final state. Inactivity earns no placement credit |
| Did the model just hear a verb? | In the [speech study](research/SPEECH_ACTION_DESIGN.en.md) pair an instruction with a non-authorizing mention and require both decisions to be correct. Score original text and recognition separately. Resample all language, vision and queue branches of each base pair together |

Report actual model calls separately from trajectories replayed at their measured latency. Complete request records can support per-item checks. Keep loading, warmup status and exit unknown if the corresponding process records are missing.

## Minimum report

Include the commit, hypothesis, threshold, data revision, split and deduplication rule, seeds, action space, structured hints, attrition, raw counts by group, timing boundary, peak resources and failures. Ablate training auxiliaries and inference guards separately on matching targets. Publish only synthetic examples or sanitized aggregates.

The [original 20-scenario design](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/EVALUATION.en.md) is a proposal from the initial investigation. Cite it as a design.
