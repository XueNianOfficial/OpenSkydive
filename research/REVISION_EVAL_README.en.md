# Recompute the revision experiments

[中文](REVISION_EVAL_README.zh-CN.md) · [Design](REVISION_DESIGN.en.md) · [Outcome rules](REVISION_PROTOCOL.en.md)

The editor, written requests and trajectories were synthesized for this study. V-Mem separately uses existing public training recordings and synthetic queries. Only anonymous aggregates are provided for that study. No personal screen, microphone or operating-system input appears here. The portable tables use scene indices, synthetic sentence ranks, relative time, counts and predictions. Model files and complete local execution traces are separate.

| Study | Question | Sampling unit |
| --- | --- | --- |
| [M1](REVISION_EVAL_M1.en.md) | Which two retained screens support all future requests under a fixed reader and controller? | The base scene, including all four histories, both exchanges and three model pairs |
| [M2](REVISION_EVAL_M2.en.md) | Are two separate events retained when their duration varies and they can touch? | One new base scene with all four direction histories |
| [M3](REVISION_EVAL_M3.en.md) | Does a changed view impair historical reading, closed-loop action, or both? | One scene across all matched camera treatments and model pairs |
| [M4](REVISION_EVAL_M4.en.md) | Does downstream outcome supervision improve frame selection? | One scene across all historical image treatments and subsequent requests |
| [M5](REVISION_EVAL_M5.en.md) | Does whole-network augmentation help both retention and execution? | One scene across all clocks, camera treatments and seeds |
| [M6](REVISION_EVAL_PERMIT.en.md) | Can release wait for the visual cue? | A scene across availability, decoy, swap and interruption conditions |
| [Anticipation](REVISION_MARGIN.en.md) | Does delaying a move preserve options? | A scene across policies and possible subsequent requests |
| [L1](REVISION_EVAL_LANGUAGE.en.md) | What happens to old commands while a new Chinese request is being interpreted? | One sentence with paired dispatch policies and eight branches |
| [L2](REVISION_LANGUAGE_BURST.en.md) | How should the queue handle three successive changes? | One script under four physical conditions |
| [L3](REVISION_EVAL_LANGUAGE_FAST.en.md) | Which preview risks accompany higher completion? | All policies and eight trajectories for a single message |
| [Single stream](REVISION_LANGUAGE_CLI.en.md) | When does each issued command take effect? | Four examples on one scene, with no population success estimate |
| [T1](REVISION_EVAL_T1.en.md) | Can timing alone change the selected card? | One scene with its assigned message and both clocks |
| [T1b](REVISION_EVAL_T1B.en.md) | Can a fixed query time conceal missing receipt-time sensitivity? | The same T1 time scene across six timing conditions |
| [T2](REVISION_EVAL_T2.en.md) | Does an estimated onset survive an image replacement? | A scene across two cameras, four histories and six queries |
| [T3](REVISION_EVAL_T3.en.md) | Does a different retrieval time translate into a timely drop? | The same 48 temporal scenes from T1, keeping measured replies and pending actions |
| [V-Mem](REVISION_MEMORY_TRAIN_VMEM.en.md) | Can the right patch be retrieved when the time of the request is unknown? | A visual near-duplicate group of existing training recordings |

## Reproduction from the portable tables

Run with the regular Python 3.12 interpreter and with assertions enabled. For M6, add `--intervals` to recompute paired intervals with NumPy. The `language_fast_compact` check covers development cases. The `score_language_fast` check covers the independent timed study. The V-Mem checks cover aggregate counts and strata. They cannot reconstruct images or retrain the regression.

Run from the repository root. These commands only need Python's standard library and the matching compact evidence files. They check integrity, grouping, denominators and key counts. They do not reconstruct neural inference or prove that the original images were measured correctly.

~~~text
python -m openskydive.revision_memory.report_revision verify --out research/revision_evidence/m1
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
python -m openskydive.revision_memory.report_revision verify-mixed --out research/revision_evidence/m2
python -m openskydive.revision_memory.report_revision verify-transform --out research/revision_evidence/m3
python -m openskydive.revision_memory.report_action_value verify
python -m openskydive.revision_memory.report_robust verify
python -m openskydive.revision_memory.score_language_fast verify --out research/revision_evidence/language_fast
python -m openskydive.revision_memory.clock_audit_report
python -m openskydive.revision_memory.clock_audit_interpolate verify
python -m openskydive.revision_memory.clock_audit_onset verify
python -m openskydive.revision_memory.clock_audit_action verify
python -m openskydive.revision_memory.clock_audit_action_erratum
python -m openskydive.revision_memory.permit_audit_report
python -m openskydive.revision_memory.training_report
python -m openskydive.revision_memory.margin_compact
python -m openskydive.revision_memory.language_burst_compact
python -m openskydive.revision_memory.language_fast_compact
python -m openskydive.revision_memory.language_cli_check
python -m openskydive.revision_memory.memory_video_check research/revision_evidence/vmem
~~~

**M1.** Each row of masks.csv.gz contains sixteen branch bits. Bit 4h+q starts at the least significant bit. Histories are left-left, left-right, right-left and right-right. Requests are first, second, hold and cancel. An all-one nibble records four accepted requests, a mask of 65535 records all sixteen. The wrong, early and late masks flag an incorrect drop, an early send and an overdue terminal action. stop_ups is a subset of stop_extras. Both columns count commands.

**L1.** The messages.csv rows pair two live calls by rank. The ambiguity set has no physical accuracy score. The branch archive records eight outcomes per scored sentence, call and replay policy. The timed rows reconstruct the recorded sends. Instant-gold and instant-prediction rows remove classification delay. The same-grid comparison quantizes measured host time to 50 ms slots with a ceiling. The same-slot comparison holds the actual observed adoption tick fixed. Both are retrospective replays. The 80 clear texts, 12 ambiguous texts and answer keys use different files. Only the two unlabeled inputs are supplied to a language run.

**M2.** Each row of events.csv.gz stores one four-history group. The first and second bit fields mark predictions of the right side for each history. Their true patterns are 12 and 10 respectively. Coverage flags tell whether one frame from each event was retained. Duplicate flags identify two views of a single event. Scores can be correct by coincidence without full coverage. Only the main method has two additional 16-branch command outcome masks.

**M3.** The readout archive stores two direction masks and a coverage mask. The online condition feeds the exact same cached images to every reader. The privileged condition uses the true first frame of each event. The action archive records separate 16-branch outcomes with and without an exchange. The camera changes history and live feedback together unless a diagnostic explicitly switches back to the base camera after historical reading. A perfect direction input probes motor limitations.

**M4 and M5.** M4's events.csv.gz stores 276 two-direction reads per 24-frame history, ordered by i from 0 to 22, then j from i+1 to 23. Join choices.csv.gz with paths.csv.gz by scene, history, discrete answer and branch to recover effects. M5 stores the two indices, direction masks and two 16-bit blocks after verifying sends and outcomes.

**L3, T1 and T1b.** Join on anonymous rank by whole utterance. Multiple histories, exchanges or clocks for a single language call remain paired. The branch files separate measured and diagnostic routes. T1 choice.csv counts the timing mechanism once across future exchanges, including offline calibration. T1b decisions.csv contains offline selection and direction checks only.

**T2 and T3.** T2 checks whether each selected frame belongs to the event requested from a fixed cache. The first-observation time and the image time travel separately. T3 reuses T1 replies and adoption ticks in a closed-loop simulation. Only the timestamp used for selection changes. Compare both clocks for each pair and keep all failed or overdue branches. The additional `clock_audit_action_erratum` command checks the initial integer-versus-text error by recounting one auxiliary field from the original command and outcome rows. The listed commands are read-only.

**M6 and the training records.** The M6 checker reconstructs the queue from the signed actions. It counts safe holding separately when release is never allowed. The smoothing contrast uses the same scenes as the original training comparison. The `training_report` command checks the [T1](REVISION_TIME.en.md) and [M6](REVISION_PERMIT.en.md) development records, including the unsuccessful initializations. It does not evaluate the weights.

## Full replays

Complete local artifacts include original proposals, actual sends, selected indices and physical verdicts. The registered experiment entry points provide independent queue checks. Reconstructing the timed language trials additionally needs the frozen language protocol and the original trial log. Use the outcome files to reproduce key counts without these large dependencies. The Python standard-library checks do not estimate confidence intervals again. The original paired resampling uses NumPy.

The editor first applies earlier commands due at the current tick. It then accepts new input and emits a new command. Only effects due through tick 16 count toward timely completion. The 50 ms editor clock is independent of inference service time and real desktop latency.
