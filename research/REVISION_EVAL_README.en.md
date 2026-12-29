# Recompute the revision experiments

[中文](REVISION_EVAL_README.zh-CN.md) · [Design](REVISION_DESIGN.en.md) · [Outcome rules](REVISION_PROTOCOL.en.md)

The editor, user requests and all trajectories were synthesized for the study. No personal screen, microphone or operating-system input appears here. The portable tables use scene indices, synthetic sentence ranks, relative time, counts and predictions. Model files and complete local execution traces are separate.

| Study | Question | Sampling unit |
| --- | --- | --- |
| M1 | Which two retained screens support all future requests under a fixed reader and controller? | The base scene, including all four histories, both exchanges and three model pairs |
| L1 | What happens to old commands while a new Chinese request is being interpreted? | One sentence with paired dispatch policies and eight branches |
| M2 | Are two separate events retained when their duration varies and they can touch? | One new base scene with all four direction histories |
| M3 | Does a changed view impair historical reading, closed-loop action, or both? | One scene across all matched camera treatments and model pairs |

## Reproduction from the portable tables

Run from the repository root. The four commands only need Python's standard library and the matching compact evidence files. They check integrity, grouping, denominators and key counts. They do not reconstruct neural inference or prove that the original images were measured correctly.

~~~text
python -m openskydive.revision_memory.report_revision verify --out research/revision_evidence/m1
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
python -m openskydive.revision_memory.report_revision verify-mixed --out research/revision_evidence/m2
python -m openskydive.revision_memory.report_revision verify-transform --out research/revision_evidence/m3
~~~

**M1.** Each row of masks.csv.gz contains sixteen branch bits. Bit 4h+q starts at the least significant bit. Histories are left-left, left-right, right-left and right-right. Requests are first, second, hold and cancel. An all-one nibble records four accepted requests, a mask of 65535 records all sixteen. The wrong, early and late masks flag an incorrect drop, an early send and an overdue terminal action. stop_ups is a subset of stop_extras. Both columns count commands.

**L1.** The messages.csv rows pair two live calls by rank. The ambiguity set has no physical accuracy score. The branch archive records eight outcomes per scored sentence, call and replay policy. The timed rows reconstruct the recorded sends. Instant-gold and instant-prediction rows remove classification delay. The same-grid comparison quantizes measured host time to 50 ms slots with a ceiling. The same-slot comparison holds the actual observed adoption tick fixed. Both are retrospective replays. The 80 clear texts, 12 ambiguous texts and answer keys use different files. Only the two unlabeled inputs are supplied to a language run.

**M2.** Each row of events.csv.gz stores one four-history group. The first and second bit fields mark predictions of the right side for each history. Their true patterns are 12 and 10 respectively. Coverage flags tell whether one frame from each event was retained. Duplicate flags identify two views of a single event. Scores can be correct by coincidence without full coverage. Only the main method has two additional 16-branch command outcome masks.

**M3.** The readout archive stores two direction masks and a coverage mask. The online condition feeds the exact same cached images to every reader. The privileged condition uses the true first frame of each event. The action archive records separate 16-branch outcomes with and without an exchange. The camera changes history and live feedback together unless a diagnostic explicitly switches back to the base camera after historical reading. A perfect direction input probes motor limitations.

## Full replays

Complete local artifacts include original proposals, actual sends, selected indices and physical verdicts. The registered experiment entry points provide independent queue checks. Reconstructing the timed language trials additionally needs the frozen language protocol and the original trial log. Use the outcome files to reproduce key counts without these large dependencies. The Python standard-library checks do not estimate confidence intervals again. The original paired resampling uses NumPy.

The editor first applies earlier commands due at the current tick. It then accepts new input and emits a new command. Only effects due through tick 16 count toward timely completion. The 50 ms editor clock is independent of inference service time and real desktop latency.
