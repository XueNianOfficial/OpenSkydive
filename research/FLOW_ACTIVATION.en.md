# Flow · How often can the fast recurrent layer sleep?

[中文](FLOW_ACTIVATION.md) · [Research directions, Chinese](STREAMING_RESEARCH_AGENDA.md) · [Baseline](FLOW_DEADLINES.en.md) · [Gate](../openskydive/flow/activation_stream.py) · [Experiment](../openskydive/flow/activation.py) · [First response](../openskydive/flow/activation_response.py) · [Records](flow/activation.json.gz)

**Wake on commands.** Using event flags, source validity and four visibility bits saves 46,978 of 79,224 fast updates per seed with no raw action changes. Looking only at the four bits preserves the original resume score but drops first-response hits after a revision from 2,100 to zero in 2,186 visible cases.

LongCat-Flash dynamically allocates computation per token with zero-computation experts. Skip RNN learns when to update recurrent state. This study tests a hand-written event gate around a small two-rate GRU on one CPU thread. It does not train an expert router or change Qwen, real desktop behavior or the default policy. [LongCat-Flash](https://arxiv.org/abs/2509.01322) · [Skip RNN](https://arxiv.org/abs/1708.06834)

## Design

Capture here means sampling the synthetic world at the [page draw timestamp](../openskydive/flow/delivery_trace.py). Delivery uses Reader completion mapped to the page clock. Neither determines physical presentation or the start of a system capture.

Three virtual worlds × single-reader, four-reader and reordered delivery clocks × 32 pairs give 576 histories of 128 slots each, 16 ms per slot. Seeds 5191, 5192 and 5193 share evaluation scenes and clocks. Only timing originates in isolated canvas recordings. Inputs are four previously predicted visibility bits, four explicit focus bits and four explicit event types. The model runs on command or frame arrivals only. No raw RGB, natural-language understanding or desktop actions are evaluated here.

- `raw` is the original ResumeStream for timing. `full` adds input validation, snapshots and output cloning. All its unpadded actions, proposals and scores at an 8 ms simulated dispatch lag must match the [frozen baseline](flow/deadlines.json.gz).
- `skip` reuses logits on an idle step with equal visibility and valid current and previous sources. It bypasses both the fast GRU and the head. A separate proposal gate still reads the live commands and source times.
- `masked` computes the idle update and discards it. Every step checks exact equality of outputs, both states, active projection and parent stack against skip.
- `refresh16/32/64` force computation on the first arrival at or beyond the interval in ms since the last accepted update. No arrival means no wakeup. Source age is measured separately.
- `ignore_source`, `ignore_command` and `blind` remove the source check, command check or both. A skipped command below means that the policy missed a state update. The external proposal gate still receives the event.

| Per seed | Fast calls | Reuse | Reuse with valid source older than 30 ms | Commands skipped | Raw actions changed |
|---|---:|---:|---:|---:|---:|
| full | 79,224 | 0 | 0 | 0 | 0 |
| masked | 79,224 | 46,978 | 8,440 | 0 | 0 |
| skip | 32,246 | 46,978 | 8,440 | 0 | 0 |
| refresh16 | 55,916 | 23,308 | 952 | 0 | 0 |
| refresh32 | 44,110 | 35,114 | 5,328 | 0 | 0 |
| refresh64 | 36,904 | 42,320 | 7,028 | 0 | 0 |
| ignore_source | 28,220 | 51,004 | 8,990 | 0 | 0 |
| ignore_command | 27,620 | 51,604 | 11,200 | 4,626 | 47,084 |
| blind | 23,584 | 55,640 | 11,750 | 4,636 | 47,084 |

The table is identical across seeds. Skip reduces fast calls by **59.30%**. Its hidden state differs from full in every history, on 77,251, 76,621 and 76,662 steps respectively. The four bits omit location, text and object identity. Running the model on the same old pixels cannot refresh that evidence.

## Why the earlier score misses a failure

The original gate permits a single proposal per resume. All nine policies return the same 1,273 proposals per seed. Of those, 30 are canceled, 1,055 are correct, 188 hit an absent target and none hit the wrong target. Only 125 of 1,371 opportunities succeed within 30 ms of first visibility. Of 576 episodes, 346 complete all available opportunities without error and 242 complete every resume. Blind only outputs one distinct nonzero target per history, the very target the resume score rewards.

**Post-hoc diagnostic.** For each of 6,768 commands, take the first frame captured at or after the command and delivered before the next command. All have a qualifying frame. Compare the raw prediction to world truth at delivery. When visible, the residual after hits and wrong targets represents waits. When hidden, count all nonzero predictions. There is no dispatch. Each seed gives the following counts.

| Command | Visible / total | Full and skip hits | Blind hits | Blind wrong target | Nonzero while hidden, full / blind |
|---|---:|---:|---:|---:|---:|
| Bind | 489 / 576 | 484 | 484 | 0 | 84 / 84 |
| Interrupt | 1,168 / 1,566 | 1,122 | 0 | 946 | 168 / 315 |
| Revise | 2,186 / 3,060 | 2,100 | 0 | 1,768 | 344 / 694 |
| Resume | 320 / 1,566 | 47 | 47 | 0 | 2 / 2 |

Ignoring commands alone reproduces the failure. With command wakeups, roughly 96.1% of visible interrupt and revision targets are correct on the first qualifying frame. Resumption remains at 47/320. Future controls should vary restored targets, visually identical replacements and fleeting hints. These scenes cannot establish whether ignoring source validity is safe.

### Why only 47 of 320 first responses after resumption hit

Compare the world at capture and at delivery with the visual bits and raw action. Of 320 resumes with the target visible at delivery, **273 captures preceded target visibility and both full and skip waited**. The remaining 47 captures showed the target, the corresponding bit was set and both policies hit 47/47. The same timing condition accounts for 5 waits on bind, 46 on interrupt and 86 on revision. This breakdown is conditional on visibility at delivery. It does not offset nonzero predictions made on subsequently hidden targets.

Test one bounded new read after resumption against recomputing on the same pixels. Measure time to new evidence and queuing overhead. World labels must remain offline. Whether a new read can actually resolve these waits and how often readers fail on real images remain open.

## CPU step timing

[Timer](../openskydive/flow/activation_timing.py) · [First run](flow/activation_timing.json.gz) · [Repeat after refit](flow/activation_retiming.json.gz)

The first pair from each group for seed 5191 gives 18 histories. Warm up once, then rotate eight arms over eight balanced rounds. Each arm has 20,736 timed steps. Reset between histories and verify decisions against warmup. P50 is the median, P95 uses nearest rank. Times in microseconds cover batch-one step calls including the respective wrappers. They exclude capture, visual encoding, argmax, authorization, queuing and dispatch. This is a shared host. Some regression tests overlapped the first measurement.

| Arm | First P50 | First P95 | Repeat P50 | Repeat P95 |
|---|---:|---:|---:|---:|
| raw | 110.6 | 238.7 | 110.9 | 261.6 |
| full | 132.0 | 278.4 | 131.3 | 307.1 |
| masked | 132.5 | 284.6 | 132.1 | 316.1 |
| skip | 20.1 | 242.9 | 20.2 | 245.7 |
| refresh16 | 124.0 | 256.2 | 123.9 | 265.1 |
| refresh32 | 120.9 | 249.8 | 120.8 | 250.8 |
| refresh64 | 22.7 | 245.7 | 22.7 | 245.5 |
| blind | 18.8 | 173.9 | 18.9 | 176.4 |

Skip reduces total timed step cost vs raw by **41.2% and 42.3%**, winning 127 and 129 of 144 paired rounds. Against the same wrapper in full, the savings are 50.4% and 50.9%. P95 vs raw moves in opposite directions between runs. Repetitions do not constitute independent episodes. No conclusion follows about Qwen acceleration, desktop end-to-end latency or deeper reasoning.

## Reproduce

```sh
python -m openskydive.flow.activation --verify research/flow/activation.json.gz
python -m openskydive.flow.activation_response research/flow/activation.json.gz
python -m openskydive.flow.activation --verify research/flow/activation.json.gz --refit --report research/flow/activation_retiming.json.gz
python -m pytest -q tests/test_flow_activation.py tests/test_flow_activation_stream.py tests/test_flow_activation_timing.py tests/test_flow_activation_response.py
```

The first command reconstructs routing, proposals and scores from stored actions, keeping the saved hidden-state diagnostics. The second breaks out first responses. The third retrains, verifies every trajectory and checks timing inputs, warmup decisions, order and counts. Substitute the first timing archive if desired. Use `--output` and `--measure` with new paths to regenerate. Bits 0–2 encode the raw action, bit 3 marks reuse and bit 4 marks execution. Wall times are stored separately and will vary.
