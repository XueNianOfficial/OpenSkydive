# How much time can we save if an early exit can only ask for clarification?

[中文](SPEECH_EXIT_DESIGN.md) · [Primary comparisons](SPEECH_ACTION_DESIGN.en.md) · [Frozen readouts (中文)](SPEECH_PROBE_PROTOCOL.zh-CN.md) · [Stage five](STREAMING.en.md)

1 January 2027 UTC. Independent development diagnostic. Previous results, token lengths and a GPU preflight on 24 training texts are known. Frozen feature extraction is in progress. The permission heads have yet to be fitted and the new speech holdout has yet to be written. This study uses no formal cases and changes neither the main comparison nor any deployed defaults.

## Which decision can be made early?

“Someone said to delete it” can be reported speech. “Do what they just said” might authorize execution. Can a shallow readout tell that a complete utterance needs clarification? Its sole early answer is `unsure`. Every other decision requires the original full-depth path. Early exit authorizes no movement, cancellation or release. It cannot clear the queue or establish that the model understood a stop request.

This test begins with complete text. The voice activity cue can already have paused new commands in the foreground. Previously issued commands remain on the record.

## Exit rule

- Use the same 29,000 training, 3,600 calibration and 3,600 development examples and cached BF16 features. At each of layers 8 and 16 take the two representations at the end of the utterance and the end of the generation prompt. Each head uses only its own layer, 5,120 features and a bias. Only `unsure` is a positive example for clarification.
- Use the same training standardization, clipping at ±5, zero initialization, FP32, AdamW, binary cross-entropy and eight epochs. Use seed 740511, batch size 128, learning rate 0.001, weight decay 0.01 and a minimum standard deviation of 0.0001.
- For each head independently use the largest clarification score among **all 2,300 clear calibration examples** as its threshold. Exit strictly above it. Ties continue. A maximum of one can mean no exits. Apply layer 8 first and then layer 16. Zero premature rejections on calibration do not guarantee the same result on new cases.
- For a cached sensitivity check only, use the sixth-largest clear calibration score at each head. With a strict inequality each head can prematurely reject at most five examples. The combined maximum of ten is under 0.5%. Do not use this control for GPU execution or the primary comparison.

## Comparisons and costs

**Full development split.** Replay all 3,600 feature records from the same prefix graph. Report exits and continuations by depth, correct deferrals, rejected clear instructions, changes relative to the original multi-layer decision and the implied mean depth. Distinguish clear instructions the original readout would already defer from new rejections. Cached decisions alone establish no speedup.

**Actual GPU execution.** Reuse the fixed 60 examples from the [development diagnostic](SPEECH_PROBE_DIAGNOSTICS.zh-CN.md), the first ten per class in existing order. Compare three serial paths on one GPU. Each request restores the same verified immutable 192-token prefix and processes only the suffix. Use identical positions, precision, thresholds and final decisions. Only the zero-premature-rejection thresholds apply here.

| Path | Purpose |
| --- | --- |
| A single 32-layer suffix graph | Reference time and decision |
| Three stages ending at 8, 16 and 32, reading the auxiliary heads without exiting | Isolate splitting, readback and decision overhead |
| The same stages with optional early deferral | Check whether saved layers repay that overhead |

Continue the previous stage without repeating its layers. Discard intermediate request state on exit. Neither padding nor partial-depth state can enter the prefix snapshot. Interleave long and short queries and revisions. Check resets and repeated inputs. Use separate graph memory pools. Keep the original fallback and its time for inputs with unsupported width, mismatched prefix or invalid positions. Record actual depth, reasons and decision changes by request. Measure end-to-end wall time including intermediate readback and host decisions. Report mean, median, P95, maximum, capture and peak memory. A speedup on the early exits alone does not establish an overall gain.

Retain a candidate for independent evaluation only if the measured overall mean falls relative to the single graph, the non-exiting split leaves authorization and final actions unchanged, and the full development split has no new clear rejections. Check P95 against 30 ms separately. The timing sample is small and has a different class mix. A faster path with any authorization or action change on the same inputs cannot be called decision-equivalent.

## Research context

[CALM](https://arxiv.org/abs/2207.07061) examines adaptive depth. [A re-evaluation on recent language models](https://arxiv.org/abs/2603.23701) relates the potential savings to model and task. [Risk control for early exits](https://arxiv.org/abs/2405.20915) addresses additional errors. This study uses empirical calibration without an out-of-distribution risk guarantee. The [PyTorch 2.12 CUDA documentation](https://docs.pytorch.org/docs/2.12/notes/cuda.html#sharing-memory-across-captures) explains ordering and concurrency conditions for shared graph memory. Dynamic branches here use separate pools.
