# Data, models and design references

[简体中文](SOURCES.md) · [Metrics](EVALUATION.en.md) · [Index](research/README.md)

## Inputs to the studies

| Source | Use in this project | Records |
| --- | --- | --- |
| OpenCUA team, [xlangai/AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) · MIT | Windows and macOS pre-action frames and actions for V1. Complete Ubuntu demonstrations for V2. Task filtering, label mapping, letterboxing and connected-group splits | [V1 rules](research/DESKTOP_DATA.md) · [V2 selection](research/DESKTOP_CONTINUITY.en.md) |
| Markov AI, [computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 48 recordings each from Excel, VS Code and Blender. Timestamp sampling and letterboxing for visual change supervision. No click labels | [Selection](research/DESKTOP_REPRODUCTION.md) · [Change evaluation](research/DESKTOP_RESULTS.en.md) |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | Frozen representations, Chinese planning, revisions, replies and training small authorization classifiers on hidden states. The from-scratch V1 and L/X studies do not require these weights | [Revision and dimensions](research/backbone.json) · [Reproduction](docs/REPRODUCE.en.md) |
| Local Windows Mandarin voices and [csukuangfj/sherpa-onnx-streaming-paraformer-zh](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-paraformer-zh/tree/2a7f71bb58885c1b522ed4e683abd397355d9fc4) | Read original synthetic text in memory, then recognize timed 16 kHz mono blocks using INT8 encoder and decoder weights. No microphone, cloud transcription, playback or distributed recordings | [Audio and checksums](research/SPEECH_AUDIO.md) · [Timing](research/SPEECH_ACTION_DESIGN.en.md) |
| Prior training splits of the two desktop datasets above | The [visual transfer study](research/REFER_TRANSFER.en.md) retains one selected frame pair per eligible group. It tests synthetic marks, controlled pixel rearrangement, redrawing and exact repeats. It does not execute recorded actions. | [Selection rules](research/REFER_TRANSFER_PROTOCOL.zh-CN.md) · [Aggregate counts](research/refer_evidence/transfer/formal01.json) |
| Project-generated pages, grids and tiles | Controlled interruptions, occlusion, swaps and delays. Check synthetic traces with the code | [Relay](research/RELAY.en.md) · [Stream Clock](research/STREAM_CLOCK.md) · [Flow](research/FLOW.en.md) |

Dataset links pin the revisions used. Preserve attribution and transformation details. Check upstream terms and third-party rights before reuse. Screenshots and filtered text can still contain personal data. Treat the corpus as input only. Never execute recorded actions or follow embedded links. Human screenshots, row manifests, weights and local run records stay outside this repository.

## Design references

- [OpenAI Skydive](https://openai.com/index/meet-skydive/) and [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) motivate interaction questions. All reported measurements here come from independent OpenSkydive studies.
- [LongCat-Flash](https://arxiv.org/abs/2509.01322), [Skip RNN](https://arxiv.org/abs/1708.06834) and [ACT](https://arxiv.org/abs/1603.08983) inform compute budgeting. The implemented comparison uses [event-triggered GRU calls](research/FLOW_ACTIVATION.en.md).
- [Desktop Duplication](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/desktop-dup-api) and [DXGI frame metadata](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/ns-dxgi1_2-dxgi_outdupl_frame_info) guide the capture proposal. Interpret [browser timings](research/CAPTURE_STAGES.en.md) separately.
- [PyTorch asynchronous execution](https://docs.pytorch.org/docs/main/notes/cuda.html#asynchronous-execution) and [CUDA runtime errors](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html) provide context for the [incomplete comparison](docs/STATUS.en.md). Its cause remains open.

## Earlier investigation

The [original 59 links and search notes](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/SOURCES.en.md) retain translations and secondary reporting as of 2026-12-21. The [ten research directions and bibliography](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/research/STREAMING_RESEARCH_AGENDA.md) record later hypotheses. See [status](docs/STATUS.en.md), [branch history](docs/BRANCHES.md) and [Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2) for review decisions.
