# 数据、模型与研究依据

[English](SOURCES.en.md) · [评测口径](EVALUATION.md) · [实验目录](research/README.md)

## 本仓库使用的材料

| 来源 | 本项目如何使用 | 可复核记录 |
| --- | --- | --- |
| OpenCUA 团队 [xlangai/AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) · MIT | V1 使用 Windows 和 macOS 的操作前画面与动作。V2 另筛 Ubuntu 完整演示。做任务过滤、标签转换、缩放补边与连通组分区 | [V1 规则](research/DESKTOP_DATA.md) · [V2 筛选](research/DESKTOP_CONTINUITY.md) |
| Markov AI [computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 从 Excel、VS Code、Blender 各取 48 段录屏。按时间戳取帧、缩放补边，产生视觉变化监督。没有点击标签 | [固定版本与选片](research/DESKTOP_REPRODUCTION.md) · [变化评测](research/DESKTOP_RESULTS.md) |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | 冻结表征、中文规划、改口、追问和使用中间层表征训练小型执行许可分类器。V1 与 L/X 的从头训练不需要这份权重 | [修订号与维度](research/backbone.json) · [复现](docs/REPRODUCE.md) |
| Windows 本地中文声线与 [csukuangfj/sherpa-onnx-streaming-paraformer-zh](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-paraformer-zh/tree/2a7f71bb58885c1b522ed4e683abd397355d9fc4) | 在内存中朗读自编文本，以 16 kHz 单声道分块送入 INT8 编码器和解码器。无麦克风、云转写、播放或录音分发 | [音频来源和校验](research/SPEECH_AUDIO.md) · [时序](research/SPEECH_ACTION_DESIGN.md) |
| 上述两套桌面数据的历史训练分区 | [视觉迁移](research/REFER_TRANSFER.zh-CN.md)从合格组各取一对画面，对比自制标注、受控换位、重绘与自然像素复现，不执行录制的动作 | [抽取规则](research/REFER_TRANSFER_PROTOCOL.zh-CN.md) · [匿名计数](research/refer_evidence/transfer/formal01.json) |
| 项目生成的页面、网格与图块 | 控制改口、遮挡、换位和延迟。研究报告内的合成轨迹可随代码复核 | [Relay](research/RELAY.md) · [Stream Clock](research/STREAM_CLOCK.md) · [Flow](research/FLOW.md) |

数据链接固定到研究所用修订。引用来源、保留作者归属和转换说明。另行检查上游条款与样本可能涉及的第三方权利。屏幕像素和清洗后的文本仍可能含个人信息。语料只当作输入，禁止执行语料中的动作或访问其中链接。仓库不分发人类演示原图、逐行清单、权重和本机运行凭据。

## 设计参考

- [OpenAI Skydive](https://openai.com/index/meet-skydive/) 与 [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)用于提出交互问题。这里的成绩来自 OpenSkydive 的独立实验。
- [LongCat-Flash](https://arxiv.org/abs/2509.01322)、[Skip RNN](https://arxiv.org/abs/1708.06834) 和 [ACT](https://arxiv.org/abs/1603.08983)用于讨论计算预算。实际测量的是[事件触发的 GRU](research/FLOW_ACTIVATION.md)。
- [Desktop Duplication](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/desktop-dup-api) 与 [DXGI 帧信息](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/ns-dxgi1_2-dxgi_outdupl_frame_info)是原生采集研究的接口参考。[浏览器测量](research/CAPTURE_STAGES.md)需单独解释。
- [PyTorch CUDA 异步执行](https://docs.pytorch.org/docs/main/notes/cuda.html#asynchronous-execution)和 [CUDA 运行时错误](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html)可辅助阅读[未完成的对照](docs/STATUS.md)，尚不能定位本次故障。

## 查找原始讨论

[最初 59 个来源及检索记录](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/SOURCES.md)保留截至 2026-12-21 的原始分类，包括译文和二手报道。[十个研究方向与参考文献](https://github.com/XueNianOfficial/OpenSkydive/blob/3406993d4f6959cd5485b2fc8d1566ce1528fb5d/research/STREAMING_RESEARCH_AGENDA.md)记录后续假设。当前进展见[研究状态](docs/STATUS.md)，分支决策见[分支表](docs/BRANCHES.md)，评审记录见 [Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2)。
