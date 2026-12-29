# 开发指南

[English](DEVELOPMENT.en.md) · [架构与数据流](docs/INTERNALS.md) · [实验复现](docs/REPRODUCE.md) · [桌面策略结果](research/DESKTOP_RESULTS.md) · [研究进展](docs/STATUS.md)

## 先确定要改的模块

本仓库包含几条能独立运行的研究路线。第一次开发可以从一个问题和它对应的回归测试开始。无需先下载 Qwen 或准备桌面语料。

| 想验证的问题 | 代码入口 | 先读 |
| --- | --- | --- |
| 模型能否用操作前的屏幕、指令和历史预测人类下一步 | [数据](openskydive/desktop_data/) · [策略](openskydive/desktop_policy/) | [样本定义](research/DESKTOP_DATA.md) · [独立评测](research/DESKTOP_EVAL.md) |
| 更多完整轨迹与更宽网络能否改善定位 | [Ubuntu 轨迹](openskydive/desktop_continuity/) · [扩容实现](openskydive/desktop_scale/) | [V2 数据](research/DESKTOP_CONTINUITY.md) · [扩容方案](docs/desktop-scale.zh-CN.md) |
| 不等间隔画面、改口和遮挡下如何计时 | [Stream Policy](openskydive/stream_policy/) · [Stream Clock](openskydive/stream_clock/) | [时长任务](research/STREAM_CLOCK.md) |
| 浏览器中如何定位图标、验证操作、取消旧计划 | [Atlas](openskydive/atlas/) · [Relay](openskydive/relay/) | [Atlas 复核](research/ATLAS_REVIEW.md) · [Relay](research/RELAY.md) |
| 最新帧、语言更新与动作如何并行，哪些延迟可以比较 | [Duplex](openskydive/duplex/) | [重叠测量](research/OVERLAP.md) · [会话间等待](research/SESSION_WAIT.md) |

桌面 V1 的 3,000 步基准、后续 Ubuntu 数据和扩大模型的开发集试验采用不同方案。涉及后续研究时先从[当前进展](docs/STATUS.md)确认对应代码与数据分区。

Windows 实机输入和透明标注层在独立的 [OpenSkydiveNative v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2)。本页的测试不需要启动它。

## 建立环境

以下示例使用 Windows x64、PowerShell 和 uv。已有工作副本可跳过前两行，在仓库根目录执行。先记下提交号，便于比较不同分支。

```powershell
git clone https://github.com/XueNianOfficial/OpenSkydive.git
Set-Location OpenSkydive
git rev-parse HEAD
uv sync --locked --extra desktop --link-mode copy
$py = ".\.venv\Scripts\python.exe"
uv pip check --python $py
```

[依赖声明](pyproject.toml)和[锁文件](uv.lock)面向 Windows AMD64、Python 3.12。PyTorch 2.12.1 和 torchvision 0.27.1 来自 CUDA 13.2 软件源，Transformers 为 5.27.1。首次安装会下载较大的二进制包。CPU 回归也使用这套环境。`desktop` 加入 MSS、OpenCV 和 Playwright。带窗口演示另需本机 Microsoft Edge。每次新开 PowerShell 都要重新定义 `$py`。

## 按改动运行回归

在没有模型、私有语料和 GPU 的机器上，可以先检查时钟和交接边界。

```powershell
& $py -B -m pytest -q tests/test_session_wait.py tests/test_session_wait_review.py
& $py -B -m pytest -q tests/test_stream_clock_arena.py tests/test_stream_clock_model.py tests/test_stream_clock_bench.py
```

改动数据管道时同时检查选样、动作标签和评测。改动调度时覆盖收到新输入、执行已经提交、回执晚到及退出的边界。按需选择下列命令。

```powershell
$desktop = (Get-ChildItem tests -File -Filter "test_desktop*.py").FullName
& $py -B -m pytest -q $desktop
& $py -B -m pytest -q tests/test_atlas.py tests/test_atlas_runtime.py
& $py -B -m pytest -q tests/test_relay.py tests/test_relay_receipt_boundary.py tests/test_relay_shutdown.py tests/test_relay_upstream_liveness.py
$duplex = (Get-ChildItem tests -File -Filter "test_duplex*.py").FullName
& $py -B -m pytest -q $duplex
```

### 合并前的检查

默认 `testpaths` 只包含 `tests`。另跑 `tools` 中两个评测工具的单元测试。它们检查评测逻辑，不会生成新的盲测成绩。

```powershell
& $py -B -m pytest -q -rs tests
& $py -B -m pytest -q -rs tools/stream_policy_blind_test.py tools/stream_clock_blind_test.py
git diff --check
git status --short
```

分别检查各命令退出码，保留跳过原因。`OPENSKYDIVE_CUDA_TEST=1` 会启用可选实机测试。先按[复现指南](docs/REPRODUCE.md)准备模型，并按 [Streaming](research/STREAMING.md) 和 [Continuum](research/CONTINUUM.md) 准备对应训练产物，再在单独的 PowerShell 会话执行。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -B -m pytest -q -rs tests/test_streaming.py::test_real_qwen_stream tests/test_continuum.py::test_graphs_replay_isolated_sessions
```

### 排查环境和版本差异

- 在可写的独立检出中运行。部分评测会在 `tests/` 下创建临时目录，路径隔离测试需要硬链接，受控页面需要能启动临时无头 Edge。遇到系统权限错误时应在满足条件的隔离目录单独补测，并保留首次错误。
- Windows 验收中，额外设置 `OMP_THREAD_LIMIT=1` 时反向传播在组合测试中停滞。取消这个额外限制并分进程运行后通过。排查时记录进程、线程设置和最后一个用例，不要把部分通过写成完整回归。
- [配对采集器](openskydive/paired/run.py)会枚举六个模块目录中的 Python 文件。本轮 Duplex 新增 8 个文件，清单由 102 项变为 110 项。[设备重叠](research/OVERLAP.md)和[瞬变复核](research/PULSE_REENCODE.md)的历史凭据仍按原清单验证。当前源码不能冒充旧采集环境。查验历史实验时使用该实验记录的提交，新采集另行登记清单。

## 提交可复核的研究改动

1. 从具体失败开始。在合成帧、假时钟或去标识样例上复现。把输入顺序、预期结果和旧版本表现写入测试。异步改动应至少覆盖一次迟到或抢占。
2. 分开训练、开发和独立评测。先定切分、对照、随机种子、终止条件和分母。修改过的评测规则另起版本，保留原有结果和校验值。
3. 记录代码提交、命令、硬件、样本数、未完成数和跳过项。延迟注明计时起止、是否预热、是否含排队和执行。报告动作预测、任务完成和实机效果时分开列出。
4. 原始录屏、指令、个人路径和模型权重留在受控目录。训练或回放脚本可能改写 `research/` 中的历史摘要，建议用独立工作副本。提交前逐项检查差异，只纳入经审阅的代码、文档和允许公开的汇总。

## 追溯原型

下表是阅读顺序，各阶段有独立的输入与训练要求。

| 阶段 | 阅读入口 |
| --- | --- |
| 1–4 | [初代架构](research/ARCHITECTURE.md) · [路线](research/ROUTES.md) · [像素观测](research/PIXELS.md) · [分层循环](research/RECURRENT.md) |
| 5–9 | [流式语言](research/STREAMING.md) · [预测](research/PREDICTIVE.md) · [虚拟桌面](research/DESKTOP.md) · [Pilot](research/PILOT.md) · [Grounding](research/GROUNDING.md) |
| 10–12 | [Motor](research/MOTOR.md) · [Continuum](research/CONTINUUM.md) · [Studio](research/STUDIO.md) |
| 13–15 | [Atlas](research/ATLAS.md) · [Relay](research/RELAY.md) · [Duplex](research/DUPLEX.md) |

如需重建第一阶段，在准备好 Qwen 后从独立副本执行。四步依次缓存特征、训练策略、评估、生成模拟指针演示。

```powershell
foreach ($stage in 'encode','train','evaluate','demo') {
    & $py -B -m "openskydive.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
```

检查 `artifacts/` 下的 `encoder.json`、`policy.safetensors`、`metrics.json`、`challenge.json` 和 `demo.json`。早期挑战集中，模型对陌生表达命中 203/512，与只保留最新指令的对照持平。复现演示时也要看这个对照，以免把记住最近一句误判为长期推理。

已有权重可只运行 `& $py -B -m openskydive.demo`。[特征提取器](openskydive/encode.py)产生 8 × 12 网格和中文指令表示，两者通道数均为 2,560。[策略](openskydive/policy.py)共享 512 维表征，动作分支预测指向、等待、取消与目标象限，GRU 分支更新状态。[运行时](openskydive/runtime.py)按版本丢弃迟到结果，见[阻塞慢分支测试](tests/test_stream.py)。

首轮对照在四个留出布局上评测，每组 512 条九步序列，全程动作及位置均正确才通过。熟悉措辞和开发期间已见过的改写上，双分支与保留最近指令均为 512/512，三个措辞组的无状态对照均为 0/512。

### 继续查代码和证据

- [像素回放](research/pixel_replay.html)、[预测回放](research/predictive_replay.html)和[云港桌面](research/harbor.html)可在本地浏览器查看。已有 Motor 联合权重时，运行 `& $py -B -m openskydive.motor --task split --seed 31184 --layout 592703`，查看 `artifacts/motor/live/index.html`。
- **语言与任务恢复**　[中文导航](research/NAVIGATION.md) · [独立题失败分析](research/duplex_navigation_blind64_report.md) · [在线记忆](research/ONLINE_RECALL.md) · [配对闭环](research/PAIRED.md)。
- **采集和时序**　[Flow](research/FLOW.md) · [时间戳](research/FLOW_CLOCK.md) · [时钟与记忆](research/FLOW_TIME.md) · [增量读图](research/FLOW_TILES.md) · [多速率](research/FLOW_MULTIRATE.md) · [掉帧](research/FLOW_GAP_CLOCK.md)。
- **计算与并发**　[流式控制器](openskydive/streaming/controller.py) · [CUDA Graph 解码](research/FASTDECODE.md) · [设备时间线](research/NSYS_OVERLAP.md) · [退出竞态](research/shutdown_races.md)。
