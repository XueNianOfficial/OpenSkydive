# OpenSkydive 项目交接 · 从 Relay 到 Duplex

**接手起点**　[GitHub 仓库](https://github.com/XueNianOfficial/OpenSkydive) 的 `main`，交接时为 [00083e9](https://github.com/XueNianOfficial/OpenSkydive/commit/00083e95abb0db3aa4d8b308329670a8a0fef6ae)。请在仓库根目录操作。先执行 `git status -sb` 和 `git log -3 --oneline` 确认接手时的状态。若主线已前进，请保留新增工作。

**交接时的任务**　在 Relay 的隔离浏览器里，用真实 Qwen3.5-4B 和 GPU 视觉模型比较常规调度与 Duplex 优先视觉调度。首先证明新调度确实运行，检查漏检、改口、旧动作及端到端耗时。保留现有默认路径，等有配对结果后再决定是否切换。

## 1. 用户希望最终得到什么

用户希望构建能同时看屏幕、推理、操作、接收新指令的本地桌面智能体。项目参考了 Skydive 的交互目标，采用独立实现。理想行为是执行多步任务时持续更新环境记忆，新画面或用户改口能改变剩余计划，已执行的动作通过画面验证，暂停后能恢复。长期目标包括减少人工状态、固定对象槽、专用读取头和预定义流程，支持鼠标移动、按下、抬起、键盘输入、等待、跨窗口操作与画板任务。

用户重视实测、消融和可回看性。保留模型原始输出、每次决策的细分耗时、动作前后画面与失败轨迹。曾提出 **单步决策低于 30 ms** 的目标。务必分别报告视觉推理、指令到首动作、改口到新动作及整条任务的耗时。

## 2. 可依赖的版本与证据

| 版本 | 已验证能力 | 使用边界 |
|---|---|---|
| [Atlas · 阶段 13](../research/ATLAS.md) | 中文目标、全屏定位、记忆更新。现场 12/12，预生成计划回归 90/90 | 两组测试口径不同。当前主线包含[交互、停止和重复点击修复](../research/ATLAS_REVIEW.md) |
| [Relay · 阶段 14](../research/RELAY.md) | 冻结 Qwen 现场解码、持续视觉、可抢占执行和可学习的动作验证 | [正式版本 stage-14](https://github.com/XueNianOfficial/OpenSkydive/releases/tag/stage-14) 对应 `7b5757b`，在自有浏览器页面完成闭环验证 |
| [Duplex · 阶段 15](../research/DUPLEX.md) | 主线含异步调度、优先感知、语言路由、计划校验和离线评分 | 使用模拟帧源、编码器和动作适配器验证。尚无主线 Duplex 真模型桌面成绩，优先视觉默认关闭 |

**Relay 是当前对照组。** [178 条记录](../research/relay_results.json)覆盖 28 个固定任务。6 组各跑 28 次，排队组仅跑 10 个改口或停止任务。每个条件只运行一次。[审计汇总](../research/relay_audit.json)与原始结果已核对。

- 完整并行组最终完成 28/28，严格完成 23/28。两次错切窗口、三次保存截断均被纠正。严格口径不允许先错后改。
- 改口或停止 10/10，旧请求失效后新派发的旧动作数为 0。已发出的动作可能完成，不能把取消等同于撤销。
- 关闭验证最终完成 15/28，仅看像素差 16/28，保留状态验证但关闭草稿比对 25/28。关闭抢占后改口为 0/10。
- 并行与串行的首动作 P50 分别为 520、544 ms，端到端 P50 为 1,361、1,090 ms，P95 为 2,247、2,021 ms。并行仅在 9/28 个任务中更早结束。26/28 有主机侧三路重叠，尚未证明 GPU 内核实际并发，也未定位全部延迟原因。
- [回放下载](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip)或本地打开 `artifacts/relay/live/index.html`。重点看第 09、15、23、26 条，对应误点、执行中改口、截断保存、规划中改口。命令行编号从 0 开始。

**Duplex 的收益仍需验证。** [CPU 同序列 AB/BA 测量](../research/duplex_priority.json)中，常规调度分别检出 4/10 和 6/10，优先调度两轮均为 10/10，模拟编码调用合计从 21 次增到 34 次。两轮使用同一序列。优先组约 4.7–4.8 ms 的 P50 只统计已检出变化，编码器是 4 ms 的模拟器。[刷新测试](../research/duplex_vision.json)在等待和编码期间各注入 100 次动作边界，均未读到旧结果。

## 3. 从哪些代码开始

| 位置 | 作用 |
|---|---|
| `openskydive/atlas/semantic.py` | 本地 Qwen 和 `generate_stream_json` 接口。语言主干目前冻结 |
| `openskydive/relay/environment.py`、`studio/capture.py` | 隔离页面、浏览器截图、最新帧及受限动作派发 |
| `openskydive/relay/model.py`、`receipt.py` | Reader 从 RGB 定位。Effect 判通过、等待或重试。Receipt 比较草稿和保存画面，无法发现原草稿本身就写错 |
| `openskydive/relay/streams.py`、`runtime.py` | 流式规划、版本抢占、单写入者、动作后新帧验证。语言收到指令才开始解码，空闲时视觉持续运行 |
| `openskydive/relay/evaluate.py`、`audit.py`、`replay.py` | 任务、故障注入、评测、复核和回放。模拟器真值仅用于判分和生成训练监督 |
| `openskydive/duplex/streams.py`、`runtime.py` | `DuplexEyes`、`LanguageStream`、`DuplexPipeline`。支持注入外部组件。主线没有整套原生驱动或一键运行 Duplex 的入口 |
| `openskydive/duplex/plan_ir_v3.py`、`v3_language_route.py` | 可选 `plan_protocol="v3_complete"`，整份计划校验完成后才释放动作。前缀预备、提交门和开关校验仍是独立实验 |
| `tests/test_duplex_stream_priority.py`、`test_duplex_counterfactual.py` | 优先调度、抢占、重复取消、陈旧帧、故障及退出回归。后续适配必须保留这些约束 |

**已有实现的边界。** Relay 仍依赖固定应用词表、专用视觉类别、至多八步的目标序列和执行器规则。当前工作尚不能证明开放环境中的自主长期推理。早期分层循环、CUDA Graph、增量编码和动态对象记忆是可复用的独立实验，未全部接入 Relay 或 Duplex。

## 4. 接手后可直接运行

交接时的参考环境包含 RTX 5090、Python 3.12.13、`.venv`、`models/Qwen3.5-4B/`、`artifacts/relay/observer.pt` 和 `receipt.pt`。模型提交固定在 [backbone.json](../research/backbone.json)。新机器按[安装指南](./REPRODUCE.md)准备 Windows x64、uv、Edge 和 CUDA，使用 `main` 分支。新副本须另行下载主干并训练 Relay 视觉模块，离线回放 ZIP 不含权重。

```powershell
$py = ".\.venv\Scripts\python.exe"
git status -sb
uv pip check --python $py
$cases = (Get-ChildItem tests/test_duplex*.py).FullName
& $py -B -m pytest -q --tb=short $cases
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

交接时重新运行了 Duplex 测试，302 项通过。此前主线在本机保留训练产物、启用 CUDA 测试时全仓 421 项通过，包含这 302 项。新副本可能跳过依赖权重的测试。

确认 GPU 空闲后再运行下面的真模型测试。交互演示中可输入“先打开相机，再打开邮件，记录「周五开会」”，中途输入“改为打开日历”或“停”，空行退出。使用虚构数据，输入会进入日志。

```powershell
nvidia-smi
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q -rs tests
& $py -m openskydive.relay.evaluate --modes parallel serial --cases 8 14 22 25 --no-replay
& $py -m openskydive.relay --show --interactive
```

局部评测输出到 `artifacts/relay/relay_results.json`，再次运行会覆盖。完整评测会写入已跟踪的 `research/relay_results.json`。新实验建议使用单独输出目录，保留发布基线和回放。

## 5. 下一阶段建议按此顺序推进

以下保留交接时的实验设计和验收建议。当前进度与各分支的证据见[协作记录](https://github.com/XueNianOfficial/OpenSkydive/issues/2)。

### 第一步 · 只替换视觉调度，打通真实闭环

1. 从 Relay 现有 `Pipeline`、Qwen、视觉权重、执行器和判分器出发，增加可关闭的 Duplex 视觉适配层。先保持语言路径和验证器不变。Relay 为 960×576、12 个应用，Duplex 预设 960×600、8 个应用，直接替换整套管线会引入坐标、词表和动作语义差异。
2. 检查 `studio.capture.Latest` 的被动等待、故障传播和关闭行为。它没有直接声明 Duplex 所检查的 `continuous=True`。仅在确认读取不会触发额外采集后，通过适配器声明能力。为 Relay 的 `View.scores/cells/locate` 提供 `score_of/xy_of`，映射翻页目标 `>` 与 `page_flip`。位置只从模型预测取得。
3. 将解码忙碌标记、当前请求版本与目标、动作派发及完成时间传给视觉层。验证截图采集起点和原始编码来源均满足动作后的时间边界，同时检查帧序号及刷新代次。取消旧请求后立即阻止旧动作，等解码线程真正退出后再释放模型锁。视觉故障或关闭时禁止继续消费旧缓存。
4. 先跑上方四个代表任务，记录目标区域、超时刷新和正常编码各自的触发次数。增加一个可控的局部变化样例，断言优先路径确实被触发，防止配置已打开但接口不匹配而静默退回普通调度。

### 第二步 · 做可归因的配对消融

- 比较原始串行、原始并行、Duplex 常规限频、Duplex 优先视觉。保持模型、布局、故障、任务和判分一致。先复现 28 个固定任务，再加入未参与调参的新布局与长指令。建议每种条件至少重复 3 轮，轮换运行顺序，单列预热和失败。
- 逐条保存原始模型输出、请求版本、帧和编码来源、动作回执、重试、GPU 负载与显存。分别统计最终和严格成功率、改口成功率、失效后新增旧动作、漏检、编码次数、视觉决策、首动作、改口到新动作、端到端 P50/P95。停止任务单列停止延迟。用 CUDA 事件或性能分析器核对设备侧时间，避免把主机时间线交集当作 GPU 并发。
- **建议验收**　固定任务以 28/28 最终、至少 23/28 严格、10/10 改口或停止、0 个新增旧动作和 0 次陈旧观察通过为目标。先确认基线能复现。若优先视觉只是增加调用、尾延迟变差或正确率下降，继续保持可选，并保留负结果。达标后再单独比较流式前缀与 V3 完整计划。

### 第三步 · 回到持续推理和长期记忆

构造必须跨窗口记住隐藏信息、执行中多次改口、暂停后恢复、屏幕与旧记忆冲突的任务。对照无记忆、纯 GRU、纯循环 Transformer、分层混合模型。固定输入、训练预算和动作空间，增加延迟跨度与干扰对象，检查模型是否根据新证据修正剩余计划。先保留低延迟 GRU 基线，再用实验决定是否改动 Qwen 原生结构。

参考[阶段索引](../DEVELOPMENT.md)、[循环消融](../research/RECURRENT.md)、[流式中文](../research/STREAMING.md)、[动态对象记忆](../research/CONTINUUM.md)和[长程回忆](../research/STUDIO.md)。阶段 5 的约 8 ms 是三类意图判定，阶段 11 的 2,352 次低于 30 ms 是特定虚拟桌面的预热决策，均不能外推到通用桌面任务。

## 6. 暂缓项目和交付约定

- 保留 [研究快照 9d5f707](https://github.com/XueNianOfficial/OpenSkydive/blob/9d5f70753b5b83642c0891320e2fab1aed2de835/research/DUPLEX_STAGE15_CHECKPOINT_20261226.md) 供查阅。原分支 106 个提交，Duplex 测试 934 项通过、27 项失败。26 项涉及采集、训练和数据绑定基线，另 1 项测试初始化问题已在主线修复。不要整分支覆盖主线或修改冻结摘要来消除失败。
- 原生客户端仅留本地。保持真实桌面采集、键鼠注入和原生训练流程暂停。当前实验在自有隔离浏览器中完成，不把真实桌面数据、模型权重或个人日志提交到仓库。
- 下一次交付应包含可运行代码、回归测试、可复现命令、配对原始数据、失败案例、回放与中英文实验说明。明确区分结果来自模拟器、真实模型的隔离浏览器实验还是真实桌面。
