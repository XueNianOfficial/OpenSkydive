# OpenSkydive 本地开发与早期原型记录

简体中文 | [English](./DEVELOPMENT.en.md) · [项目首页](./README.md) · [Relay 与 Atlas 复现指南](./docs/REPRODUCE.md)

当前主线版本请直接从 [Relay 与 Atlas 复现指南](./docs/REPRODUCE.md) 开始。下文汇总各历史阶段的源码与报告入口，并保留第一阶段原型环境、离线检查和初始实验记录。文中涉及的模型权重与本地回放均需在本地生成。

## 各阶段源码与文档索引

| 阶段 | 模块路径 | 报告与回放入口 | 说明 |
|---|---|---|---|
| 中文导航 · 研究 | [四种语言入口](./openskydive/navigation/) | [逐题结果与回放](./research/NAVIGATION.md) | 360 次真实生成。独立作者明确题中文正确 22/27、非明确题接纳 21/37；contextual 全部在解码前拒绝。无动作 |
| 在线记忆 · 研究 | [隔离页面与验证](./openskydive/online/) | [实际执行和影子消融](./research/ONLINE_RECALL.md) | 16 个 CPU 会话，Delta 实际导航 352/352，字典重放同分。预定义命令，首次派发 52/352 低于 30 ms |
| Flow · 增量读图 | [合成图标读取器](./openskydive/flow/tile_reader.py) | [复用条件与验证](./research/FLOW_TILES.md) | 比较跨行边界和状态条，保留同名、暂时禁用目标。离线实验，不派发动作 |
| Flow · 调度 | [循环策略](./openskydive/flow/multirate.py) · [区间时钟](./openskydive/flow/gap_clock.py) | [中断与恢复](./research/FLOW_MULTIRATE.md) · [掉帧复核](./research/FLOW_GAP_CLOCK.md) | 用合成事件分开测试慢记忆更新与额外采样。逐帧动作、失败和成本均可复核 |
| 设备追踪 · 研究 | [Reader 与 Qwen](./openskydive/overlap/) | [实测时间线与回放](./research/OVERLAP.md) | 已记录的核函数交集：双图 4.379775 ms（事后重放核验），原生 0.224830 ms。两份追踪都可能漏记，完整交集未知 |
| 15 · 独立验收 | [离线审计](./openskydive/duplex/device_overlap_audit.py) | [窗口归因](./research/NSYS_OVERLAP.md) · [关闭竞态](./research/shutdown_races.md) · [中文导航负结果](./research/duplex_navigation_blind64_report.md) | 中文导航候选在已使用的盲测中未接纳任何明确请求（0/27） |
| Flow · 研究 | [视频与计时](./openskydive/flow/) | [采集对照](./research/FLOW.md) · [时间戳](./research/FLOW_CLOCK.md) · [记忆与时钟](./research/FLOW_TIME.md) | 隔离页面的变化识别、排队和时间感知。实验入口独立于默认操作策略 |
| 15 · 解码实验 | [可选 CUDA Graph](./openskydive/fastdecode/) | [纯语言与浏览器对照](./research/FASTDECODE.md) | 两批各 640 次正式闭环。固定前缀流式首动作中位数 32.666 / 26.245 ms，7 次改口前多访问，默认入口不变 |
| 15 · Duplex | [调度器](./openskydive/duplex/) · [隔离评测](./openskydive/paired/) | [主线复现](./research/DUPLEX.md) · [配对实验](./research/PAIRED.md) | 真模型闭环 448 条固定、192 条新题、256 条语言对照；瞬变探针单独计分。V3 有漏做重复项和弃答，保留默认入口 |
| 14 · Relay | [openskydive/relay](./openskydive/relay/) | [RELAY.md](./research/RELAY.md) · [回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) | 持续视觉感知、计划抢占和可学习的操作验证 |
| 13 · Atlas | [openskydive/atlas](./openskydive/atlas/) | [ATLAS.md](./research/ATLAS.md) · [INTERNALS.md](./docs/INTERNALS.md) | 语言条件全屏视觉定位与可学习记忆更新 |
| 12 · Studio | [openskydive/studio](./openskydive/studio/) | [STUDIO.md](./research/STUDIO.md) | 异步桌面采集、动态对象发现与长程延迟回忆 |
| 11 · Continuum | [openskydive/continuum](./openskydive/continuum/) | [CONTINUUM.md](./research/CONTINUUM.md) | 全屏视觉注意力、动态对象记忆与多会话抢占 |
| 10 · Motor | [openskydive/motor](./openskydive/motor/) | [MOTOR.md](./research/MOTOR.md) | 根据单帧画面与模型记忆逐步操作云港桌面；联合权重示例：`python -m openskydive.motor --task split --seed 31184 --layout 592703`；本地回放 `artifacts/motor/live/index.html` |
| 9 · Grounding | [openskydive/grounding](./openskydive/grounding/) | [GROUNDING.md](./research/GROUNDING.md) · [harbor.html](./research/harbor.html) | 视觉点击定位与分段中文改派；云港任务菜单支持独立设置布局编号 |
| 8 · Pilot | [openskydive/pilot](./openskydive/pilot/) | [PILOT.md](./research/PILOT.md) | 冻结 Qwen 视觉编码器接入 GRU 与循环 Transformer；本地回放 `artifacts/pilot/live/index.html` |
| 7 · 云港桌面 | [openskydive/desktop](./openskydive/desktop/) | [DESKTOP.md](./research/DESKTOP.md) · [harbor.html](./research/harbor.html) | 可离线操作的云港虚拟桌面、Python 接口与示范样本生成 |
| 6 · Predictive | [openskydive/predictive](./openskydive/predictive/) | [PREDICTIVE.md](./research/PREDICTIVE.md) · [predictive_replay.html](./research/predictive_replay.html) | 动作结果预测与画面纠错（含点击丢失、意外移动、领取失败与封路修正） |
| 5 · Streaming | [openskydive/streaming](./openskydive/streaming/) | [STREAMING.md](./research/STREAMING.md) | 接入[流式指令控制器](./openskydive/streaming/controller.py)、CUDA Graph 与提前退出 |
| 4 · Recurrent | [openskydive/recurrent](./openskydive/recurrent/) | [RECURRENT.md](./research/RECURRENT.md) | 分层循环模型与记忆消融，复用第 2、3 阶段语言与视觉权重 |
| 3 · Pixels | [openskydive/pixels](./openskydive/pixels/) | [PIXELS.md](./research/PIXELS.md) · [pixel_replay.html](./research/pixel_replay.html) | 像素输入、跨帧建图与在线修订，复用第 2 阶段规划器 |
| 2 · Routes | [openskydive/routes](./openskydive/routes/) | [ROUTES.md](./research/ROUTES.md) | 跨时间步推理与执行中改口，复用第 1 阶段特征与动作头（权重分开保存） |

## 基础运行环境

以下第一阶段及通用检查命令均在 Windows x64 项目根目录的 PowerShell 中执行。环境锁定为 Python 3.12、PyTorch 2.12.1 + CUDA 13.2、torchvision 0.27.1 与 Transformers 5.27.1，完整依赖见 [uv.lock](./uv.lock)，无需改动系统 Python。

### 已安装环境的离线检查

```powershell
uv pip check --python .venv\Scripts\python.exe
.\.venv\Scripts\python.exe tools/check_env.py
# 可选：加载完整权重并测试中文看图问答（使用两条 CPU 线程）
.\.venv\Scripts\python.exe tools/check_env.py --generate
```

离线检查会禁用 CUDA，读取模型配置与两个权重分片的文件头，并验证中文图文处理器；不会重新计算完整文件哈希。

### 首次安装或跨机复现

需要 `uv` 与 Hugging Face CLI。主干模型来自 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，具体提交固定在 `research/backbone.json`。完整模型目录与虚拟环境均不纳入 Git 版本控制。

```powershell
uv sync --locked --extra desktop --link-mode copy
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
```

### GPU 预检

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
```

脚本每 5 秒调用 `nvidia-smi` 读取 GPU 0，在利用率不超过 15% 且空闲显存至少 20,480 MiB 持续 30 秒后返回。可通过 `--max-util`、`--min-free`、`--seconds` 调整阈值。脚本只做只读检查，不占用或预留显卡，也不终止其他进程；正式启动任务前仍需确认负载没有重新升高。

## 第一阶段原型：运行与复现

### 运行已训练原型

根目录下若已生成 `artifacts/policy.safetensors`，可直接运行演示。演示会用本地 Qwen 编码新渲染画面与中文指令，在 CPU 上并发调度动作分支与状态更新。所有操作仅作用于内存中的模拟指针，不读取真实屏幕，也不操作操作系统键鼠。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe -m openskydive.demo }
```

### 从冻结主干复现

以下命令依次重建特征缓存、训练新增层、运行评测与演示，会覆盖 `artifacts/` 下本轮的同名产物；原始 Qwen 权重保持不变：

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed' }
foreach ($stage in 'encode','train','evaluate','demo') {
    .\.venv\Scripts\python.exe -m "openskydive.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
.\.venv\Scripts\python.exe -m pytest -q
```

### 原型结构

- **[特征提取](./openskydive/encode.py)：** 冻结 `Qwen3.5-4B`。视觉取 8 × 12 网格特征，文本取拼接固定任务提示后最后一个非填充 token 的隐藏状态，两路各 2,560 维。训练数据包含 24 种布局 × 5 种指针状态的像素编码和 60 条中文短句编码，仅部分布局参与优化。
- **[双分支模型](./openskydive/policy.py)：** 共享 512 维表征。快速分支预测指向、等待、取消及目标象限；慢分支用 GRU 更新任务状态并辅助预测目标。新指令可直接作用于当步动作，下一帧包含上一步指针反馈。可训练参数 5,070,985 个，优化 150 步，每批 48 条 9 步序列。
- **[运行时](./openskydive/runtime.py)：** 接收增量指令并维护版本号。慢分支迟到结果不能覆盖更新的指令；已处理帧、过期帧及停止后的动作均不提交。[测试](./tests/test_stream.py)通过主动阻塞慢分支，验证改口仍能即时生效。推理分支可在 CPU 上并发调度，但当前演示的输入编码仍为逐帧串行，未验证 GPU 内核并行或长时推理。

### 2026-12-21 本机结果

固定随机种子 6789，留出 4 个未训练布局。每组 512 条 9 步序列，中途随机改口，末尾固定为等待与取消。整段通过要求全部动作与指向位置均正确。对照组复用同一权重，分别替换为“仅保存最近指令”和“无状态”。下表为同步批量评测结果，异步打断由单元测试另行验证。

| 指令组 | 双分支整段通过 | 保存最近指令 | 无状态 |
|---|---:|---:|---:|
| 熟悉措辞 | 512/512 | 512/512 | 0/512 |
| 第一轮改写（开发时已查看过结果） | 512/512 | 512/512 | 0/512 |
| 新留出的 12 条措辞 | 203/512 | 203/512 | 0/512 |

第一轮仅用 12 条措辞训练时，改写整段通过率为 0。第二轮同时扩充到 60 条并加入固定任务提示，两项改动无法单独归因。新留出组的逐步正确率为 75.48%，改口当步正确率为 62.89%。结果说明任务需要保留上下文，但尚未证明 GRU 优于“只保存最近指令”。该任务仅含四种颜色、四个固定象限与六种意图，未覆盖语音、拖动、任意坐标、复杂推理或真实软件。

在 RTX 5090 上，预热后 24 次单图编码中位耗时约 38.0 ms，P95 为 40.3 ms，特征提取峰值显存分配约 8,959 MiB。单次端到端 6 步演示全部正确：模型加载后首个冷请求耗时 13.84 秒，后续带新文字的三步约 175–180 ms，仅刷新画面的两步约 41–42 ms。文本计算采用 PyTorch 回退实现，未安装额外融合算子。上述数字属于小样本本机测量，不能直接外推为完整桌面速度。

本机记录保存在 `artifacts/encoder.json`、`artifacts/metrics.json`、`artifacts/challenge.json` 与 `artifacts/demo.json`，第一轮基线位于 `artifacts/baseline/`。后续阶段（从第二阶段起）据此引入了依赖早期条件的指令与长程状态检验。
