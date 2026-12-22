# OpenSkydive 本地开发

**当前版本**　从 [Atlas 复现指南](./docs/REPRODUCE.md) 开始。另见[第十三阶段](./research/ATLAS.md)、[第十二阶段](./research/STUDIO.md)、[第十一阶段](./research/CONTINUUM.md)。下文记录早期阶段的开发流程。文中提及的权重和回放需要在本地生成。

第十阶段的 [motor](./openskydive/motor/) 根据单帧画面和模型记忆逐步操作云港桌面。使用 `python -m openskydive.motor --task split --seed 31184 --layout 592703` 运行联合权重。见[复现命令、消融结果与边界](./research/MOTOR.md)和逐步回放（本地生成的 `artifacts/motor/live/index.html`）。

第九阶段新增[视觉点击定位和分段改派](./research/GROUNDING.md)。在[云港桌面](./research/harbor.html)的任务菜单中可独立设置布局编号。定位器、采集、训练、对照与回放生成见 [grounding](./openskydive/grounding/)。

第八阶段将冻结的 Qwen 视觉编码器和新训练的 GRU、循环 Transformer 接入云港。见[桌面策略的训练、测试和已知限制](./research/PILOT.md)与 [pilot 源码](./openskydive/pilot/)。模型决策回放（本地生成的 `artifacts/pilot/live/index.html`）由评测截图生成。

第七阶段新增[云港虚拟桌面](./research/harbor.html)，可离线操作。见[场景、Python 接口与样本生成](./research/DESKTOP.md)及 [desktop 源码](./openskydive/desktop/)。

第六阶段的[视觉预测与实测报告](./research/PREDICTIVE.md)介绍如何使用 `openskydive/predictive/`。可先打开[离线回放](./research/predictive_replay.html)，查看点击丢失、意外移动、领取失败及封路后的修正。

第五阶段在第四阶段执行器上接入[流式指令控制器](./openskydive/streaming/controller.py)。[运行方式、保护策略和延迟数据](./research/STREAMING.md)包含 RTX 5090 的 GPU 集成测试和复现命令。

第四阶段的[分层循环模型和消融报告](./research/RECURRENT.md)位于 `openskydive/recurrent/`。复用第二、三阶段的指令和视觉编码权重。训练、评测和并发演示命令见报告末尾。

第三阶段的[像素输入、跨帧建图和实时修订实验](./research/PIXELS.md)位于 `openskydive/pixels/`，使用第二阶段的规划器和新训练的视觉网络。可直接查看[离线回放](./research/pixel_replay.html)。

第二阶段的[训练、对照实验和在线改口演示](./research/ROUTES.md)位于 `openskydive/routes/`，复用下方第一阶段的特征与动作头。两阶段权重分开保存。

在 Windows x64 的项目根目录运行 PowerShell。使用 Python 3.12、PyTorch 2.12.1 + CUDA 13.2、torchvision 0.27.1 和 Transformers 5.27.1。依赖版本固定在 [uv.lock](./uv.lock)，无需修改系统 Python。

## 已安装环境的离线检查

```powershell
uv pip check --python .venv\Scripts\python.exe
.\.venv\Scripts\python.exe tools/check_env.py
# 可选，加载完整权重并测试中文看图问答，使用两条 CPU 线程
.\.venv\Scripts\python.exe tools/check_env.py --generate
```

离线检查禁用 CUDA，读取模型配置、两个权重分片的文件头，并检查中文图文处理器。它不重新计算文件哈希。

## 首次安装或在其他机器上复现

需要 uv 和 Hugging Face CLI。检查点来自 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，项目记录了确切提交。完整模型目录与虚拟环境均不纳入版本控制。

```powershell
uv sync --locked --extra desktop --link-mode copy
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
```

## GPU 预检

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
```

每 5 秒用 nvidia-smi 读取 GPU 0。利用率不超过 15% 且空闲显存至少 20480 MiB 持续 30 秒后返回。参数可通过 `--max-util`、`--min-free`、`--seconds` 调整。脚本只检查，不占用、预留显卡或终止其他进程。开始任务前需确认负载没有重新升高。

## 运行已训练原型

根目录下已保存 `artifacts/policy.safetensors`。演示使用本地 Qwen 编码新渲染的界面与中文指令，在 CPU 上并行调度动作分支与状态更新。仅操作内存中的模拟指针，不读取真实屏幕或操作系统键鼠。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe -m openskydive.demo }
```

## 从冻结骨干复现

下列命令按顺序重建缓存、训练新增层、评估并运行测试，会覆盖 artifacts 中本轮的同名输出。原始 Qwen 权重不变。

```powershell
.\.venv\Scripts\python.exe tools/wait_gpu.py
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed' }
foreach ($stage in 'encode','train','evaluate','demo') {
    .\.venv\Scripts\python.exe -m "openskydive.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
}
.\.venv\Scripts\python.exe -m pytest -q
```

### 结构

- [特征提取](./openskydive/encode.py) 冻结 Qwen3.5-4B。视觉取 8×12 网格，文字取加入固定任务提示后最后一个非填充词元的隐藏状态。两路各 2560 维。训练使用 24 种布局 × 5 种指针状态的像素编码和 60 个中文短句编码。仅部分布局进入优化。
- [双分支模型](./openskydive/policy.py) 共享 512 维表征。快速分支预测指向、等待、取消及目标象限，慢分支用 GRU 更新任务状态，并辅助预测目标。新指令可直接影响当步动作，下一画面包含上一步指针反馈。共训练 5,070,985 个参数，150 次更新，每次 48 条 9 步序列。
- [运行时](./openskydive/runtime.py) 接收增量指令并维护版本。慢分支的迟到结果不能覆盖更新的指令。已处理、过期帧及停止后的动作都不提交。[测试](./tests/test_stream.py) 主动阻塞慢分支，验证改口仍能生效。推理分支可以在 CPU 上并发调度，当前演示的输入编码仍为逐帧串行，未验证 GPU 内核并行或长时推理。

### 2026-12-21 本机结果

固定种子 6789，留出 4 个未训练布局。每组 512 条 9 步序列，随机中途改口，末尾固定等待与取消。完整通过要求所有动作及指向位置都正确。对照组使用同一模型权重，分别替换为保存最近指令或不保存状态。以下为同步批量评估，异步行为另用测试验证。

| 指令组 | 双分支整段通过 | 保存最近指令 | 无状态 |
|---|---:|---:|---:|
| 熟悉措辞 | 512/512 | 512/512 | 0/512 |
| 第一轮改写，开发时已看过结果 | 512/512 | 512/512 | 0/512 |
| 新留出的 12 条措辞 | 203/512 | 203/512 | 0/512 |

第一轮只训练 12 条措辞时，改写整段通过率为零。第二轮同时扩充到 60 条并增加固定任务提示，无法单独归因。新留出组逐步正确率 75.48%，改口当步 62.89%。这说明需要保留上下文，但目前任务没有证实 GRU 优于保存最近指令。任务只有四种颜色、四个固定象限和六种意图，未覆盖语音、拖动、任意坐标、复杂推理或真实软件。

RTX 5090 上，预热后 24 次单图编码，中位附近耗时 38.0 ms，p95 40.3 ms，特征提取峰值分配约 8959 MiB。单次端到端演示 6 步全部正确，模型加载后首个冷请求 13.84 秒，后续带新文字的三步约 175–180 ms，仅刷新画面的两步约 41–42 ms。文本计算使用 PyTorch 回退实现，未安装额外融合算子。上述是本机小样本数据，不能推断完整桌面速度。

本机记录保存在 `artifacts/encoder.json`、`metrics.json`、`challenge.json` 和 `demo.json`。第一轮文件位于 `artifacts/baseline/`。建议下一轮加入依赖早期条件的指令，如“回到刚才选中的颜色”，用配对输入检查长程状态是否真正有用。
