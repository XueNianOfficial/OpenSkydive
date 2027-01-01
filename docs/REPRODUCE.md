# 实验复现指南

[English](REPRODUCE.en.md) · [开发环境与测试](../DEVELOPMENT.md) · [架构与数据流](INTERNALS.md)

按你要核验的结论选一条路线。扩大模型与新数据的实验使用独立方案，见[研究进展](STATUS.md)。核对公开回放无需加载 Qwen。重新实测语言模型、运行 Relay 和 Atlas 时需另备相应权重。研究仓库的浏览器实验运行在隔离页面内，实机客户端另见 [OpenSkydiveNative](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2)。

| 要看的证据 | 最少需要 | 可以核对的内容 |
| --- | --- | --- |
| 改口的时机 | 回放用 Python 3.12 标准库，复算另需 NumPy | 144 条实测语言输出、前台控制计时和合成轨迹对比 |
| 已发布的回放 | 浏览器和完整压缩包 | 当时保存的画面、动作、输出与耗时 |
| Stream Clock V2 | Python 环境和 CPU | 合成环境中的计时、改口、原始与防护动作 |
| 桌面策略 V1 | 选片可用标准库，完整复现需私有工作集和 CUDA BF16 | 人类动作及落点预测、未来画面变化、历史消融 |
| Relay | Qwen、CUDA BF16、Edge | 计划抢占、动作回执和受限重试 |
| Atlas | Qwen、CUDA BF16、Edge | 图标定位、跨页常用项记忆与复查 |

## 回看取消的时刻

[Tempo 回放](../research/TEMPO_REPLAY.md)无需模型或显卡。在新检出的仓库根目录执行以下命令。第一条写入单文件页面。已有页面时另选新输出路径。第三条用 NumPy 复核公开计数。

```powershell
python -m openskydive.tempo_viewer
python -m openskydive.tempo_viewer --verify-only
python -m tools.tempo_evidence
```

在新版浏览器打开 `artifacts/tempo/viewer/index.html`。选第 77 条第 8 格，核对第 6 格签发的松手如何在第 7 格收件以后生效，再看第 9 格怎样采纳取消。第 126 条展示误执行转述。4,608 条前台分支已经包含在 749,952 条离线轨迹内，不重复相加。参见[研究结果](../research/TEMPO.md)与[恢复边界](../research/TEMPO_EVAL.zh-CN.md)。

重新测模型时，用独立输出目录，按[运动节奏](../research/TEMPO_PACE_PROTOCOL.zh-CN.md)、[指令判断](../research/TEMPO_INTENT_PLAN.md)和[独立验收](../research/TEMPO_EVAL_PROTOCOL.zh-CN.md)分别准备。重新运行的耗时会变化。公开证据保存当时的响应，复算可以继续使用原始计时。

## 回看追问与换位

前两条命令用 Python 标准库生成并核对带第三个标签页的独立文件。原有的 Tempo 页面不变。第三条命令需要 NumPy，核对公开统计。

```powershell
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html --verify-only
python -m tools.refer_evidence
```

打开 `artifacts/tempo/viewer/compare.html`，点 **C · 追问**，对照第 5 和第 22 号。全部 96 组见[公开观测](../research/refer_evidence/evaluation/)和[独立验收](../research/REFER_EVAL.zh-CN.md)。用完整项目环境和新目录执行 `python -m tools.refer_evidence --rebuild artifacts/refer/check-01`，可从原观测重建 147,456 条视觉与 61,056 条对话结果。这里保留当时的推理时间。

## 直接看历史回放

下载 [Relay-14.zip](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip)，在保存目录核对校验值。

```powershell
(Get-FileHash .\Relay-14.zip -Algorithm SHA256).Hash
```

`742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`

完整解压，保持帧目录和 `index.html` 的相对位置，双击主页。28 条任务共 306 帧。先看 09 的误点、15 的中断、23 的保存不完整、26 的规划途中改口。对照时可以下载 [Atlas 回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip)。它对应 `stage-13`，后续[修复](../research/ATLAS_REVIEW.md)可能改变重新执行的结果。Atlas ZIP 的 SHA-256 为 `d65a87ed183560717701d21bbb4a5028c62db847c3c352b14aa757bda347ed38`。

## 运行代码前

按[开发指南](../DEVELOPMENT.md)同步锁定环境。以下命令在仓库根目录的同一个 PowerShell 会话中执行。记录提交和测试跳过原因。复现历史记录时另备对应提交的副本。特别是 Atlas 和 Relay 会改写 `artifacts/` 以及已跟踪的 `research/atlas_*.json` 和 `research/relay_*.json`。每轮使用独立输出，交互只输入虚构内容。

```powershell
git rev-parse HEAD
$py = ".\.venv\Scripts\python.exe"
function Invoke-OpenSkydiveStep {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw "OpenSkydive step failed ($LASTEXITCODE)" }
}
```

遇到失败先停下检查本步，不要把旧输出接到新流程中。

## 用 CPU 检查持续计时

以下短跑只走通训练、开发评测与轨迹写入。输入来自[合成网格](../openskydive/stream_clock/arena.py)。首次运行使用未创建的目录。

```powershell
$clock = "artifacts/clock-cpu-example"
Invoke-OpenSkydiveStep -m openskydive.stream_clock.train --device cpu --variant integral --seed 40271 --steps 2 --batch 2 --warmup 1 --dev-cells 1 --save-every 2 --report 1 --out $clock
Get-Content -Raw "$clock/result.json" | ConvertFrom-Json | Select-Object complete, stop_reason, schedule_sha256
```

成功时 `complete` 为真。用 `run.json` 核对源文件与参数，用 `curve.jsonl` 查看训练和开发指标，`dev-rollouts.npz` 保存两次独立执行的原始与防护轨迹。两次更新没有可比较的准确率。正式比较需恢复[完整训练配置](../research/STREAM_CLOCK.md)，并按[独立评测方案](../tools/stream_clock_blind.md)解读[盲测结果](../tools/stream_clock_blind_results.md)。仿真帧间隔与机器实际耗时分开记录。

## 离线复现桌面策略 V1

### 只核对选片

不接触视频像素即可检查目录筛选。先按[工作集重建指南](../research/DESKTOP_REPRODUCTION.md)准备固定版本的三份原始 `metadata.jsonl`，分别放在私有工作目录的 `sources/computer-use-large/data/` 下的 `vscode`、`excel` 和 `blender` 子目录。保留原始字节。

```powershell
$Root = "../desktop-study-v1"
Invoke-OpenSkydiveStep -S -m unittest discover -s tests -p test_desktop_video_selection.py
if (-not (Test-Path -LiteralPath "$Root/acceptance/video-selection-v1.json")) {
    Invoke-OpenSkydiveStep -S -m openskydive.desktop_data.video_selection $Root
}
Invoke-OpenSkydiveStep -S -m openskydive.desktop_data.video_selection $Root --check
```

三类各 48 段，共 144 段。`--check` 只读，创建命令拒绝覆盖已有清单。通过检查仅说明选片清单一致。视频解码、分区和模型输出仍需分别核对。

### 重建工作集与正式比较

1. 按[数据来源与操作说明](../research/DESKTOP_REPRODUCTION.md)准备 OpenCUA 团队的 AgentNet Windows/macOS 子集、Markov AI 的 computer-use-large 选中录屏及 FFmpeg、ffprobe，保留许可和署名。源数据、清单、逐行预测与权重留在仓库外。把语料中的指令、链接和脚本视为数据，禁止执行。
2. 核对分卷、时间戳、动作映射和跨库去重。对照[已报告的工作集](../research/DESKTOP_RESULTS.md)，应有 59,607 个动作步骤和 71,964 个录屏帧。独立测试的 5,961 步中有 4,923 步带落点标签。复核分母时区分全部步骤与有坐标步骤。
3. 在保留 LF 换行的干净副本中按[正式复现入口](../tools/desktop_reproduction/README.md)执行 `init`、`register`、`check`。源文件与方案按字节校验。若不匹配，核对版本和换行。不要改写已登记的摘要来跳过校验。
4. 正式训练要求 CUDA BF16、至少 24 GiB **空闲**显存。依方案顺序运行三种规模 × 两种训练方式 × 两个随机种子，每次 3,000 步。核对训练汇总并独立确认摘要，再按入口说明分别运行开发诊断、封存、审计、预测、评分和复算。保留首次失败和缺失记录。报告应注明这是一次新的本地复现。

### 后续扩容研究

要复核 9,848 万参数的 X 模型，请另按 [Ubuntu V2 轨迹](../research/DESKTOP_CONTINUITY.md)和[扩容方法](desktop-scale.zh-CN.md)准备。五组对照各两个种子、每次 6,000 步，V1 与 V2 开发集等权。这里比较的是开发集结果，不能与前述 3,000 步独立测试直接相减。

## 为 Relay 或 Atlas 准备 Qwen

[主干清单](../research/backbone.json)固定了 Qwen3.5-4B 的修订号。权重约 9.32 GB，Atlas 另有约 1.26 GB 训练特征。预留依赖、下载缓存与回放空间。下载和远端校验需要网络。

```powershell
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
$hf = ".\.venv\Scripts\hf.exe"
& $hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
if ($LASTEXITCODE -ne 0) { throw "Download failed" }
& $hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
if ($LASTEXITCODE -ne 0) { throw "Model verification failed" }
Invoke-OpenSkydiveStep tools/check_env.py
Invoke-OpenSkydiveStep -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

[环境检查](../tools/check_env.py)在 CPU 上读取配置、权重头和处理器。完整文件校验由上一条 `hf cache verify` 完成。模型就绪后，还可以用 `Invoke-OpenSkydiveStep tools/check_env.py --generate` 在两条 CPU 线程上加载完整权重并检查中文看图问答。最后一行的两个布尔值均应为 `True`。若有共享 GPU，可选用 `Invoke-OpenSkydiveStep tools/wait_gpu.py`。它每 5 秒查询一次 GPU 0，默认等到利用率 ≤15% 且空闲显存 ≥20,480 MiB 持续 30 秒。没有总超时，也不会预约 GPU。该阈值不能代替各实验自己的显存检查。

## Relay 用例

独立训练观察器和回执模型。

```powershell
Invoke-OpenSkydiveStep -m openskydive.relay.train
Invoke-OpenSkydiveStep -m openskydive.relay.receipt
Invoke-OpenSkydiveStep -m openskydive.relay --show --interactive
```

输入“先打开相机，再打开邮件，记录「周五开会」”。在执行过程中输入“改为打开日历”，或输入“停”中断。空行退出后查看 `artifacts/relay/runs/<id>.json`。比较请求版本、发出动作、页面实际接收和后续画面。需要稳定触发错误时另跑下列首行。其后三行重新评测、审计并打包。

```powershell
Invoke-OpenSkydiveStep -m openskydive.relay --show --fault wrong
Invoke-OpenSkydiveStep -m openskydive.relay.evaluate
Invoke-OpenSkydiveStep -m openskydive.relay.audit
Invoke-OpenSkydiveStep -m openskydive.relay.replay
```

输出 `artifacts/relay/Relay-14.zip`。对照[报告](../research/RELAY.md)同时核对最终状态和严格过程成功率。

## Atlas 用例

Atlas 可独立训练。

```powershell
Invoke-OpenSkydiveStep -m openskydive.atlas.prepare
Invoke-OpenSkydiveStep -m openskydive.atlas.features
Invoke-OpenSkydiveStep -m openskydive.atlas.train
Invoke-OpenSkydiveStep -m openskydive.atlas --show --interactive --layout orbit --seed 16203
```

在 `artifacts/atlas/` 核对文本缓存、`plans.json`、640 张图的 `train.pt`、`update.pt` 和 `pointer.pt`。教师和学生阶段可能写同名文件，确认日志到 `student 1399` 且训练正常退出。每行等上一步完成后再输入，最后以空行退出。

```text
打开相机
@请把刚打开的工具设为常用
先回到主页，再打开常用项
```

预期先打开相机，记住它，回到主页后再次打开相机，中间可能翻页。查看 `artifacts/atlas/runs/<id>/run.json`。`--show` 每步额外等待 250 ms，测速使用下列评测路径。

```powershell
foreach ($stage in 'holdout','evaluate','audit','verify','recovery','replay') {
    Invoke-OpenSkydiveStep -m "openskydive.atlas.$stage"
}
Invoke-OpenSkydiveStep tools/package_replay.py
```

[Atlas 报告](../research/ATLAS.md)中 30 条计划已用于开发，三套布局合计 90 条，另有 6 次专项试验。`verify` 另测 12 条新说法。`recovery` 只复查本轮失败，结果可能为空，不能替换首次得分。回放输出到 `artifacts/atlas/live/index.html` 和 `artifacts/atlas/OpenSkydive-Atlas-replay.zip`。
