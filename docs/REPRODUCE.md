# 从空目录复现 Atlas

[底层原理](./INTERNALS.md) · [已发布的实验结果](../research/ATLAS.md) · [早期阶段的环境与脚本](../DEVELOPMENT.md)

## 只想看模型做了什么

直接下载[离线回放包](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip)，完整解压，双击根目录的 `index.html`。保留它和画面子目录的相对位置。回放包含 81 条产生点击的回归任务与 6 条专项试验，共 291 帧。其余 9 条应当停止的试验没有动作前截图，见 [JSON](../research/atlas_results.json)。

下载后的 ZIP 可用 PowerShell 核对，SHA-256 应与 [Release](https://github.com/XueNianOfficial/OpenSkydive/releases/tag/stage-13) 一致。

```powershell
Get-FileHash .\OpenSkydive-Atlas-replay.zip -Algorithm SHA256
```

## 1　安装与基础测试

本次实测使用 Windows x64、Python 3.12、NVIDIA RTX 5090 和 Microsoft Edge。[依赖锁](../uv.lock)限定了 Windows AMD64 环境。请先安装 Git、uv、Edge 和支持所用 PyTorch CUDA 构建的 NVIDIA 驱动。以下命令在 PowerShell 里运行，安装与下载需联网，模型运行时从本地读取。

```powershell
git clone --branch stage-13 https://github.com/XueNianOfficial/OpenSkydive.git
Set-Location OpenSkydive
uv sync --locked --extra desktop --link-mode copy
$py = ".\.venv\Scripts\python.exe"
uv pip check --python $py
& $py -m pytest -q -rs tests
```

首次测试会跳过依赖训练产物或显式 GPU 开关的用例。发布前在无模型和无缓存的代码副本上观察到 65 项通过、27 项跳过。检查跳过原因时保留 `-rs`。不需要提前跑完前十二阶段就能训练 Atlas。

## 2　下载冻结的主干

[模型版本](../research/backbone.json)固定到 Qwen3.5-4B 的具体提交。模型张量约 9.32 GB，此外还要给依赖、下载缓存、约 1.26 GB 的训练特征、日志与回放预留空间。仓库与离线回放均不包含模型权重。

```powershell
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
$hf = ".\.venv\Scripts\hf.exe"
& $hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
& $hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
& $py tools/check_env.py
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

`check_env.py` 在 CPU 上检查模型结构、权重分片头和处理器。最后一行的两个布尔值应当为 True。若读取不到 GPU，先检查驱动和虚拟环境。当前训练及在线入口依赖 CUDA 和 BF16。用 `nvidia-smi` 记录显卡型号、空闲显存和其他负载。尚未验证最低显存要求。

## 3　生成数据并训练

从这一步起，脚本会写入 `artifacts/atlas/` 并更新部分已跟踪的 `research/atlas_*.json`。若需保留自己的上一次实验，请先另存这些文件。发布时的基准始终可从 `stage-13` 标签读取。每条命令成功后再执行下一条。

```powershell
& $py -m openskydive.atlas.prepare
& $py -m openskydive.atlas.features
& $py -m openskydive.atlas.train
```

| 模块 | 关键文件 | 完成标志 |
|---|---|---|
| [prepare](../openskydive/atlas/prepare.py) | `text.pt`、`eval_text.pt`、`plans.json` | 12 个工具各有 7,680 维语言表示，训练与评测指令分开保存 |
| [features](../openskydive/atlas/features.py) | `train.pt` | 首批特征形状为 8 × 12 × 20 × 2,560，共处理 640 张图 |
| [train](../openskydive/atlas/train.py) | `update.pt`、`pointer.pt` | 日志出现 `student 1399` 并正常退出。教师阶段也保存同名文件，不能只凭文件存在判断训练完成 |

训练使用合成画面与坐标标签。训练随机种子和开发集划分见源码。GPU、驱动和推理库不同，训练结果与延迟可能变化。

## 4　交互验证

```powershell
& $py -m openskydive.atlas --show --interactive --layout orbit --seed 16203
```

在终端依次输入下列三行，等待每一轮执行结束，最后输入空行退出。

```text
打开相机
@请把刚打开的工具设为常用
先回到主页，再打开常用项
```

理想结果是先后打开相机、主页和相机，中途可能翻页。若直接引用未写入的常用项，程序会暂停。动作发送到本次启动的隔离 Edge 测试页。每次运行在 `artifacts/atlas/runs/<编号>/run.json` 保存用时、轨迹和实际命中记录。显示模式为便于观察，每次操作后额外等待 250 ms，请用下一节的评测入口测速。

## 5　评测、消融与打包

```powershell
& $py -m openskydive.atlas.holdout
& $py -m openskydive.atlas.evaluate
& $py -m openskydive.atlas.audit
& $py -m openskydive.atlas.verify
& $py -m openskydive.atlas.recovery
& $py -m openskydive.atlas.replay
& $py tools/package_replay.py
```

| 模块 | 要核对的内容 |
|---|---|
| [holdout](../openskydive/atlas/holdout.py) | 生成 30 条计划。对比 [模型原文与期望值](../research/atlas_holdout.json)，该组已用于开发调试 |
| [evaluate](../openskydive/atlas/evaluate.py) | 将预生成计划投到三套布局，检查 [90 个任务与 6 次专项试验](../research/atlas_results.json)，同步保存截图 |
| [audit](../openskydive/atlas/audit.py) | 核对 [四种视觉对照与三种写入策略](../research/atlas_audit.json)，静态定位和闭环任务分别统计 |
| [verify](../openskydive/atlas/verify.py) | 对 [12 条新说法](../research/atlas_fresh.json) 实时规划，检查原始语言输出和首次执行结果 |
| [recovery](../openskydive/atlas/recovery.py) | 读取本轮 evaluate 和 verify 的失败项，[单独复查](../research/atlas_recovery.json)。没有失败时可为空 |
| [replay](../openskydive/atlas/replay.py) | 校验帧数、动作和分段耗时后生成 `artifacts/atlas/live/index.html` |
| [package_replay.py](../tools/package_replay.py) | 只打包索引与本轮列出的帧，输出 `artifacts/atlas/OpenSkydive-Atlas-replay.zip` 和校验值 |

**复现实验时请保留第一次结果。** 复查会额外消耗时间，且只覆盖被选中的失败样本。新生成的回放包含本机的计时数据，文件哈希会变化。

## 6　回归与排错

```powershell
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q -rs tests
Remove-Item Env:OPENSKYDIVE_CUDA_TEST
git diff --stat -- research
```

- 只有 Atlas 权重时，早期阶段的部分集成测试仍会跳过。各阶段的训练步骤见[阶段索引](../README.md)。
- 找不到 `msedge` 时检查本机 Edge 安装。页面以固定 640 × 384 视口运行，替换分辨率需要同步修改网格、标签和 CUDA Graph。
- 训练显存不足时先检查其他进程。调整特征提取批量或训练批量后，请记录具体值，避免混用不同配置的基准。
- 回放缺图时先检查 `evaluate` 是否在本机完成。只克隆 JSON 不会生成截图，直接查看已发布结果可以使用离线包。
- 反馈问题时请附显卡、驱动、依赖版本、布局、种子、复现指令与首个错误。请勿提交私人屏幕内容或凭据。欢迎[提供不同硬件上的复现结果或赞助实验](../SPONSORS.md)。
