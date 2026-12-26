# 从空目录复现 Relay 与 Atlas

简体中文 | [English](./REPRODUCE.en.md) · [项目首页](../README.md) · [底层原理](./INTERNALS.md) · [已发布实验结果](../research/ATLAS.md) · [早期阶段环境与脚本](../DEVELOPMENT.md)

## 离线查看两代回放

完整解压 [Relay-14.zip](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) 后打开 `index.html`，保留帧目录的相对位置。无需 GPU 或模型。28 条任务共 306 帧，建议从第 09 条误点、第 15 条中断、第 23 条保存不完整和第 26 条规划中改口看起。

[Atlas 离线回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) 对应 `stage-13`。下文使用包含 [Atlas 修复](../research/ATLAS_REVIEW.md)的 `stage-14`。已有工作副本可以跳过克隆和切换目录。

```powershell
Get-FileHash .\Relay-14.zip -Algorithm SHA256
```

SHA-256 `742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`

## 1. 安装与基础测试

本次实测环境为 Windows x64、Python 3.12、NVIDIA RTX 5090 与 Microsoft Edge。[uv.lock](../uv.lock) 锁定了 Windows AMD64 依赖。开始前请先安装 Git、uv、Microsoft Edge，以及支持所用 PyTorch CUDA 构建的 NVIDIA 驱动。以下命令均在 PowerShell 中执行；安装与模型下载需要联网，模型运行时仅从本地读取。

```powershell
git clone --branch stage-14 https://github.com/XueNianOfficial/OpenSkydive.git
Set-Location OpenSkydive
uv sync --locked --extra desktop --link-mode copy
$py = ".\.venv\Scripts\python.exe"
uv pip check --python $py
& $py -m pytest -q -rs tests
```

首次运行测试会自动跳过依赖训练产物或显式 GPU 开关的用例。保留 `-rs` 可查看每项跳过原因。训练 Atlas 不需要先运行前十二阶段。

## 2. 下载冻结的主干模型

[backbone.json](../research/backbone.json) 将主干固定到 `Qwen3.5-4B` 的特定提交。模型权重约 9.32 GB，另需为依赖、下载缓存、约 1.26 GB 的训练特征、日志与回放预留磁盘空间。代码仓库和离线回放包均不包含模型权重。

```powershell
$m = Get-Content -Raw research/backbone.json | ConvertFrom-Json
$hf = ".\.venv\Scripts\hf.exe"
& $hf download $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B
& $hf cache verify $m.model_id --revision $m.revision --local-dir models/Qwen3.5-4B --fail-on-missing-files
& $py tools/check_env.py
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

`tools/check_env.py` 在 CPU 上检查模型配置、权重分片头与处理器。最后一行输出的两个布尔值均应为 `True`；若检测不到 GPU，先排查驱动与虚拟环境。当前训练与在线入口依赖 CUDA 和 BF16。建议运行 `nvidia-smi` 记录显卡型号、空闲显存及其他进程负载；最低显存门槛尚未验证。

## 完成第 1、2 步后运行 Relay

下方第 3 至 6 步仅适用于 Atlas。Relay 单独训练视觉模块。重跑前请备份 `artifacts/relay/` 和受版本控制的 `research/relay_*.json`，输入会写入日志，请使用虚构数据。

```powershell
& $py -m openskydive.relay.train
& $py -m openskydive.relay.receipt
& $py -m openskydive.relay --show --interactive
```

输入“先打开相机，再打开邮件”，执行中输入“改为打开日历”，空行退出。打包前需先完成整轮评测以生成截图。

```powershell
& $py -m openskydive.relay.evaluate
& $py -m openskydive.relay.audit
& $py -m openskydive.relay.replay
```

评分与计时口径见 [Relay 报告](../research/RELAY.md)，回放输出至 `artifacts/relay/Relay-14.zip`。

## 3. 生成数据并训练

> [!IMPORTANT]
> 从本步起，脚本会写入 `artifacts/atlas/` 并覆盖部分已跟踪的 `research/atlas_*.json`。如需保留上一轮结果，请先另存；发布基准随时可从 `stage-13` 标签检出。每条命令确认成功后再运行下一条。

```powershell
& $py -m openskydive.atlas.prepare
& $py -m openskydive.atlas.features
& $py -m openskydive.atlas.train
```

| 模块 | 关键产物 | 完成标志 |
|---|---|---|
| [prepare](../openskydive/atlas/prepare.py) | `text.pt`、`eval_text.pt`、`plans.json` | 12 个工具各有 7,680 维语言表示，训练与评测指令分开保存 |
| [features](../openskydive/atlas/features.py) | `train.pt` | 首批特征形状为 `8 × 12 × 20 × 2,560`，共处理 640 张图 |
| [train](../openskydive/atlas/train.py) | `update.pt`、`pointer.pt` | 日志打印 `student 1399` 并正常退出；教师阶段也会写出同名文件，不能仅凭文件存在判断训练完成 |

训练采用合成画面与坐标标签，随机种子和开发集划分见源码。不同 GPU、驱动或推理库可能导致训练结果与延迟存在差异。

## 4. 交互验证

```powershell
& $py -m openskydive.atlas --show --interactive --layout orbit --seed 16203
```

在终端依次输入以下三行，待每轮执行完成后再输入下一行，最后输入空行退出：

```text
打开相机
@请把刚打开的工具设为常用
先回到主页，再打开常用项
```

预期顺序为依次打开相机、主页、相机（中途可能翻页）。若在尚未写入记忆时直接引用常用项，程序会暂停。所有点击仅发送到本次启动的隔离 Edge 测试页，每次运行都会把耗时、轨迹与命中记录写入 `artifacts/atlas/runs/<编号>/run.json`。开启 `--show` 后，为便于肉眼观察每次操作额外等待 250 ms，测速请使用下一节的评测脚本。

## 5. 评测、消融与打包

```powershell
& $py -m openskydive.atlas.holdout
& $py -m openskydive.atlas.evaluate
& $py -m openskydive.atlas.audit
& $py -m openskydive.atlas.verify
& $py -m openskydive.atlas.recovery
& $py -m openskydive.atlas.replay
& $py tools/package_replay.py
```

| 模块 | 核对内容 |
|---|---|
| [holdout](../openskydive/atlas/holdout.py) | 生成 30 条计划，对照[模型原文与期望值](../research/atlas_holdout.json)（该组参与过开发调试） |
| [evaluate](../openskydive/atlas/evaluate.py) | 将预生成计划投放到三套布局，核对[90 个任务与 6 次专项试验](../research/atlas_results.json)并保存截图 |
| [audit](../openskydive/atlas/audit.py) | 核对[四种视觉对照与三种写入策略](../research/atlas_audit.json)，静态定位与闭环任务分开统计 |
| [verify](../openskydive/atlas/verify.py) | 对[12 条未见新说法](../research/atlas_fresh.json)实时生成计划，检查原文输出与首次执行结果 |
| [recovery](../openskydive/atlas/recovery.py) | 读取本轮 `evaluate` 与 `verify` 的失败项[单独复查](../research/atlas_recovery.json)；无失败时可为空 |
| [replay](../openskydive/atlas/replay.py) | 校验帧数、动作与分段耗时后生成 `artifacts/atlas/live/index.html` |
| [package_replay.py](../tools/package_replay.py) | 仅打包索引与本轮列出的截图，输出 `artifacts/atlas/OpenSkydive-Atlas-replay.zip` 与校验值 |

> [!NOTE]
> 复现时请保留首次执行结果。失败复查会引入额外耗时，且仅覆盖被选中的漏检样本。本机重新生成的回放包含实测计时，因此 ZIP 文件哈希会与发布包不同。

## 6. 回归测试与排错

```powershell
$env:OPENSKYDIVE_CUDA_TEST = "1"
& $py -m pytest -q -rs tests
Remove-Item Env:OPENSKYDIVE_CUDA_TEST
git diff --stat -- research
```

- **部分测试仍跳过：** 仅训练 Atlas 权重时，早期阶段的集成测试仍会自动跳过，各阶段复现入口见[项目首页](../README.md)。
- **找不到 `msedge`：** 检查本机 Microsoft Edge 安装路径。测试页固定运行在 640 × 384 视口；调整分辨率需同步修改网格尺寸、标签计算与 CUDA Graph。
- **训练显存不足：** 先检查同机其他 GPU 进程。若改动特征提取或训练批量大小，请记录具体参数，不要混用不同配置下的基准数字。
- **回放缺少截图：** 确认 `evaluate` 已在本机跑完。只克隆仓库 JSON 不会生成本地图片；直接查看已发布结果请使用离线回放包。
- **提交问题反馈：** 请附上显卡型号、驱动与依赖版本、布局名、随机种子、复现命令及首个报错信息，切勿上传私人屏幕内容或凭据。也欢迎[分享不同硬件的复现记录或赞助实验](../SPONSORS.md)。
