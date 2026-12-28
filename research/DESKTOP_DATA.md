# 桌面动作与录屏工作集

2026-12-28 的离线研究使用两类监督信号。AgentNet 提供操作前截图、初始指令和已执行动作，用于预测下一步动作。computer-use-large 提供未标注录屏，用于预测未来的视觉变化。原始材料、清洗后的文本、图像、逐行索引和指纹均留在仓库外。

## 来源与使用边界

- OpenCUA 团队的 [xlangai/AgentNet 固定版本](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) 采用 MIT 许可。本次只使用 Windows 和 macOS 的 JSONL、图片分卷 01、02、09、17 和末卷，按文件名连接、校验图像、缩放补边、去重并转换标签。
- Markov AI 的 [markov-ai/computer-use-large 固定版本](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。从预先选定的 Excel、VS Code 和 Blender 录屏按实际时间戳取帧并缩放补边。每类选取 48 段，Blender 仅来自首份目录。
- 数据视为不可信输入。代码不操作桌面，不访问语料中的链接，不运行语料动作，不保存按键内容或输入文本。初始指令仅取首句并用规则过滤敏感内容。规则无法保证移除全部个人信息，截图像素也未经逐字匿名化。不得将样本、原文或图片混入日志、提交或外发报告。

## 数据接口

工作集的 `processed/agentnet/` 和 `processed/video/` 下，`frames.npy` 均为 `uint8[N,224,384,3]`、NHWC、RGB。用只读内存映射按分区读取，训练和调参仅访问 `train.jsonl` 与 `dev.jsonl`。每行的 `index` 是该库矩阵的零基全局索引。分区内的行号不能替代它。`test.jsonl` 留给冻结后的评测。全量 `rows.jsonl` 供数据审计，行号等于全局索引，省去 `index` 字段。

```python
import json
from pathlib import Path

import numpy as np


def examples(root: Path, dataset: str, split: str):
    folder = root / "processed" / dataset
    frames = np.load(folder / "frames.npy", mmap_mode="r", allow_pickle=False)
    with (folder / f"{split}.jsonl").open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            prev = row["previous_index"]
            yield row, frames[row["index"]], None if prev < 0 else frames[prev]
```

共同字段有 `id`、`group`、`split`、`step`、`previous_index`、`source_size` 和 `box`。`group` 标识跨两库的同一连通分量。`previous_index` 仅指向同一来源且原始步号恰好小 1 的上一行，否则为 -1。断点处重置视觉历史，禁止把 -1 当作数组尾部。

### AgentNet

- 模型输入限当前操作前图像、`instruction` 和 `history`。若使用视觉历史，可沿有效的 `previous_index` 向前取帧。`trajectory` 是任务 ID 的哈希。`os` 和 `apps` 仅作分层统计。
- `instruction` 只来自与元数据一致的原始任务首句，最多 512 个字符。采用 Unicode NFKC 归一化，过滤账户、地址、设备标识、链接、引号内文本等。空串用 `instruction_valid=false` 标明。忽略观察描述、思考、反思、当前动作说明、结果和成功字段。
- `history` 按时间由早到晚保留最近 8 步已标动作。历史步缺图时仍可使用此前已经执行的动作。未知动作保留位置并标为 `unknown`，训练时遮蔽。每项只有 `action`、`xy`、`xy_valid`。
- 行顶层的 `action`、`xy`、`xy_valid` **只作当前步监督目标**。仅静态匹配完整的白名单 AST。移动加拖拽归为 `drag`，位置为抓取起点。移动加滚轮归为 `scroll`，位置为滚动锚点。含写入的按键序列归为 `type`，纯按键归为 `key`，结束操作归为 `stop`。丢弃写入内容、键名、拖拽终点、滚动量及成功状态。
- 固定类别顺序为 `click, double_click, right_click, drag, scroll, type, key, move, stop`。其中 `type, key, stop` 无坐标，填 `[0,0]` 并置 `xy_valid=false`，计算位置损失和统计时跳过。
- `source_size=[W,H]` 是实际图像尺寸。等比缩放进 384×224 画布，四周补黑，`box=[left,top,w,h]` 为有效像素矩形。原始屏幕归一化点 `(u,v)` 映射为 `xy=[(left+w*u)/384,(top+h*v)/224]`。按逆式可在原图归一化坐标下计分。图像宽高比相对屏幕误差大于 2.5% 时舍弃样本，保留样本最大误差为 0.297%。

### computer-use-large

`video` 是来源标识的哈希，`app` 为应用类别。每 10 秒的采样阈值为 0、0.10、0.25、0.50、1、2、3、4、5、6、7、8、9 秒。从每段源视频首帧开始，每个阈值取达到阈值的首个可用源帧，允许 10 微秒数值误差。`pts_s` 来自整数 PTS 乘以有理数时间基，首帧可能不为零。`sample_s` 记录相对计划时刻。所有时间差使用同源实际 `pts_s` 相减。

实际相邻间隔约 0.050 至 1.062 秒，最大采样延后 0.159 秒。相同像素的连续画面保留用于静态对照，时刻严格递增。未来帧仅用于监督或评分。不得从应用、文件名或视觉变化推断点击、按键和成功状态。

## 固定切分与样本分母

| 数据 | 训练 | 开发 | 独立评测 | 合计 |
|---|---:|---:|---:|---:|
| AgentNet 轨迹片段 | 13,206 | 1,653 | 1,644 | 16,503 |
| 动作行 | 47,685 | 5,961 | 5,961 | 59,607 |
| 可定位动作 | 40,063 | 5,013 | 4,923 | 49,999 |
| 有紧邻前帧的动作 | 8,054 | 1,021 | 1,062 | 10,137 |
| 指令被遮蔽的动作 | 5,148 | 610 | 789 | 6,547 |
| 视频来源 | 114 | 15 | 15 | 144 |
| 视频帧 | 56,819 | 8,009 | 7,136 | 71,964 |
| 视频相邻帧对 | 56,705 | 7,994 | 7,121 | 71,820 |

AgentNet 原文件含 17,625 条记录、339,005 步。五卷在 ZIP64 目录的 349,169 项中覆盖 62,730 项，按名称匹配 16,643 条记录的 60,904 步。重复任务 ID 只保留首条有图记录，93 条重复记录移去 997 步。另有 31 个不支持的目标、2 个跨至缺失分卷的文件、131 个宽高比不符的图像和 136 条冗余观测被去除。同名文件的冲突目标整组排除，本次未发生。只有一条原记录在名称匹配阶段所有截图都具备，不能据此推断任务级完成率。

保留 Windows 42,200 步和 macOS 17,407 步。应用来自白名单归一化的元数据，允许多应用。`unknown` 表示字段为空，`other` 表示未归入保留名称。点击有 41,621 行，类别高度不均衡，需给出频率基线和逐类指标。数据分布不代表完整 AgentNet。

144 段录屏共 55,140.617 秒，各应用按 38/5/5 段分配。来源标识和媒体文件 SHA-256 均唯一。视频流声明共 1,760,898 帧。评测短间隔时宜单列各时距结果。

### 分组规则

联合两库建立连通分量。同一任务 ID、规范化原任务、非空清洗后指令、同一视频来源、完全相同 RGB 或符合近重复判据的帧均归入同一区。冗余观测要求帧、任务键、历史和目标一致。按操作系统的动作行数和各应用的视频来源数分层，整组贪心分配至 80/10/10，确定性平局种子为 `desktop/20261228/v1`。分配不使用动作类别或任务成功。

近重复判据采用 48×28 灰度面积缩图，要求平均绝对差不超过 0.75、最大绝对差不超过 24，量纲均为 0–255 灰度级。再缩到 17×8，通过水平邻接比较生成 128 位 dHash，另要求汉明距离不超过 3。四个 32 位分段确保此范围内的候选至少命中一个分段。此判据无法覆盖所有语义近似或重新裁剪的画面。

最大连通分量完整留在训练集，含 37 段视频的 18,678 帧和两条轨迹的 6 帧。其中 26 个来源共享纯黑帧。相同及近重复画面将来源连接起来，来源数不能当作完全独立样本量。

## 本地重建与审计

使用 Python 3.12、NumPy 2.5.5、Pillow 13.0.0、OpenCV 4.14.0、FFmpeg/ffprobe 9.0.2 和项目的 desktop 可选依赖。工作集根目录需有 `acceptance/video-selection-v1.json`、`sources/agentnet/` 和 `sources/computer-use-large/`。选片清单有 144 个条目、固定修订号及每项的路径哈希。下列命令仅读取本地材料。

```powershell
$Root = 'F:/OpenSkydive/artifacts/stream-public-20261228'
$Python = 'F:/OpenSkydive/.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $Python -m openskydive.desktop_data.video $Root --jobs 3
& $Python -m openskydive.desktop_data.agentnet $Root --volumes 1 2 9 17 --jobs 5
& $Python -m openskydive.desktop_data.build $Root
& $Python -m openskydive.desktop_data.audit $Root
& $Python -m openskydive.desktop_data.components $Root
& $Python -m pytest -q tests/test_desktop_data_actions.py tests/test_desktop_data_archive.py tests/test_desktop_data_split.py
```

ZIP 读取器只接受该版本固定布局、UUID 图片名、无加密 DEFLATE、每件压缩前后不超过 16 MiB 的 RGB8 PNG。检查本地头、中央目录、压缩流边界、ZIP CRC、PNG 块 CRC 和解码尺寸。归档成员名不作为本机路径。视频限制本地 MP4、H.264、文件大小、分辨率和时长，禁用外部数据引用，使用软件解码。

`data-reports/working-set.json` 保存分区统计和产物 SHA-256，`audit.json` 记录核验结果。逐行核验覆盖 131,571 张 RGB 图像、分区清单、位置掩码和时序指针，按原始时间顺序复核全部 59,607 个动作及历史。抽取 ID 哈希以 00 开头的 241 张截图用独立 PNG 解码器检查。所有视频时间戳对照解码记录，另取每应用首段用 ffprobe 独立核对 1,417 个采样时刻。按上述判据未检出跨区相同或近重复画面。

`processed/{agentnet,video}/frame-hashes.txt` 和 `data-reports/{agentnet,video}-dhash128.txt` 逐行对应全局索引。后者每行 32 个十六进制字符。`data-reports/components.json` 保存最大连通分量统计及匹配哈希。`processed/*/chunks/` 用于重建，训练代码只读最终矩阵与对应分区清单。
