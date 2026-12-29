# Ubuntu V2 完整轨迹

[English](DESKTOP_CONTINUITY.en.md) · [V1 数据规则](DESKTOP_DATA.md) · [V1 重建](DESKTOP_REPRODUCTION.md) · [策略扩容](../docs/desktop-scale.zh-CN.md)

V2 保留从第 0 步到停止的整条演示。它能回答给定历史长度时有多少可用的下一步目标。演示没有可靠物理时钟，步序无法换算成毫秒。离线标签也无法证明模型能在实机完成任务。

数据由 OpenCUA 团队通过 [AgentNet 固定版本](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) 提供，采用 MIT 许可。这里筛选任务、转换动作标签、缩放补边并重分组。仓库只包含方法和自产测试。画面与清洗后的指令仍可能包含敏感内容，原始数据、行级指纹、清单、报告与输出都应留在本地私有目录。

## 从源记录到可用目标

历史导入有 5,000 条演示、82,448 步。预筛后有 3,899 条候选、62,197 步。经过图像核验、整组隔离和分区后保留 3,120 条、49,348 步。使用下表核对分母。

| 分区 | 轨迹 | 连通组 | 目标行 |
| --- | ---: | ---: | ---: |
| 训练 | 2,182 | 1,594 | 34,439 |
| 开发 | 469 | 345 | 7,381 |
| 测试 | 469 | 344 | 7,528 |

1. [筛选](../openskydive/desktop_continuity/selection.py)要求唯一来源、从零开始的连续步号、可由 AST 白名单解析的动作、仅在末步停止，以及全库唯一的合法 UUID PNG 名。同一来源、规范化原任务或清洗任务与 V1 相交时整条排除，交叉匹配两种任务键。预筛仅为描述数据统计完成、正确与冗余标记。它们不参与选择和预测。语料中的动作代码不执行。
2. [验图](../openskydive/desktop_continuity/images.py)核对 14 个分卷的长度与 SHA-256、ZIP64 目录、本地头、DEFLATE 边界和 ZIP/PNG 校验码。接受非交错 RGB8 和完全不透明 RGBA8，要求轨迹内 PNG 尺寸稳定。源尺寸来自图片，无法验证物理显示器分辨率。
3. [分组](../openskydive/desktop_continuity/isolation.py)将任务键、相同 RGB 和近重复画面连成组。近重复要求 128 位水平 dHash 距离 ≤ 3，且 48×28 灰度缩图在 0–255 范围的平均绝对差 ≤ 0.75、最大绝对差 ≤ 24。相同 RGB 有冲突动作或坐标、与旧库 RGB 摘要相同、或命中旧库 dHash 距离阈值时隔离整组。旧库只读指纹，缺少灰度差证据的命中记为未决。相同背景可能连接很多演示，须复核整组影响。
4. [切分](../openskydive/desktop_continuity/partition.py)按 1–8、9–16、17–32、33 步以上四档的来源数，整组接近 70% / 15% / 15%。种子为 `desktop/20261228/ubuntu/v2`，组不可拆分。测试分区留给冻结后的独立评测，扩容比较只使用训练与开发分区。

## 离线核验

在仓库根目录使用已安装项目、`desktop` 和测试依赖的 Python 3.12 环境。NumPy 与 OpenCV 处理矩阵和图像，Pillow 独立抽验 PNG。下面的 pytest 命令只用合成材料，无需下载数据或访问 GPU。

```powershell
python -B -m pytest -q tests/test_continuity_preflight.py tests/test_desktop_continuity_sources.py tests/test_desktop_continuity_groups.py tests/test_desktop_continuity_pipeline.py
```

真实数据步骤沿用 V1 私有研究根目录。先按 [V1 指南](DESKTOP_REPRODUCTION.md)重建，保留以下输入。

- `sources/agentnet/meta_data_merged.jsonl`、`data-reports/working-set.json` 和 `processed/agentnet/chunks/rows.jsonl`。后者包含切分前 59,743 条候选，按原顺序只匹配每行前 350 字节以内的规范哈希前缀。最终 59,607 行无法替代它。
- 对 `agentnet` 和 `video` 两库均保留 `processed/<库>/frame-hashes.txt` 和 `data-reports/<库>-dhash128.txt`。
- 将固定版 Ubuntu 标注放在 `sources/agentnet-continuity/agentnet_ubuntu_5k.jsonl`。准备阶段还需同级 `ubuntu_images/` 下的 `images.z01` 至 `images.z13` 和 `images.zip`，合计 73,520,638,209 字节，另留暂存与发布矩阵空间。

[预筛工具](../tools/desktop_continuity_preflight.py)移植自历史脚本（SHA-256 `8c08ec91e353fcc785bd2609e062782d7cb2085855e6ae3adfac9fb3ad3d8bc3`）。它改用显式研究根目录和[固定摘要](../openskydive/desktop_continuity/provenance.py)。存储估计重建当时仅有 V1 的 z01、z02、z09、z17 和末卷、Ubuntu 尚未下载的状态，不查询当前缓存。输出沿用 Windows UTF-8 无 BOM 和 CRLF，包括末行。只在结果匹配原始 SHA-256 `9268f2ab780ac2fa50e716109fbdfdea690d4ae991cf32c6ecb32975b2dfdbc9` 时新建 `continuity/continuity-v1.json`。已有可信原件时跳过生成。移植版只跑过合成验证，未在真实材料上重建这份文件。若摘要不符须排查输入和版本，不能更改原锁继续。

```powershell
$Root = '../desktop-study-v1'
python -B -m tools.desktop_continuity_preflight --root $Root
if ($LASTEXITCODE) { throw 'preflight failed' }
python -B -m openskydive.desktop_continuity prepare $Root --jobs 4
```

只在准备成功后复核 `continuity/v2/data-reports/prepared.json` 的 `decode`、`components.quarantine` 与两类最大连通组。保留未决命中和大组的证据。`stage/` 含隔离材料，不得用作训练输入。接受分组后再生成本地分区并复核。

```powershell
python -B -m openskydive.desktop_continuity publish $Root
if ($LASTEXITCODE) { throw 'local publication failed' }
python -B -m openskydive.desktop_continuity audit $Root
```

核对同目录 `audit.json` 中 `passed=true`、`published_sha256` 绑定 `published.json` 且旧库和跨组命中均为零。复核覆盖所有行的图像指纹、标签、历史和补边，并独立重解各分区首帧和 ID 以 00 开头的 PNG。

## 读取一行

用 `continuity/v2/processed/agentnet/` 下各分区 JSONL 的全局 `index` 读取只读 `frames.npy`（uint8 NHWC，224×384 RGB）。轨迹连续存放，首步 `previous_index=-1`，之后只指向同源上一帧。`time_valid=false`。来源、分组、索引和步序不作网络输入。

- `source_size=[W,H]`，内容框 `box=[left,top,w,h]`。原始归一化点 (u,v) 映射为 `[(left+w*u)/384,(top+h*v)/224]`。无坐标时 `xy_valid=false`。空指令以 `instruction_valid=false` 遮蔽。
- 顶层动作和坐标仅作目标。`history` 按时间顺序保留严格在前的最近 32 步，只含动作类别、坐标和有效位。扩容策略只读末八步。输入排除当前动作描述、未来画面、反思、键名和键入内容。
- `partitions.<split>.available_history.<K>` 统计 0 至 32 步历史的可用目标。长度 L 的轨迹只贡献 max(0, L−K) 个独立目标。比较历史长度时固定相同目标、更新次数和图像预算，按连通组配对统计。
