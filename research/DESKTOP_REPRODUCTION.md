# 离线重建桌面工作集 · Rebuild the desktop study offline

[数据规则 / Data rules](DESKTOP_DATA.md) · [策略与训练 / Policy and training](DESKTOP_POLICY.md) · [选片实现 / Selector](../openskydive/desktop_data/video_selection.py)

从仓库根目录运行以下 PowerShell 命令，使用已激活的 Python 3.12 环境。以仓库旁的私有目录 `../desktop-study-v1` 为例。请事先在本地备好输入和依赖。原始材料、清单、逐行索引、权重和预测均留在仓库外。

Run these PowerShell commands from the repository root in an active Python 3.12 environment. Examples use a private sibling directory, `../desktop-study-v1`. Stage inputs and dependencies locally beforehand. Keep data, manifests, row indices, weights and predictions outside version control.

[数据准备](DESKTOP_DATA.md)和[独立评测](DESKTOP_EVAL.md)里的盘符绝对路径是原机示例。复制命令时，把 `$Root` 换成自己的私有工作目录，把 `$Python` 换成已激活环境的 `python` 或其解释器路径。PowerShell 中小写变量名同义。保留冻结文件原样，正式复现按第 4 节执行。

In the [data](DESKTOP_DATA.md) and [evaluation](DESKTOP_EVAL.md) examples, replace both absolute paths in your shell. Set `$Root` to your private study directory and `$Python` to `python` in the active environment or its interpreter path. PowerShell variable names are case-insensitive. Leave the frozen files intact and follow section 4 for registered runs.

## 1. 重建选片清单 · Recreate the selection

来源为 Markov AI 的 [markov-ai/computer-use-large 固定版 / pinned revision](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。保留署名、来源、许可及改动说明。本研究筛选录屏、按显示时间戳取帧、缩放并补边，不从视频推断操作标签。

Credit Markov AI and retain the linked source, license and modification notice. We selected recordings, sampled frames by presentation timestamp, resized and letterboxed them. Video supplied no action labels.

本步只需 Python 标准库和下列三份原始 JSONL。均取首份目录文件，保留原始字节。选片程序先检查每份文件的 SHA-256。

This step needs only the Python standard library and the first original JSONL in each directory. Preserve the original bytes. The selector checks all three file hashes.

| 工作目录下的路径 / Path under the study root | 行数 / Rows | 合格 / Eligible | 选中 / Selected |
|---|---:|---:|---:|
| `sources/computer-use-large/data/vscode/metadata.jsonl` | 304 | 162 | 48 |
| `sources/computer-use-large/data/excel/metadata.jsonl` | 8,111 | 5,705 | 48 |
| `sources/computer-use-large/data/blender/metadata.jsonl` | 9,999 | 5,275 | 48 |

`category` 必须与目录名相同，`num_segments` 为整数 1，`trimmed_duration` 在 75 至 720 秒之间，含两端。以 `data/<app>/<file_name>` 为相对路径，按下式计算摘要，每类取摘要最小的 48 项，按表中顺序拼接。省略类别检查会改变一段入选视频。

Require an exact category-directory match, one segment and a trimmed duration in the inclusive range 75–720 seconds. Compute the following key for each `data/<app>/<file_name>`. Take the 48 smallest hexadecimal keys per application in ascending order and concatenate the blocks in table order. Omitting the category check changes one selection.

```text
SHA-256(UTF-8("20261228.public.desktop.r1|" + relative_path))
```

```powershell
$Python = 'python'
$Root = '../desktop-study-v1'
function Invoke-DesktopStudyPython {
    & $Python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'Desktop study step failed' }
}
Invoke-DesktopStudyPython -S -m unittest discover -s tests -p test_desktop_video_selection.py
if (-not (Test-Path -LiteralPath (Join-Path $Root 'acceptance/video-selection-v1.json'))) {
    Invoke-DesktopStudyPython -S -m openskydive.desktop_data.video_selection $Root
}
Invoke-DesktopStudyPython -S -m openskydive.desktop_data.video_selection $Root --check
```

`acceptance/video-selection-v1.json` 含文件名，默认拒绝覆盖，`--check` 只读。144 项目录时长合计 **55,139.0 秒**。原研究报告的媒体流时长为 55,140.617 秒，需要另行核验媒体。清单为 UTF-8、CRLF、无末尾换行，共 27,939 字节。

The manifest contains filenames. Creation refuses to overwrite a file and `--check` only reads it. The 144 metadata durations total **55,139.0 seconds**. The original study reported 55,140.617 seconds of media duration, which requires a separate media check. The manifest uses UTF-8 and CRLF with no final newline, totaling 27,939 bytes.

```text
SHA-256  9b097eb728044d9a7020bd733d2f8e57d0447548955d6f62cb31b5a69e056882
```

## 2. 数据准备与分区 · Prepare and verify splits

操作数据来自 OpenCUA 团队的 [xlangai/AgentNet 固定版 / pinned revision](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50)，方法见 [Wang 等的 OpenCUA 论文 / paper](https://arxiv.org/abs/2508.09123)。保留原版权声明和 MIT 许可。仅取 Windows 和 macOS 子集。按文件名匹配截图、验图、缩放补边、筛选任务首句、转换动作与坐标、联合去重并分区。不得执行语料动作、脚本或链接，画面仍可能含个人信息。

Credit the OpenCUA team and retain the upstream copyright and MIT license. For the Windows and macOS subset we matched and verified images, resized and letterboxed them, filtered initial instructions, converted actions and coordinates, grouped duplicates across both sources and split by group. Never execute corpus actions or scripts or follow embedded links. Pixels may still contain personal information.

在同一工作目录下补齐以下文件，分卷无需解压。清单各项的 `path` 相对于 `sources/computer-use-large/`。

Stage these additional files in the same study directory and leave the split archive intact. Resolve each selected `path` relative to `sources/computer-use-large/`.

```text
sources/agentnet/meta_data_merged.jsonl
sources/agentnet/agentnet_win_mac_18k.jsonl
sources/agentnet/win_mac_images/images.z01
sources/agentnet/win_mac_images/images.z02
sources/agentnet/win_mac_images/images.z09
sources/agentnet/win_mac_images/images.z17
sources/agentnet/win_mac_images/images.zip
sources/computer-use-large/<item.path>
```

| AgentNet 文件 / File | SHA-256 |
|---|---|
| `meta_data_merged.jsonl` | `9bb101e8373cd8cd1316f29d53c938b378f96aae1f09776a32bcc27454a0184d` |
| `agentnet_win_mac_18k.jsonl` | `5c0d782cbf55af02835c3d6d9120072b87c06d24c5a8354c2544bd8d3568e72c` |
| `images.z01` | `76156b6c72a3db9b39139c288d6454de5462836db6f7e508b4101a90d8ad6463` |
| `images.z02` | `d1f13e118b3838e5331bbcfedd0d65cf83205e2d13f8f3fc1800b40076779a63` |
| `images.z09` | `b825e6ebd8128fbad647c1e89e69eb6eaae6f0195bf3387449fe7333bdb5d320` |
| `images.z17` | `dd05e9ad590ad9c6ba8b95f6c943a66c8be125c64fba5ed9681efb3199b747c3` |
| `images.zip` | `e44272cde1569a99ccd1b2a2ef2f9dcefac18f89c4c0ff855723c2c7cbd67d86` |

原数据环境为 Windows、Python 3.12、NumPy 2.5.5、Pillow 13.0.0、OpenCV 4.14.0，另需命令行可用的 FFmpeg 和 ffprobe 9.0.2。下列步骤解码全部入选素材，请在新目录中预留中间文件空间。仅最终两个 RGB 矩阵就需约 31.6 GiB。

Preparation used Windows, Python 3.12, NumPy 2.5.5, Pillow 13.0.0, OpenCV 4.14.0 and FFmpeg/ffprobe 9.0.2 on PATH. These steps decode the selected material. Use a fresh work area with room for intermediate files. The two final RGB arrays alone take about 31.6 GiB.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
Invoke-DesktopStudyPython -m openskydive.desktop_data.video $Root --jobs 1
Invoke-DesktopStudyPython -m openskydive.desktop_data.agentnet $Root --volumes 1 2 9 17 --jobs 1
Invoke-DesktopStudyPython -m openskydive.desktop_data.build $Root
Invoke-DesktopStudyPython -m openskydive.desktop_data.audit $Root
Invoke-DesktopStudyPython -m openskydive.desktop_data.components $Root
```

| 预期行数 / Expected rows | 训练 / Train | 开发 / Dev | 封存 / Held out |
|---|---:|---:|---:|
| AgentNet | 47,685 | 5,961 | 5,961 |
| computer-use-large | 56,819 | 8,009 | 7,136 |

核对 `data-reports/working-set.json` 的分区数量和 `audit.json` 的通过标志。[冻结训练入口](../openskydive/desktop_policy/train.py)会核对两份报告及所用训练或开发 JSONL 的摘要。平台换行、解码版本和数值差异都可能改变字节。出现差异时保留产物并核查，不得跳过校验。

Compare partition counts in `data-reports/working-set.json` and the pass flag in `audit.json`. The [frozen trainer](../openskydive/desktop_policy/train.py) checks both report digests and the train or dev sidecars it uses. Platform line endings, decoder versions and numerical differences can change bytes. Preserve mismatches for review and leave the checks intact.

```powershell
$ReportHashes = @{
    'data-reports/working-set.json' = '91578fb94231b511beca54c3ac3a0f0f6b93c28fc0fafc33d77fb20f4b197d49'
    'data-reports/audit.json' = 'ee4954db9ce228f2c335fbf3e59d7cc5d32cc3cf29d72555b7864936a802fac7'
}
foreach ($File in $ReportHashes.Keys) {
    $Digest = Get-FileHash -LiteralPath (Join-Path $Root $File) -Algorithm SHA256 -ErrorAction Stop
    if ($Digest.Hash -ne $ReportHashes[$File]) { throw "Unexpected digest for $File" }
}
```

### 原研究的像素核验 · Pixel checks in the original study

2026-12-28（UTC），[准备审计](../openskydive/desktop_data/audit.py#L217-L238)于 06:57 完成，核对了工作集报告中两份完整矩阵的摘要。07:17 至 07:58 的 12 份训练记录均绑定上面两份报告。08:04 完成的[独立评测审计](../tools/desktop_eval_audit.py#L184-L220)在 `corpus` 字段引用同一工作集，复核了两份完整矩阵和逐帧指纹。

On 2026-12-28 (UTC), the [preparation audit](../openskydive/desktop_data/audit.py#L217-L238) finished at 06:57 after checking both complete arrays against the working-set report. All 12 training records from 07:17 to 07:58 referenced the two reports above. The [independent evaluation audit](../tools/desktop_eval_audit.py#L184-L220) finished at 08:04. Its `corpus` field identified the same working set. It verified both complete arrays and individual frame fingerprints.

| 相对工作目录的文件 / File under the study root | SHA-256 |
|---|---|
| `processed/agentnet/frames.npy` | `d12140d42939ff199797fb7e75ac757f7b2730a14a24b74c77ae8b502501a529` |
| `processed/video/frames.npy` | `3651502778875746ad180657a2b69971082d9d589e07704f3883f3b53dc666e9` |
| `eval/desktop-v1/audit.json` | `4e94e5a6abcfedb5093a64f6feca09eced2f49147498edf1498902fb2f1d27aa` |

两次审计时的矩阵摘要一致。[训练入口](../openskydive/desktop_policy/train.py#L31-L42)只校验报告与所用分区清单的摘要，按索引读取[只读映射](../openskydive/desktop_policy/data.py#L32-L46)中的像素。只读映射不能阻止其他进程改写文件。没有独立文件系统快照，无法证明训练期间每次读取的像素都未改变。

The array digests matched at both audits. The [trainer](../openskydive/desktop_policy/train.py#L31-L42) checked report and partition manifest hashes and read indexed pixels through a [read-only mapping](../openskydive/desktop_policy/data.py#L32-L46). This mapping cannot prevent writes by other processes. Without an independent filesystem snapshot, the audits cannot establish that every training read saw unchanged pixels.

## 3. 重新训练与原始成绩 · Retraining and historical scores

冻结实现为 `60ab9e3d3d535c288e5ab0d4e47824a22076a462`。下例使用已装好的 PyTorch 2.12.1 和 NumPy 2.5.5，在本机 CPU 上演示单组训练和开发评分，计算量大。原研究使用 PyTorch 2.12.1+cu132、CUDA BF16，详见[训练说明](DESKTOP_POLICY.md)。新训练的数值和权重字节可能不同。

The frozen implementation is `60ab9e3d3d535c288e5ab0d4e47824a22076a462`. This optional, compute-intensive example uses a local CPU with preinstalled PyTorch 2.12.1 and NumPy 2.5.5. The study used PyTorch 2.12.1+cu132 and CUDA BF16. Repeating the method can produce different metrics and weights.

```powershell
$Out = Join-Path $Root 'reproduction/desktop-v1-51271-small-plain'
Invoke-DesktopStudyPython -m openskydive.desktop_policy.train --root $Root --out $Out --device cpu --size small --mode plain --seed 51271 --steps 3000 --batch 32 --video-batch 16 --warmup 180 --lr 0.0004 --save-every 1000 --report 100
Invoke-DesktopStudyPython -m openskydive.desktop_policy.dev --root $Root --checkpoint "$Out/step-003000.pt" --out "$Out/dev" --device cpu --batch 64
```

三种规模 `small / medium / large`、两种监督 `plain / mixed` 和两个种子 `51271 / 51272` 各用新目录。只比较第 3,000 步，开发评分保存在 `dev/scores.json`。不要用开发结果代替封存评测或闭环任务证据。

Use a fresh output directory for each combination of size (`small / medium / large`), supervision (`plain / mixed`) and seed (`51271 / 51272`). Compare only step 3,000. Development scores go to `dev/scores.json`. They establish neither held-out performance nor closed-loop success.

## 4. 正式方案与运行回执 · Registered plan and run receipts

[正式训练和独立评测指南](../tools/desktop_reproduction/README.md)保留了原登记中的两份纯方法文件 [source-v1.json](../tools/desktop_reproduction/source-v1.json) 和 [formal-v1.json](../tools/desktop_reproduction/formal-v1.json)，字节与下表摘要一致。正式流程在全新的私有目录中，用已核验的工作集重新生成独立评测协议，逐次训练并核对 12 组末步。上面的单组 CPU 示例不计入正式比较。

新登记、模块返回回执和汇总只记录本次复现。核验历史成绩仍需原始运行回执、匹配工作集、12 个原始末步检查点和独立评测证据。评测源码版本为 `8809e21820c6f0ebb55407d979051965083d52b9`。封存评分须单独授权和执行。

The [registered training and evaluation guide](../tools/desktop_reproduction/README.md) includes byte-identical copies of the original source hash mapping and training plan. A fresh run regenerates the independent protocol from the audited working set and verifies all 12 final checkpoints. The single CPU example above stays separate from the registered comparison.

New registrations, module-return receipts and summaries document the new run only. Verifying historical scores still requires the original run receipts, matching working set, 12 original final checkpoints and independent evaluation evidence. The evaluator revision is `8809e21820c6f0ebb55407d979051965083d52b9`. Held-out scoring is a separate, explicitly authorized stage.

| 原始登记 / Original registration | SHA-256 |
|---|---|
| `policy/source-v1.json` | `54f11226968ac5d9a44a42e2b3a4b32695a82c9679301695c6871ec31383ea25` |
| `policy/formal-v1.json` | `2dca5c0458177608c9cd210f45d936f8ce7abbee39c996a99afec9b885b719be` |
| `eval/desktop-v1.json` | `64340a6761d48ffd443ff9287855cfc05b879efd9461e2617f941bbed4f5eba2` |
