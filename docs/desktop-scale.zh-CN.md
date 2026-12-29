# 桌面策略扩容实验方法

[English](desktop-scale.en.md) · [开发集结果](../research/DESKTOP_SCALE_RESULTS.md) · [V1 重建](../research/DESKTOP_REPRODUCTION.md) · [V2 完整轨迹](../research/DESKTOP_CONTINUITY.md) · [冻结方案](../openskydive/desktop_scale/protocol.py)

历史开发集上的 XU−LU 为 **+0.4683 个百分点**，未达到预设的 1 个百分点门槛。详见[开发集结果与区间](../research/DESKTOP_SCALE_RESULTS.md)。

本实验问的是，在相同动作监督量下，增加模型宽度、加入 Ubuntu 演示或加入录屏辅助，能否改善离线单步预测。主要比较是 XU 与 LU，两者使用相同数据。计时从主机已有输入开始，未包含抓屏、分发动作和应用响应。整项研究未让策略操作实机，单步命中率不代表完整任务成功率。

## 五组对照

| 组别 | 参数量 | 动作训练池 | 录屏辅助 |
| --- | ---: | --- | --- |
| LV | 24,655,647 | V1 | 有 |
| XV | 98,484,015 | V1 | 有 |
| LU | 24,655,647 | V1 + V2 | 有 |
| XU | 98,484,015 | V1 + V2 | 有 |
| X0 | 98,484,015 | V1 + V2 | 无 |

[模型](../openskydive/desktop_scale/model.py)的金字塔基础通道、融合通道、序列维度分别为 L 的 72 / 192 / 256 和 X 的 144 / 384 / 512。两者各层块数均为 2、4、4。总数包含嵌入表的固定填充行，共 256 或 512 个标量。训练分别核查梯度连接和非零梯度覆盖。未接入冻结语言模型。

- OpenCUA 的 [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50)（MIT）提供清洗、重分组后的 Windows/macOS V1 训练行 47,685 条、Ubuntu V2 训练行 34,439 条。使用 384×224 RGB 操作前画面、严格相邻的前帧、先前八个动作和清洗后首句的至多 256 个完整 UTF-8 字节。无相邻帧时禁止向前借帧，未知事件保留位置并遮蔽，时间未知。V2 虽保存 32 步历史，本实验仍只取八步。
- Markov AI 的 [computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。研究筛选录屏、按显示时间戳取三帧、缩放并补边。历史时间差作为输入，未来帧和下一间隔只供监督或评分，不从录屏推断点击标签。
- 种子 51271 依次训练 LV、XU、X0、LU、XV，51272 反序。每组每种子 6,000 次更新，每次 32 个动作行，含录屏的组另有 16 个三元组。相同种子按宽度匹配初始化、按训练池匹配动作顺序，录屏种子另加 100,000。按行均匀重排，同批无重复。动作监督量一致，各组总计算量不同。
- 融合 AdamW 使用 β=(0.9,0.999)、ε=1e−8、权重衰减 0.02、梯度范数上限 1。FP32 权重、BF16 训练前向。前 180 步从 4e−4 的 10% 线性升至全量，再余弦降至 10%。每池类别权重为最大频数与该类频数之比的四次方根，上限 4，分母至少 1。第 3,000 步仅作诊断，固定第 6,000 步比较。

## 判定规则

1. [开发评测](../openskydive/desktop_scale/evaluate.py)在训练封存后运行。动作正确且在归一化画布上欧氏距离 ≤ 0.05 才算联合命中。分母包含所有真实坐标目标，缺预测也保留。先逐行计算 XU−LU 的配对种子均差，再按域对行求均值，V1、V2 各占一半。
2. [统计](../openskydive/desktop_scale/metrics.py)在各域独立按完整连通组重采样 10,000 次，种子 771213，报告给定训练种子的 95% 分位区间。要认定扩容收益，主差必须至少为 1 个百分点，区间下界为正，两种子的等域均差分别为正，两域的跨种子均差分别非负。XV−LV、XU−XV、LU−LV、XU−X0 为次要比较。
3. 另报定位、混淆、宏 F1、平衡准确率、停止错误、移除动作历史或前帧、缺帧、与最近已知点相距超过 0.10 的目标。替换指令要求异组、非空、截断后字节不同，单列可交换子集。录屏报告 16×16 区域变化误差和前 34 格命中。
4. [计时](../openskydive/desktop_scale/bench.py)限 V1 开发集，V2 无对应的轨迹中段缺帧场景。批量 1，热身 12 对，稳定指令、改口、真实缺帧和重置各测 96 对缓存与完整重算。单列 P50、P95、P99 与超过 30 ms 的次数，P95 目标独立于准确率。完整重算在有前帧时拼批，另做不计时的逐帧重算。`cache_check` 和 `single_frame_check` 分别对比计时路径和同批形状的结果，检查动作分歧、坐标误差超过 1e−5 及最大输出差。

## 先在 CPU 上验证

在可信仓库根目录使用 Python 3.12、项目锁定的 PyTorch、NumPy、pytest 和 `desktop` 依赖。保留测试文件、源码原字节和 LF 换行。下列步骤会隐藏 CUDA，使用单线程、自产数组与小型模型，无需语料和历史权重。

```powershell
$Run = '../desktop-scale-01'
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
$Plan = '5faae38820d550a86440bc9e22954d411ebe9473bf2d5e80fb7922f4c56b08ed'
python -B -m openskydive.desktop_scale plan --out "$Run/lock.json"
if ($LASTEXITCODE) { throw 'plan failed' }
if ((Get-FileHash -LiteralPath "$Run/lock.json" -Algorithm SHA256).Hash.ToLowerInvariant() -cne $Plan) { throw 'unexpected plan' }
python -B -m openskydive.desktop_scale synthetic --lock "$Run/lock.json" --sha256 $Plan --out "$Run/synthetic"
```

上述计划摘要与历史第四版登记相同。它覆盖指定 V1 依赖、扩容包全部直接子级 Python 文件及 `tests/test_desktop_scale*.py`。原设计文档的摘要只作标识，命令不会重建或验证其私有原件。新增匹配的文件也会改变计划。发现偏差须先排查来源，变更方案需另行登记。合成测试通过只证明当前环境下的代码检查通过，无法推导训练结果或 GPU 延迟。

## 真实数据与专用 GPU

以下为参数模板，尖括号需替换。只使用获授权的私有 V1 根目录，内含 `processed/agentnet`、`processed/video`、`data-reports` 和通过审计的 `continuity/v2`。读取器验证报告、训练和开发清单、指纹索引以及实际读取的 RGB。若缺少原始证明或摘要不一致，正式流程会拒绝继续。输出、权重、样例和预测留在仓库外。检查点张量需 5,516,213,424 字节，另留至少 2 GiB 给记录和评分。

单独安排一张支持 BF16 且至少有 22 GiB 可用显存的 GPU，只暴露该设备。`--exclusive` 声明独占安排，不会驱逐其他进程。截止时间采用带时区的 ISO 8601。预跑限 1,800 秒，五组各训练 100 步，估算稳态时舍去前 20 步。正式会话最长四小时，PyTorch 预留上限 22 GiB，较早截止时间优先。确认预估获准且能在剩余时间内完成后才运行第二条命令。

```text
python -B -m openskydive.desktop_scale pilot --lock <lock> --sha256 <plan> --synthetic <synthetic-dir> --synthetic-sha256 <synthetic> --root <root> --out <pilot-dir> --until <pilot-deadline> --exclusive
python -B -m openskydive.desktop_scale all --lock <lock> --sha256 <plan> --pilot <pilot-dir> --pilot-sha256 <pilot> --root <root> --out <study> --until <deadline> --exclusive
```

若按阶段启动，保留预跑，用下列四步替代 `all`。相同会话使用同一研究输出目录和截止时间。每阶段单次写入，先在独立位置记录并核对上一阶段输出的摘要，再传给下一步。`<plan>` 指计划 SHA-256，其他摘要参数指对应阶段的 `result.json` SHA-256。

```text
python -B -m openskydive.desktop_scale train --lock <lock> --sha256 <plan> --pilot <pilot-dir> --pilot-sha256 <pilot> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale evaluate --lock <lock> --sha256 <plan> --train-sha256 <train> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale bench --lock <lock> --sha256 <plan> --train-sha256 <train> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale report --lock <lock> --sha256 <plan> --train-sha256 <train> --evaluate-sha256 <evaluate> --bench-sha256 <bench> --out <study>
```

`status --out <study>` 只盘点阶段标记。`report` 核对文件清单、模型与检查点、计时记录、执行顺序和预算并汇总为 `study.json`。缺失历史私有回执、权重或输入时不能凭公开方法重算旧报告。任何重跑都产生独立的新记录。
