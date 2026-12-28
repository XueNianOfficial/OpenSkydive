# 公开桌面数据独立评测

本地入口为 `python -B -m tools.desktop_eval`。评测使用 60ab9e3 的训练源码和既有清洗工作集，处理公开数据的本地副本。模型离线预测下一步动作与下一帧变化。观察均为人类操作产生的画面，不能把预测准确率或固定历史回放解释为桌面任务成功率。严禁执行语料或将文本、画面、权重和逐行证据上传。

## 冻结范围

- 主协议为私有工作根下的 `eval/desktop-v1.json`，SHA-256 为 `64340a6761d48ffd443ff9287855cfc05b879efd9461e2617f941bbed4f5eba2`。独立历史附录位于 [DESKTOP_EVAL_HISTORY_v1.json](DESKTOP_EVAL_HISTORY_v1.json)，摘要为 `863a878235ec346cfac56833b8908e097c1386f25c5074cbd5cf7d31f31cdf8a`。已完成预登记，不要重复创建。
- `policy/formal-v1.json` 摘要为 `2dca5c0458177608c9cd210f45d936f8ce7abbee39c996a99afec9b885b719be`。使用 small、medium、large × plain、mixed × 两个既定训练重复的全部 12 个末步。混合组额外使用无标注视频，同一训练编号监督顺序相同，计算预算不相等。两组都可利用 AgentNet 相邻帧的变化监督。禁止用终测选模型或调参。
- 使用同一开发环境及 LF 检出。需要 NumPy、OpenCV 和当前研究副本兼容的 PyTorch CUDA 环境。首次 `lock` 只核对元数据、封存代码与方案。之后用 `check` 验证。正式步骤需经研究负责人确认训练收齐、报告摘要及计算窗口，单次命令只运行一个阶段。

## 操作顺序

PowerShell 中从评测克隆根目录执行。先由验收方独立核实 `policy/report-v1.json` 的 SHA-256 并赋值给 `$reportHash`。不要从未经核验的文件自动推定。正式运行前只需单测和校验。

```powershell
$root = 'F:/OpenSkydive/artifacts/stream-public-20261228'
$python = 'F:/OpenSkydive/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -B -m unittest discover -s tests -p 'test_desktop_eval*.py' -v
& $python -B -m tools.desktop_eval check $root
```

收到正式授权后依次执行，各阶段必须成功退出。封存和审计使用 CPU，审计会扫描整套数据。capture 和 history-capture 使用 GPU 0。latency 单独安排安静的独占时段。score、recount 与 history-score 只用本地证据及 NumPy。首次运行输出位于 `eval/desktop-v1/`，完整独立复现实验需在每步传入相同且未用过的 `--name`，避免覆盖原证据。

```powershell
& $python -B -m tools.desktop_eval seal $root --report-sha256 $reportHash
& $python -B -m tools.desktop_eval audit $root
& $python -B -m tools.desktop_eval capture $root
& $python -B -m tools.desktop_eval score $root
& $python -B -m tools.desktop_eval recount $root
& $python -B -m tools.desktop_eval history-capture $root
& $python -B -m tools.desktop_eval history-score $root
& $python -B -m tools.desktop_eval latency $root
```

## 判据及证据

审计核对两库的分区、帧指针、矩阵摘要和每帧摘要，按任务原文哈希、清洗指令哈希、轨迹、视频和跨库连通组核验隔离。对 128 位 dHash 分四带召回候选，在汉明距离不超过 3、48×28 灰度平均差不超过 0.75、灰度最大差不超过 24 时判近重复。不能据此排除所有近义任务和感知重复。历史按步号反查，缩放坐标先还原至内容范围，区分有无对应保留图像。最大 18,684 行组件保持在训练集，报告其来源构成及去掉该组后基线与分布变化。仅重算基线，不重训模型。

AgentNet 只输入当前操作前画面、严格相邻的上一画面、已有前八步内的已知动作和清洗的指令前 256 个 UTF-8 字节，未知历史与缺图分别掩蔽，时间间隔置零。九类直接取最大分。平衡准确率与宏 F1 按有真值支持的类平均。位置 MAE 取补边画布 x、y 归一化绝对误差的平均。Hit@.05 和 .10 使用欧氏距离，联合命中同时要求类别正确，均仅以有真值坐标者为分母。拖拽只评估抓取点。对照包括训练多数类、中心、训练热点、最近坐标和前一类转移。陈旧画面仅在有相邻图像的样本比较，指令置换保留空串。

视频以同一来源连续三个采样点为单位。只输入前两张和它们的真实 PTS 差。第三张只用于构建 14×24 网格的 16×16 像素 RGB 三通道平均绝对差，按 255 归一化。全画面平均变化不低于 2/255 才计非静态。预测最大格在最强 34 格中计命中，两侧并列均分。比较零变化、上次变化、训练均值，以及前后帧反转、重复当前画面和固定间隔。

`scores/summary.json` 包含各次训练、各来源、应用、历史与动作分层以及对照差值。CSV 展开分母和分层。2048 次连通组配对重抽，保持两个训练重复配对，95% 百分位区间只衡量当前测试组的不确定性。视频只有 14 个独立组，不能把相关帧当成独立证据。recount 会重新从原始预测复算并逐字节核对。

`history/summary.json` 单列同源连续图像链上先前预测误差的敏感性。两路在缺口处清零，分别只接收该段此前真实动作或各自此前预测，画面保持固定。报告首次分歧深度、在险段数和未分歧段数。每层少于 30 行或 10 个组只报覆盖。定位和漂移各需至少 10 个相应有效样本。

`latency/summary.json` 只测已上 GPU 的单样本前向。64 个预热后测 256 个固定开发样本，模型顺序按块正反配对。视觉包括两帧，语言包括设备端编码，记忆包括历史融合，动作头同时产生点位和变化图。各阶段取等价分解前向的 CUDA 事件耗时，总计用另一遍未拆前向的同步墙钟，分别给 P50 与 P95。排除采集、CPU 分词、拷贝和真实操作。不同分位数不可直接相加。
