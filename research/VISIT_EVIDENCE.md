# visit01 · 如何核对每一次访问？

简体中文 · [English](VISIT_EVIDENCE.en.md) · [结论](VISIT_IDENTITY.md) · [附表](VISIT_TABLES.md) · [运行条件](VISIT_EXECUTION.md) · [逐回合档](online/visit01.jsonl.gz) · [统计](online/visit01.json) · [只读复算](../openskydive/visit_study/recount.py)

## 查找原始记录

压缩档是 UTF-8 JSONL。第 1 行绑定采集方案、环境、版本、资源检查、监督回执、文件摘要和数值核验，其后 96 行按实际回合顺序排列。每行的 `spec` 给出布局和实验安排，`requests` 保留两次独立请求。统计文件的 `episodes` 给出每次事件判定和六条规则的结果，`comparisons` 给出组内、跨轮和逐层比较，`timing_ms` 给出原始时钟分布。

以第 1 行之后的第 1 和第 3 个回合为例。前者访问列表从空变为 `[B]`，再变为 `[B,B]`；后者始终为空。两者各有两次受信任的左键点击，两次判定都是 `accept`。这四次调用收到的 15 个 FP32 数值逐位相同。按[类别顺序](../openskydive/relay/model.py#L10-L13)，原输出为：

|类别|logit|概率|
|---|---:|---:|
|`accept`|6.581986427307129|0.9999767541885376|
|`wait`|−5.517335891723633|5.5631526265642606e-06|
|`retry`|−4.361530780792236|1.76717912836466e-05|

核对数量相同却顺序错的情况，可查第 29、68 回合，两次坐标都为 (592,304)。第一次点击被忽略，唯一变动的池化值是从 0 起算的第 24 项，即 L 的前台分数，由 2.777836016321089e-05 变为 2.781700277409982e-05，格位保持 468。第二次确实访问了 B，全部池化分数和格位却都相同。因此 `pooled` 在两轮都只把第一次算作访问。[Effect](../openskydive/relay/model.py#L43-L61) 只取目标按钮、目标前台和四个状态分数作为每侧输入；这个非目标分数的变化没有进入它的输入。

## 怎样复查一次访问

按回合号取出一行，依次对上 `B₁ → V₁ → B₂ → V₂`。两张动作前图各触发一次新定位。先看 `point` 和页面收到的受信任左键坐标，再逐项核对 `pre` 和 `post` 里的 `clicks`、`log`、`opens`。每次请求都保留旧前缀；命中目标且事件为 `applied` 时，应新添一笔对应访问。`ignored` 时访问列表应保持不变。两个相同字母也要保留两笔。

`AA`、`AI`、`II`、`IA` 记录实验安排。评分从实际事件和访问增量读出两位标志，再核对安排。矛盾的记录标为未知。错误命中保留实际目标；省略派发另计。`ready_after` 检查目标在处理后是否已处于前台就绪状态。这个条件在请求开始时就可能成立。

### 两种比较

- 完整回合：在同一轮、布局、方向和目标内，先绑定两次实际坐标，再按所选证据划分相同输入。每一类必须给出同一答案。按最常见标签计数允许猜测，按全类一致的标签计数衡量无歧义项。只有 4 条路径全部完整的组才计算无歧义项。
- 截至本次请求：第 1 次看不到第 2 次。`history` 在视觉和模型输入之外加入截至当前的场景与送达点击、当前事件命中的目标和原窗口、此前的事件及访问。当前 `outcome` 和新增访问只用于评分。页面后置快照取于判定返回后，因此这一层只用于事后复查。

[逐次输入](../openskydive/visit_study/recount.py#L154-L194)不含故障安排、回合编号、时钟和未来请求。若有 N 个完整配对、K 对同输入异标签，每对两端各只出现一次，则强制回答至多答对 `2N−K` 项；要求回答都正确时至多回答 `2N−2K` 项。不同配对还可能共享输入，因此[四路计算](../openskydive/visit_study/recount.py#L255-L289)另行合并所有相同输入。此批各层两种算法所得界限恰好相同。

### 及时性

请求从 `query_start` 开始，含新截图、前向和定位。`issue`、`sent` 分别紧邻原派发调用开始和返回。`accept` 是原判定为接受时的返回时刻。`end` 还包含取证。回合从重置开始，含两个请求。所有间隔取同一主机时钟，严格 `<30 ms`；缺测保留计划分母。活动条、内部日志及两次截图之间未采样的浏览器状态不能相互代替。

时间戳为主机相对整数纳秒。两张图各存 8 个时刻：开始、CDP 返回、解码结束、预处理结束、前向结束、池化结束、交付和定位结束。[分段核对](../openskydive/visit_study/timing.py#L34-L73)要求每次请求的互斥项非负，且逐项相加恰好覆盖请求到取证结束。请求前与派发后分别新取的图以序号和角色绑定。每次重置和每次派发返回后各等待两次页面回调。

## 公开档能核对什么？

从研究分支的根目录，使用 Python 3.12 标准库就可以读取已发布的档案，查看完整回合的等价类、逐请求配对及缺口。脚本先核对压缩文件摘要、顺序、回合字节，再验证每一侧的事件前缀和当前访问。它不会打开浏览器、载入模型或写文件。

```console
python openskydive/visit_study/recount.py
```

例如，检查 `B → prefix → 2 → pair_bounds → history`，冲突数、强制回答上界和零错误可答上界应为 24、24、0。对应的 `exact → history` 另给出 24 类，强制最多 24，无歧义 0。`C → prefix → 2` 在同一层有 12 对冲突、36 类，强制最多 36，无歧义 24。

如只想定位首组反例，可以从同一目录运行以下片段。它逐次核对目标事件、点击和访问增量，比较完整 RGB 摘要。四行应依次得到 `11`、`10`、`00`、`01`，且原模型均接受两次。这里的比较范围限前 4 个回合。

```python
import gzip
import json
from hashlib import sha256
from pathlib import Path

data = Path("research/online/visit01.jsonl.gz").read_bytes()
assert sha256(data).hexdigest() == "c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186"
signatures = set()
for line in gzip.decompress(data).splitlines()[1:5]:
    row = json.loads(line)
    qs = row["requests"]
    assert row["spec"]["goal"] == "B" and len(qs) == 2
    assert qs[0]["post"] == qs[1]["pre"]
    signatures.add(tuple(q[k]["rgb"] for q in qs for k in ("B", "V")))
    bits = ""
    for q in qs:
        a, b = q["pre"], q["post"]
        assert q["point"] == [144, 208]
        assert b["clicks"] == a["clicks"] + [[144, 208, 0, True]]
        event = b["log"][-1]
        assert b["log"] == a["log"] + [event] and event["event"] == "B"
        delta = {"applied": ["B"], "ignored": []}[event["outcome"]]
        assert b["opens"] == a["opens"] + delta
        bits += str(len(delta))
    print(row["spec"]["episode"], bits, [q["effect"]["verdict"] for q in qs])
assert len(signatures) == 1
```

有项目依赖和冻结提交的完整 Git 检出还可只读核对[归档](../openskydive/visit_study/archive.py#L352-L395)。其中 `--git` 核对采集时的源码、文件和导入；只读命令不创建正式结果。

```console
python -m openskydive.visit_study.archive --git
```

公开档保留每帧的 29 个分数与格位、预测、每次 Effect 输入及全部原始输出、事件、时钟和二进制摘要。完整图像、网格、权重、原始整卡读数和可视回放仅在原机。公开读者可以复查记录之间的一致性；原图逐字节比较和真实权重重演需要原机材料。

## 原机检查

采集冻结在 `ff5a36ef0586763cb6105b93e883b20f2d1b19a1`。Python 3.12.13、Edge 159.0.4402.78、Torch 2.12.1+cu132；Torch、OMP 和 MKL 各 1 线程，OpenCV 配置为 32。CUDA 隐藏且未初始化。两轮独立启动隔离无头页面，拦截网络，分辨率 960×576，设备比例 1，JPEG 质量 92，`optimizeForSpeed=true`。不读取个人桌面。

资源记录含 574 个整卡样本的相对时刻及资格标志。第 87 次检查首次满足联合条件，合格整卡连续段长 30.5542903 s，最高利用率 15%，最少空闲 29693 MiB。此后 102 次检查完整。活动段整机 CPU 忙碌 8.907040062232594%，全部样本最高温度 54.63°C，最低空闲 29589 MiB。整机和整卡读数无法归因到单个进程。

1. 129 项合成测试和文件核对通过后，另获[正式批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8113556462)。2026-12-27 06:12:07.636570–06:14:13.773632 UTC 唯一正式监督退出 0，[采集释放](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8113621033)。保留 99 份原件、1824 条事件记录、425 份源码和 129 项导入清单。
2. [独立审核](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114424480)于 07:08:09.168991–07:09:29.436403 UTC 依次完成七项，含 134 项归档测试及离线回放，[审核释放](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114539773)。只将核对所得的五处摘要填入发布代码。
3. [正式归档批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114940092)后，交接安排更新。原计划未执行，留档后按[再次复核](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115085917)和[新确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115127737)绑定原时段和十项顺序核对。要求正式档、统计文件和本机 ZIP 各只创建一次，并与审核副本逐字节一致。

正式归档从 07:58:10.006860 至 08:04:35.263433 UTC，十项监督均退出 0，随后[释放时段](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8115467780)。三份文件与审核副本逐字节相同。累计核对 17 份监督回执及相应日志，末项回执 SHA-256 `2c865843f48aa9c3177cd1e3a940fdc31f07676d80057116c6eef16bff64e51f`。CPU 全仓回归 3909 项通过、2 项跳过，耗时 223.19 s。跳过项为需要 GPU 的 `test_graphs_replay_isolated_sessions` 和 `test_real_qwen_stream`。

[原机重演](../openskydive/visit_study/local.py#L53-L145)覆盖全部 384 帧、11136 个分数和 192 次 Effect 调用。按内容去重，各有 30 种 JPEG、RGB 和完整网格，24 种 Effect 输入。逐次解码、FP32 网格、分数和模型输出均与原记录一致。独立 FP64 池化及分类器的最大绝对差如下：

|比较量|最大差|逐项限值|
|---|---:|---|
|池化分数|4.948161157480868e-07|`1e-5 + 1e-5 × abs(reference)`|
|logit|1.5731541287422601e-06|`1e-4`|
|概率|7.906827648174186e-08|`1e-5 + 1e-5 × abs(reference)`|

格位、阈值、定位、动作和判定均无改变。再从原 logits 独立用 `Decimal` 算 softmax，最大概率差为 `7.9056758172954052770423738446033209076671798812217173E-8`。逐项核对 354 个时钟分布、24 组、144 组内对、48 跨轮对、96 逐请求对及所有规则。脱敏核对覆盖 719 种不同的文字值与字段名。

## 本机回放与摘要

[查看器](../openskydive/visit_study/viewer.html)对齐四条路径各自的请求零点。时间条在解码结束后显示图、派发时标出坐标、末次快照后显示点击与访问。顶部摘要始终显示最终记录。按请求位置展开 16 张图时，只在同一列内比较图号。可切换另一目标或另一轮，查看 11 层输入、逐次配对、原始输出和六规则。

离线核验覆盖 24 组、192 个请求面板、384 帧及对应位置、48 跨轮对、96 逐请求对、528 次层级比较、8906 个时钟位置和 4608 个区间。中英文宽窄屏各检查主要视图、位置图和逐次配对，共 12 张截图。[本机包](../openskydive/visit_study/replay.py#L57-L116)含一个 HTML 和 30 张无损 PNG。下列摘要均为 SHA-256。

窄屏的逐次配对表可横向滚动查看右侧判定和本次访问。另比较审核与正式检查时的 12 对查看器界面截图：9 对逐字节相同。`en-375.png`、`en-grid-1510.png`、`zh-CN-grid-375.png` 分别有 227、41、28 个像素不同，单通道最大绝对差为 32、1、1。差异原因未确定。两次的视觉核验记录一致。界面截图仅用于检查回放，实验的 384 帧均以采集时的原件核对。

|对象|字节|摘要|
|---|---:|---|
|`visit01.jsonl.gz`|74652|`c26b895c3e1d9a75d4bb868333fa522d6ebd72d872157532e707b7aaf250e186`|
|解压后 97 行|766131|`8e19b960409c4bafd1b280a4c6865c82d9ea84204f3143c1499bee94b1fc09be`|
|`visit01.json`|700297|`1b77a21016142bfa5582ca6ceb6a0beb63328d740755c1e96d870bb5b12c9073`|
|本机 `visit01.zip`|5072950|`85096fc865720dd631849f16dffe736676c21f43c534125b7747f4c449b4983e`|

原始 `observer.pt` 摘要 `21bd8fc18b235bebf09edc70d2e63f7548423c772d7d16a0e6fbaa5d78a853e1`。研究只用原版 `open` 路径。没有验证外部效果、保存完整性、语言模型、真实桌面或两帧之间的物理刷新。
