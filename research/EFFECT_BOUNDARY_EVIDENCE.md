# effect01 · 如何复核一次视觉验证

简体中文 · [English](EFFECT_BOUNDARY_EVIDENCE.en.md) · [结论与案例](EFFECT_BOUNDARY.md) · [冻结方案](EFFECT_BOUNDARY_PROTOCOL.md) · [原页面记录](online/reader-page.jsonl.gz) · [新记录](online/effect01.jsonl.gz) · [统计](online/effect01.json)

`effect01` 使用 `rpage01–24` 的原始图片和时钟。原页面点击、访问和验证已经完成。**所有新的 Reader 和 Effect 调用均为离线计算。** 此处没有新的派发、实时加速测量或动作授权。构造输入只检验模型的响应。

## 文件与摘要

下列 SHA-256 固定已核验的内容。前两项公开，最后一项仅留原机。

|文件|字节|SHA-256|
|---|---:|---|
|`effect01.jsonl.gz`|1312912|`a0e5cfb725fd93bd4d277d70a588ff50aa09e2b122eb4d56db01a6849853972b`|
|`effect01.json`|1190216|`8e89213876fd2e0a3032e9bf8f7eb7fb172a9372015c6774390145dca50c1e33`|
|`effect01.zip`|37568772|`df60c807b7da0b9d6705a488cb40472f1dcb25815d0531176be3fa0ba7a6ea55`|

逐行档解压为 11447866 字节、1576 行。独立重建公开投影，与封存日志逐次对应，核对 782 种不同字符串和统计中的 181 种字符串。公开的进程参数仅含解释器选项、模块入口、`--child` 标记和输入指纹。头部引用原件摘要；只有原机能确认私有文件本身。

## 可复核到哪一层

在包含研究分支历史的仓库根目录，使用项目的 Python 环境：

```console
python -X utf8 -B -m openskydive.effect_study.archive --git
python -X utf8 -B -m openskydive.effect_study.diagnostics
python -X utf8 -B -m pytest -q tests/test_effect_boundary.py tests/test_effect_archive.py
```

第一条命令读取两批公开档、核验冻结 Git 版本和来源，重建原查询、事件、所有选图、代次、读取与配对，检查新向量和逐项统计。只有文件副本时可去掉 `--git`，跳过提交字节核对。两种方式都不需要原图、模型权重、浏览器或 GPU。依赖中仍包含 CPU 上的 PyTorch。测试中，合成输入只检查程序；已封存公开记录用于复算。

第二条命令仅依赖 Python 标准库和 `effect01.jsonl.gz`，固定整份文件摘要。[附加诊断](../openskydive/effect_study/diagnostics.py)按原前台、动作和状态最高分，统计重复输入的判定，逐帧联接原发布和离线结果。`during.groups` 中 `frames` 是帧数，`actions` 按动作取并集。`published_under_30` 一律从 `issue` 起严格计时，未发布不命中。`offline_accept_examples` 是两项诊断的并集，含批次、会话、动作下标和帧号。`margin_change` 比较接受 logit 减另两项最大值的变化。另加 `--local` 需要原机项目依赖和 RGB，将原图在行 496 前分开比较两区摘要，未以分区图运行模型。

仅原机可在隐藏 CUDA、离线、Torch/OMP/MKL 各 1 线程的环境下给第一条 `archive` 命令加 `--local`，核验私有监督、PNG、逐项日志、完整 FP32 网格、独立 FP64 结果并用原 CPU 权重重演。新重演不能替代原运行记录。`python -X utf8 -B -m openskydive.effect_study.replay` 只读核对本机回放。已封存编号不再启动，不再创建文件。对外仅提供代码、模型输出、计时和证据摘要；不发布原图、网格文件、权重、私人路径或原机日志。

## 连接两份档案

[公开档校验](../openskydive/effect_study/archive.py)先核对整份文件摘要，再逐行读取 UTF-8 JSON。依次为：

1. 头部：`outer` 是合成测试、输入预检、正式阶段的监督摘要；`launch/exit` 是正式父进程保存的子进程记录；`manifest` 绑定源码、协议、历史记录、所需图片集合和环境；`complete` 绑定文件与计数；`checks` 含逐项对照、数值复核及冻结统计的指纹。UTC 只用于监督，不能作为会话时钟。
2. `complete.images` 行 Reader。每行有 `rgb`、`grid` 摘要，以及位置一一对应的 `scores` 和 `cells`。原图为 960×576×3 的 RGB 字节；网格为小端 FP32、形状 `[1,30,18,30]`。每个格位先对全部 30 类做 softmax，再去掉背景，在 540 个位置对各类独立取最大值和首个最大位置。格位从 0 起，对应中心点 `(32·列+16, 32·行+16)`。
3. 每个历史动作一行 `action` 和 `offline`，共 1384 行。`action.batch` 标明原批次；`key` 依次为轮、布局、会话、任务、任务内问题、查询内动作。任务、问题和动作序号从 0 起，回放中从 1 起。`action.action` 是会话全部动作中的下标，包含保存动作占用的位置。`offline.identity` 用批次、会话和这个下标连接。

在原档中按 `batch` 找到对应的 `name`，再按 `key[2]` 匹配 `run`。`queries[2*key[3]+key[4]]` 给出 `q.start` 和 `first_action:action_end`。`outcomes[key[3]].queries[key[4]].events[key[5]]` 是该动作的真实页面记录；其中 `window` 是事件到来时的前台。`visits` 是整次查询的访问列表，翻页和随后的打开可能共用这份列表。不能按动作累加访问数。

## 图片与时间

每个 `action` 中的时间均为**同一会话内的整数纳秒**。原页面 JSON 的 ms 按十进制转换。`issue` 标记进入派发，`sent` 标记调用返回，包含测试环境处理和绘制。`effect` 是原判定调用区间。`accepted` 取原 `check.at`。`before` 为派发所用的 B，`verified` 为原验证实际消费的 V，`images` 为每个动作按 `seq` 去重的 X。帧号从 1 起。

|`groups`|选择规则|
|---|---|
|`during`|`issue ≤ start < sent`，返回可以晚于 `sent`|
|`cross_issue`、`cross_sent`|截图严格跨过对应边界，端点相等不算|
|`first_during`|期间开始的第一张|
|`last_complete`|期间开始且 `end ≤ sent` 的最后一张|
|`last_return`|全序列中 `end ≤ sent` 的最后一张，可能在 `issue` 之前|
|`first_after`|第一张 `start ≥ sent` 的图|

`tags` 可以重叠；`complete_during` 是全部期间开始并在返回前或当时完成的图，`both_boundaries` 是同时跨过两条边界的图，`all_selected` 按动作和帧号取并集。`relation` 比较整张图的 RGB 摘要。活动条变化就可能使两张图不同。`from_issue/from_sent` 依次为截图开始、返回、原发布相对该边界的有符号偏差。未发布时末项为 `null`。

`view` 缺失表示当时没有为该帧产生观察。`view.cached` 为真时，`source`、`source_rgb`、`source_start` 和 `source_reader` 指向原始计算，当前图的 `reader` 为空。`entry_seq` 和 `entered` 是进入编码时的帧号和时刻。发布看 `published`、`closing`、`generation`、`signal_generation`。读取看 `read`、`read_boundary`、`read_min_seq`，拒读次数看 `rejects`。缓存拒读不计入消费。原来没有读取的预测不能通过离线重算获得原读取时间。

`timing_ms` 分 `query_start`、`issue`、`sent` 三个起点，`parts` 是从派发到接受的 12 个连续区间。`read` 终点为读取返回。每个时钟报告总数、可测数、严格 <30 ms 次数、最小、最大、P50、P95。按 `(n−1)·p` 线性插值。分段仅可在同一动作中求和。`paired_ms` 先取各对 P4−H，再取中位数。`counts_both_H_P4_neither` 顺序是双中、仅 H、仅 P4、均未中。

## 模型对照

每个 `offline.calls` 的顺序为 `BV`、逐个 `BX`、`BB`、`VV`、`VB`。`seq` 为有序的前后帧号；`locate` 仅在前图上查目标，找不到目标时回退到翻页按钮，二者都没有则为 `null`。`logits`、`probabilities` 顺序为 `accept/wait/retry`。原在线 `original_probabilities` 对应 `check.raw`，没有在线 logits。原 `BV` 与可能共用同一帧号的 `BX` 各自调用一次。

首个线性层收到的 `features` 直接由前向钩子记录。令目标下标 `i` 为 A 到 L 对应的 0 到 11。前后图各取 `[i,i+13,25,26,27,28]` 的分数，再拼接 `page/open/save` 的 3 个指示值。`unique_pairs` 按两图 RGB、目标、动作种类计，`unique_affine_inputs` 按全部 15 个小端 FP32 的字节计。相同特征仍可能有不同定位，格位只影响定位。`same_action` 要求种类与坐标都等于原动作。`features.contrasts` 的条件按前项、后项排列，概率差为后项减前项。`accepted_together` 只统计每个动作固定的 4 个端点组合。

`groups.*.frames` 统计帧，`represented` 统计至少有一帧的动作，`actions` 包含没有选中帧的动作。`steps` 与 `actions_reaching_step` 先在同一帧上依次检查：同 V 像素、截至 `sent` 返回、截至 `sent` 发布、发布时代次有效、该帧自身真实前向、原验证实际读了该帧。后者再按动作去重。这里的 `verification_read` 是上述全部条件的交集，不能当作所有原验证的读取量。

下面的标准库示例直接从逐行动作中复算期间选图和端点对照，不依赖统计文件：

```python
import gzip, json
from collections import Counter

counts = Counter()
with gzip.open("research/online/effect01.jsonl.gz") as src:
    header = json.loads(next(src))
    for _ in range(header["complete"]["images"]):
        next(src)
    for line in src:
        item = json.loads(line)
        a = item["action"]
        group = (a["arm"], a["kind"])
        counts[group, "actions"] += 1
        xs = [f for f in a["images"] if a["issue"] <= f["start"] < a["sent"]]
        assert [f["seq"] for f in xs] == a["groups"]["during"]
        counts[group, "frames"] += len(xs)
        counts[group, "by_sent"] += any(
            f["rgb"] == a["verified"]["rgb"] and f["end"] <= a["sent"] for f in xs
        )
        for c in item["offline"]["calls"]:
            if c["pair"] != "BX":
                counts[group, c["pair"]] += c["verdict"] == "accept"
for group in (("H", "page"), ("P4", "page"), ("H", "open"), ("P4", "open")):
    print(
        group,
        [
            counts[group, k]
            for k in ("actions", "frames", "by_sent", "BV", "BB", "VV", "VB")
        ],
    )
```

## 复核池化表示

以下示例在核对文件摘要后使用。用 29 个小端 FP32 和全部格位共同标识池化表示。先核对较小的离线集合，再从每个原会话的非缓存读取重建较大集合。每个原批次按元数据、两条会话、复核结果排列。

```python
import gzip, json, struct
from collections import Counter

def pooled(row):
    return struct.pack("<29f", *row["scores"]), tuple(row["cells"])

def count(rows):
    groups = Counter(key for grid, key in rows.values())
    print(len(rows), len({grid for grid, key in rows.values()}),
          len(groups), sorted(Counter(groups.values()).items()))

with gzip.open("research/online/effect01.jsonl.gz") as src:
    n = json.loads(next(src))["complete"]["images"]
    small = {}
    for _ in range(n):
        row = json.loads(next(src))
        small[row["rgb"]] = (row["grid"], pooled(row))
    assert len(small) == n
count(small)

large = {}
with gzip.open("research/online/reader-page.jsonl.gz") as src:
    next(src)
    for _ in range(24):
        grids = json.loads(next(src))["meta"]["postflight"]["grid_index"]
        for _ in range(2):
            s = json.loads(next(src))
            calls = (o for o in s["readings"] if o["reason"] != "cache")
            for o, g in zip(calls, grids[s["run"]], strict=True):
                f = s["captures"][o["source"] - 1]
                assert f["seq"] == o["source"] == o["seq"]
                pair = (g, pooled(o))
                assert large.setdefault(f["rgb"], pair) == pair
        next(src)
    assert not src.read()
assert small.items() <= large.items()
count(large)
```

要在原机定位网格差异，筛出 `BB` 接受的打开，按 B、V 两个 `grid` 摘要组成的有序对去重。读 `artifacts/paired/effect01/grids/<grid>.f32`，先核对文件摘要。按从 0 起的扁平下标 `i`，逐 4 字节比较两个文件。`i % 540` 是空间格位，除以 30 取整得到行号。把不同值涉及的格位集合与两图所有池化格位求交。只用公开摘要可以确认网格不同，不能定位具体差异。

## 本机回放

打开 `artifacts/paired/effect01-replay/index.html`，或把同目录的 `effect01.zip` 解压到新的目录后离线打开。筛选条件任一臂满足即保留整对。B、V 保持固定；橙框为历史输入坐标。通过条件按钮或各臂的帧号选择 X。同步播放以各自的 `issue` 为 0，仅在已选图片内显示截至当前返回的最新图，各臂在各自接受时停住。虚线为 30 ms，按钮可跳转到事件。下方表格始终包含完整历史及离线结果，展开可看逐段时长、实际输入和原始输出。离线显示的结果没有提前到达原系统。

点击“看报告案例 · C，30 ms”，检查 H 的第 59 帧和 P4 的第 56 帧。两图在当时均已返回并发布，发布时代次均已失效。点击任一臂的“读取”按钮，观察两侧各自的验证图、时钟和读取状态。放大图下方按播放时刻显示信号状态；“原始状态”一行记录完整历史中的结果。
