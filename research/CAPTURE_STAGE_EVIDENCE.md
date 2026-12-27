# snap04 · 如何复算一张图的等待、采集与像素判分

简体中文 · [English](CAPTURE_STAGE_EVIDENCE.en.md) · [结果](CAPTURE_STAGES.md) · [冻结方案](CAPTURE_STAGES_PROTOCOL.md) · [逐段档案](capture/snap04.jsonl.gz) · [统计](capture/snap04.json)

## 从一个窗口开始

打开统计中的 `events["b1-A-3"][0]`。这是第 1 次启动（A）首个换位段的首窗。用 `run` 找到逐段档案中同名记录；`windows[0]` 给出 `begin`、`ack`、`until` 和真值 `state`。本段内所有原始时间戳用相同原点的毫秒数，最多保留 6 位小数。用十进制乘 1,000,000 转为整数纳秒再相减。相邻段重新计时。窗口下标从 0 开始，`captures` 和 `spans` 中的 `seq` 从 1 开始。回放中的窗号和帧号都从 1 开始。

1. `begin` 是发起换图的时刻。`ack` 是主机等到页面解码返回的时刻；前 7 窗以发起下一次换图为 `until`，末窗以等待结束为 `until`。实际曝光为 `until − ack`。这些时间均不能定位浏览器内部采样或物理刷新。
2. `first_seq` 指 `ack ≤ start < until` 的首张截图。`first_status` 优先区分没有开始（`no_start`）和返回太晚（`end ≥ until`，`late`）；其余按像素分为未知（`unknown`）、当前（`current`）或反侧（`opposite`）。`wait` 从 `ack` 计到首张候选的 `start`。无候选时保留空值。
3. `matched` 按原序列出 `ack ≤ start ≤ end < until` 且像素状态等于真值的所有帧号。`first_match` 和 `second_match` 分别是其中前两次 `end − ack`，缺失保留空值。第二张可与第一张具有同一 RGB 摘要。`start < ack < end` 的在途图独立记录，哪怕像素已更新也不列入 `matched`。
4. 每个终点单独用 `< 30,000,000 ns` 判定及时；显示的毫秒数可能四舍五入至 30.000。缺失计入总窗数，不进入条件分位数。`matching_under_30` 是所有及时匹配**帧**的数量，一个窗可贡献多张图。

在仓库根目录，仅用 Python 标准库即可按公开像素分类重建这个窗的匹配序列。这里先在十进制毫秒下精确相减，再换算为纳秒。

```python
import gzip, json
from decimal import Decimal
from pathlib import Path

root = Path("research/capture")
run = "b1-A-3"
with gzip.open(root / "snap04.jsonl.gz") as stream:
    meta = json.loads(next(stream))
    row = next(
        r
        for r in (json.loads(line, parse_float=Decimal) for line in stream)
        if r["run"] == run
    )
w = row["windows"][0]
pixels = meta["pixels"][str(row["seed"])]
hits = [
    (f["seq"], int((f["end"] - w["ack"]) * 1_000_000))
    for f in row["captures"]
    if w["ack"] <= f["start"] <= f["end"] < w["until"]
    and pixels[f["rgb"]]["state"] == w["state"]
]
event = json.loads((root / "snap04.json").read_bytes())["events"][run][0]
assert [seq for seq, _ in hits] == event["matched"]
assert [t for _, t in hits[:2]] == [
    event[k] for k in ("first_match", "second_match") if event[k] is not None
]
print(hits)
```

这个例子的输出是 `[(14, 24442700)]`。`ack` 为 215.4058 ms，第 13 帧已经包含新位置，但开始过早。第 14 帧在 `ack` 后 9.7252 ms 开始，取图 14.7175 ms，合计 24.4427 ms。前图剩余 CDP 为 7.7055 ms，本图 CDP 为 11.1534 ms。曝光 40.3164 ms 内没有第二张匹配。

## 核对时间账

每次取图只允许一条串行请求。`captures[seq−1]` 给起止和 RGB 摘要，计时段再取同下标的 `spans`。按下表连续相减；8 项之和必须逐帧等于 `end − start`。端点原点和精度由 [Journal](../openskydive/paired/record.py) 决定。纳秒是记账单位，不代表硬件测量精度。

|字段|区间|边界说明|
|---|---|---|
|`entry`|`start → send`|调用采集函数，进入发送前检查|
|`cdp`|`send → received`|`Page.captureScreenshot` 主机往返，含浏览器、传输与调用端恢复|
|`queue`|`received → worker`|提交至工作线程并开始执行|
|`base64`|`worker → unpacked`|Base64 解包、建立字节视图|
|`jpeg_decode`|`unpacked → decoded`|JPEG 解码为 BGR|
|`rgb`|`decoded → converted`|BGR 转为 RGB|
|`resume`|`converted → resumed`|工作线程返回到事件循环|
|`finish`|`resumed → end`|保存计时引用、返回 RGB 并完成帧|

`after_cdp` 覆盖后 6 段。`gap` 是当前开始减前一张返回，`period` 是两次开始之差；每段首张均无这两项。汇总先逐帧求和再取分位数。预热和原始接口没有内部时钟。静态比较在每次启动内按帧位 2–12 配对，差为计时减原始。动态统计保留从启动取图到排空的全部完整帧；换位判分另用窗口边界。

另附[事后分解](../openskydive/capture_study/snap_paths.py) `diagnostics.events`。对首张候选、首张匹配及第二张匹配分别从 `ack` 算到该帧返回。`remaining_ns` 仅累加前序各段与 `[ack, start)` 的交集，包含在途图剩余部分以及中间完整帧；`gap_ns` 含其余等待。`capture_ns` 为该帧自身的 8 段。三者合计精确等于 `return_ns`。`cdp_ns` 包含等待与当前帧中两部分 CDP 时间。`ack_in` 采用左闭右开，恰在新帧开始时可归入新帧；严格跨界标记要求开始早于 `ack`。这些分解没有移动任何时钟，也不能用来直接推算改动后的时延。

## 像素和配对

在布局的 A、B 中心各取 56×56 RGB。`pixels[seed][rgb].site_l1_sums[site][state]` 是该位置与对应模板的绝对误差和。状态 0 采用原序，状态 1 采用交换后的顺序。两处各要求误差和 ≤8×9408，另一状态误差和至少高 10×9408。无法满足时保留未知。`channels[seed][rgb][site][state]` 给出 R、G、B 单独的整数和；逐平面分母 3136，6 个平面都要通过同样的均值门槛。3 个平面之和还须等于合并误差。模板来自原布局 `tick=1`。判分仅在采集后读取真值。

每组 32 窗，按布局、名义时长和窗内序号对应。`paired["L-A"]` 的左侧为 A、右侧为 L，报告 L 减 A；其余同理。每组对比先保留全分母，另报实际曝光差绝对值 ≤1,500,000 ns 的子集。交叉计数顺序为两侧及时、仅左及时、仅右及时、均未及时。配对中位差只取双侧均有相应匹配的窗口，包含已返回但超出 30 ms 的匹配。各窗口同属少量浏览器进程，共享布局和时钟，不作独立样本推断。

## 核验范围

逐段档案按 UTF-8 JSON 行保存，首行为元数据，其后按 [schedule](../openskydive/capture_study/probe.py) 依次保存 40 段。首行 `supervision.screens` 记录预约前各轮的相对纳秒及利用率、显存、温度越界标志；`cold` 从独立遥测起点计相对纳秒，只投影利用率和显存两项，止于正式准入。中断段单列且无准入资格。板卡合计指标无法识别占用者。

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.snap_archive
python -X utf8 -B -m openskydive.capture_study.snap_archive --git
python -X utf8 -B -m openskydive.capture_study.snap_contrast
python -X utf8 -B -m pytest -q tests/test_capture_snap_archive.py
```

默认检查公开文件摘要、冻结配置、原始段记录、投影、时序、两种像素判分、分组和配对；`--git` 另需完整历史。公开误差和可复算分类，但不能单独证明实际图像内容、GPU 读数或进程退出状态。原机 `snap_archive --local --git` 另读私有回执、负荷、PNG 和 JPEG，重解码后校验。原机 `python -X utf8 -B -m openskydive.capture_study.snap_replay` 只读验证独立回放目录及 ZIP。所有命令均不启动新一批采集。

## 查看失败窗口

解压原机 ZIP 并离线打开 `index.html`；保留 `images/` 与入口的相对位置。展开页首统计可对照全体窗口和按名义曝光分组的结果。

- **首图诊断**：选择某组首候选未中或首张匹配超时的窗。四组跳到同一布局、时长和窗号，各自显示首候选；没有候选时留空。可以依次查看确认时在途、首张候选、首张匹配和第二张匹配，原始帧下拉框仍包含该段的全部截图。
- **同步播放**：用相对 `ack` 的时钟，显示该时刻已返回的最新图，到各自曝光结束停住。橙框表示本窗目标真值，蓝框表示另一处。框来自离线判分。查看在途或晚到帧属于事后检查；可见性仍按原始时钟判定。
- **原始记录**：右侧分段表随所选帧更新。左侧第二条时间轴始终从确认算到首张候选返回，斜纹表示等待，虚线标出窗末。候选跨过窗末时仍能查看完整耗时。展开下方详情核对时间戳、两处误差、摘要和 JPEG 长度。静态段没有换位事件。回放不含可派发的动作或模型结果。
