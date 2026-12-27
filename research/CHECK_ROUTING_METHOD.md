# Relay · 动作核验帧的归属与时钟

简体中文 · [English](CHECK_ROUTING_METHOD.en.md) · [冻结方案](CHECK_ROUTING_PROTOCOL.md) · [截图等待](CAPTURE_DEMAND.md) · [原页面研究](READER_PAGE.md)

这是 `route01` 在执行前固定的实现说明。只使用已公开的两份历史档。本页中的实测数字来自上游报告；下方的手算例来自合成数据。执行本研究需要另行协调。没有新的速度或准确率结论。

## 判定时能看到什么

在原会话的单调时钟上，[投影](../openskydive/routing/inputs.py)只向[扫描器](../openskydive/routing/marker.py)传递以下事件。所有时间从原十进制毫秒精确转为整数纳秒。外层 `get` 从 0 编号，截图从 1 编号；两者都在会话开始时重置。

|事件|可见值|作用|
|---|---|---|
|`Enter`|`at, call, after, minimum`|开始一次读取。`after` 为原时间要求，`minimum` 为原最小帧号。|
|`Leave`|`at, call`|结束一次读取。拒绝缓存后调用仍在等待。|
|`Real`|`at, seq, start`|一次真实前向已发出信号，更新最近来源。|
|`Close`|`at`|从这一刻起不再标记。|
|`Probe`|`at, stage, seq, start`|`T` 用截图返回时的帧号，`E` 用编码入口的 `entry_seq`。|

不把缓存发布作为 `Real`。历史的真实信号即使发生时代次已落后，也能说明最近发布的真实前向是哪次；输出能否用于读取另行核对。尚在途或没有发布的前向均不进入最近来源。探测与状态变化同刻时，保留变化前的调用和来源编号供检查，类别为 `tie`，关闭优先。探测之间同刻不会自行造成并列。

主条件 `E/risk` 要求入口图满足 `seq > min_seq > 0` 且 `start ≥ after`，此时仍有读取在等。最近发布的真实来源还须满足 `p.seq ≤ min_seq` 和 `p.start ≥ after`。同代、关闭、最新发布等信息继续由原读取层检查。`E/all` 加入其他合格检查帧，`T/risk` 和 `T/all` 在截图返回时评估。原判定在任何关联与统计之前完成。

## 从标记到实际使用

[归属代码](../openskydive/routing/join.py)按会话、外层调用、帧号连接。`frames[i-1]` 的 `T.at` 是第 `i` 帧的返回时间；`E` 可为空。`encoded` 从入口指向最终编码的帧，`entry` 反向指回入口，查找方向不可混用。`observation.source` 是该次预测实际使用的来源，缓存时可能更早。`source_call` 只关联原始实读使用的图，`rejected_by` 关联遭拒读的送达帧。

例如，入口为第 5 帧、最终编码为第 6 帧时，入口类别只参与第 5 帧的同号命中统计。另在 `final` 统计里给第 6 帧继承该类别，按第 6 帧自己的 RGB 对比前图。若第 6 帧没有同号入口，即使继承 `risk`，其 `E/risk` 同号拒读仍只能是 `no_entry`。

用 `start, after, min_seq` 及调用尚未结束的条件唯一绑定每次拒读。`hit` 要求同一调用、同一帧；`different_call` 只表示条件选中该帧，但属于其他调用。未被条件选中时保留当时类别。`calls_with_hit` 指至少命中一次的调用，`calls_all_hit` 要求该调用的所有拒读均被命中。跨调用误归属由选中的帧对照实际拒读所属调用计数，不能把后续调用实读算作本次命中。

## 检查和分段

按 `open, page, save` 分开。首次检查的 `min_seq` 来源于动作前的图，保存使用草稿图。每次 `wait` 后以刚读到的帧号更新，保留原 `sent`。没有检查的中断保存计入动作分母，相关时长为 `null`。只保留保存动作的种类、时钟与帧用途，不重新核验内容、Receipt 或记忆。

|字段|按每次检查独立定义|
|---|---|
|`first`|满足帧号与截图开始约束的首图。|
|`available_before, at_entry`|合格图中，调用进入前已经返回、与进入同刻返回的张数。|
|`first_later`|调用进入后才返回的第一张合格图。可晚于调用退出，缺失时为空。|
|`first_live`|实际读取结束前或同刻，首个真实、同帧、同代且未关闭的合格发布。允许早于调用进入。|
|`source, skipped`|实读来源与从 `first` 至该来源前的合格图计数。|
|`rejections`|原拒读数组的索引，保留一次调用内的多次拒读。|

`first_frame`、`first_later_frame`、`skipped_frames`、`read_frame` 按检查计出现次数，其中 `same_source` 和 `same_rejection` 均以该图在 `T` 看到的调用为参照。另用 `first_supplied`、`later_supplied`、`first_live_supplied` 比较本次检查的实读来源。`changed` 与同会话前一帧的完整 RGB 摘要比较，首帧无前图。帧可能属于多个统计项。

每个动作分别从 `issue` 和 `sent` 计至首次检查的 `publication`、首次 `read`、末次 `verdict`。`sent` 是派发调用返回。查询的 `submitted`、`start`、`revision`、`end` 是原会话时刻，`first_issue` 和 `accept` 是从原 `start` 算起的时长。判定及时严格要求 `<30 ms`。每一分布保留总分母、可测数、及时数及可测值的 P50/P95。区间和分位数不可跨行相加。

## 合成反例与独立核对

[手算例](../tests/test_route_reference.py)里，第 6 帧从 50 ms 开始，58 ms 发布；首次检查在 59 ms 实读，60 ms 记 `wait`。下一次 `get` 从 61 到 89 ms，仍使用 `after = 49 ms`，最小帧号变为 6。第 7、8 帧分别于 66、76 ms 进入编码，同一次读取于 69、79 ms 拒绝缓存，最后读取第 9 帧。标记至拒读各 3 ms，拒读到实读分别为 20、10 ms。若只把该调用入口移到 67 ms，第 7 帧入口时还没有等待者，此处命中数从 2 变为 1；至少命中一次的调用数仍为 1。此例用于检验计数和边界。

两份输入均在解压前核对摘要。[独立查找](../openskydive/routing/lookup.py)逐时刻枚举原调用和真实信号，独立重建帧用途、检查和时钟。[独立统计](../openskydive/routing/reference.py)以 `Decimal` 复算完整行和分组表，按类型、字段、顺序和值比较。两者均不导入扫描器、归属代码或上游等待窗算法。

上游记录有 H/P4 各 692 次导航检查，全部读取首张合格图。保存共有 615/618 次检查，含 399/402 次 `wait`。本研究核对这些分母。即使全部 354/365 次历史拒读均被识别，也无法据此断言导航提速。研究不改变持续截图、验证、提交或默认调度。
