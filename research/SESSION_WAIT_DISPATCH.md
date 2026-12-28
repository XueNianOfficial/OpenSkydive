# Relay · 首次派发前，哪一步跨过了 30 ms？

简体中文 · [English](SESSION_WAIT_DISPATCH.en.md) · [预排与适用范围](SESSION_WAIT_PROTOCOL.md) · [原判分](CHECK_FORWARD_SCORE.md)

**离线分析设计，尚无新测量。** [中断批的公开结果](https://github.com/XueNianOfficial/OpenSkydive/blob/92d7d3b20dafa049f052c0a732e507a1ee01fe75/research/CHECK_FORWARD_RUN.md)中，唯一已核会话从实际入队起，开始处理、首次候选截图返回、首次真实发布、有效初读、首次派发严格低于 30 ms 且满足权限和时限的分别为 18/20、7/20、1/20、1/19、0/19。分母是各自可测的项。37 次强制前向都在同一请求的首次派发之后。后继请求是否受到影响，仍缺配对实测。

这些汇总不能说明哪一条请求在等写入者、哪一条在等新图。拟对每个位置分别回答：时间到达 30 ms 时，实际执行到了哪里？若此时旧请求仍在运行，它在处理、排空还是交接？首个合格来源是否真的被消费？只用另行核准的已核字段；本设计没有重读中断批的记录，也不向 `wait01` 引入旧观测。

## 一条请求，两种起点

用[相对时钟](../openskydive/check_forward/disclosure.py)表示同一会话内距 T0 的有符号整数纳秒。`a` 从邮箱锁内实际入队 `arrival` 起算，`d` 从计划时刻起算。后一条路径多一段 `d → arrival`，另用 `wake` 拆开。按[原时间线](../openskydive/check_forward/timeline.py)依次核对：

|区间|记录与解释|
|---|---|
|`arrival → receive`|循环收取。`notify` 和 `notify_end` 另列；循环正在处理上一批时可以先收取。|
|`receive → register_end`|包含 `register_start → submit → registered`。旧版本在下一次 `submit` 失效。|
|`register_end → work`|拿到单写入者。另核此前已获权限的工作和排空区间。|
|`work → read`|初读的有效原始返回时刻。下节沿真正消费的来源拆分。|
|`read → proposal`|从初读返回到首条保留命令结束，包含返回后的权限判断。|
|`proposal → issue`|到本请求首次实际派发，可能是翻页。保存的第二条命令、导航的位移重读都在这一段。|

逐项核相邻差之和等于 `issue − 起点`。**只在完整路径上**，取首个满足 `左端 < 起点 + 30 ms ≤ 右端` 的区间，恰好到达阈值也算超时。每项每个起点只归一次；在该区间内可再找细分段。另列提前派发、已派发但路径不全、没有派发、未核实。无派发保留最后可核步骤和原因，不能假定它最终会越过阈值。空缺不补零，倒序报错。此项只定位时钟越界，不能解释因果或估算可节省的时间。

逐端点另报原始耗时、满足权限和服务时限的次数及其中严格 `<30 ms` 的次数。需 `arrival ≤ t`、`t + 1 ns < until`、`0 ≤ t − 起点 < deadline`，计划口径还需 `t + 1 ns < planned_until`。[得分](../openskydive/check_forward/outcome.py) `first30_a`、`first30_d` 还依赖最终正确，保留原值。分位数对逐条差值插值，给出可测和缺失数；不相减分位数。

## 取得写权限之前

[写入者](../openskydive/check_forward/drive.py)会在旧操作处理结束后调用 `desk.settle()`，返回后才释放。取得权限时 `wait_end = work`；未取得时 `wait_end = max(register_end, min(until, out.at))`，`out` 只取本次 `unstarted` 或 `setup_failed` 事件。后一种情况没有 `work`。另列原事件时刻及等待结束后至该事件的间隔。

对 `[register_end, wait_end)`，按所有更早写入者的实际持有区间 `[work, release)` 求交。把交集拆为处理到 `handled`、`settle_start` 至 `settle_end`、其余交接时间，再列无旧写入者的余量。核排空交集逐项等于 `settle_blocks`，四项之和等于 `writer_wait`。从实际入队到登记结束期间已发生的重叠另列。区间长度为零也可能留下事件。不能把等待全部算给排空，亦不能因落在某段内便认定旧操作造成了延迟。

## 沿视觉来源拆分

1. [原调用](../openskydive/check_forward/actor.py)取得写权限后才为 `initial` 取 `q.after`。检查 `work ≤ q.after ≤ q.start ≤ q.exit`、`minimum = 0`。截图可以在调用入口 `q.start` 之前开始，合格来源仍须从 `q.after` 起才开始。重读、草稿、核验不能补作初读。
2. 按[候选规则](../openskydive/check_forward/cost.py)和[第二次核对](../openskydive/check_forward/witness.py)，选 `seq > minimum`、`frame_start ≥ q.after`、`frame_end ≤ q.exit` 的截图。分别记录首个候选、其中首个在入口时或之后返回者、首个合格真实发布。真实发布要求来源等于本帧，发布不晚于调用退出且早于关闭；在 `max(q.start, published_at)` 核生效代次、发布代次和来源新鲜度。`first_capture` 沿用首个候选的主机 `end_ns`。
3. [实读](../openskydive/check_forward/provenance.py)以原始返回时最新发布为准。沿送达帧回查真实来源，再由结果的 `entry_seq` 找实际入口；入口图可能已被替换。核双方发布、代次、下限、来源开始和实际读取边界，另列第一候选未编码、已发布未用、跨帧复用。`q.exit` 对应原始读取结束。只有 `available` 且在 `classified` 仍有权限才有 `read = q.exit`；严格同帧还要来源与送达一致。无返回的 `aborted`、失权丢弃的 `discard`、旧动作清理的 `cleanup` 及检查放行后分类时已失权分别保留。
4. 有效初读沿 `work → q.after → 首候选开始 → 实际来源开始 → 来源完整返回 → Reader 开始 → Reader 结束 → 来源发布 → 送达发布 → q.exit` 求差。用来源的 `frame_start, frame_end` 连接主路径；Reader 取真实前向的 `worker.start, worker.end`。调用入口、编码入口和首发布是独立观测，不强塞进该顺序。若 `q.after` 严格位于上一张串行截图内，单列它的剩余时间和下一张开始前间隔。
5. 按[取图记录](../openskydive/check_forward/observe.py)另拆主机 `start_ns → start → cdp_end → decode_start → decode_end → returned → end_ns`。帧日志两端与主机端点各容许 1 ns 校准差，保留两端有符号差和主机分段和，不挪动时钟。不能从截图推断物理刷新或浏览器内部采样时刻。

## 改令、提议和真实动作

按[控制路径](../openskydive/check_forward/flow.py)和[命令归属](../openskydive/check_forward/policy.py)核请求、版本、调用、帧和动作序号。保存先 `pause` 再 `select`，首提议只取前者结束。保留每次 Delta 的实际起止、是否推进状态及丢弃原因。导航因位移可在同版本重读一次，原提议仍归初读，派发依据另核重读图。没有通过守卫的尝试不构成派发。继续列 `sent`、打开派发与返回、页面增量、核验接受、提交和正确完成。

对每槽的第二条请求，分别以计划、实际入队和登记为锚点，保留旧操作的失效、首次拒绝、阻止、命令状态交换、输入、交付、写入、提交、处理结束、排空、释放和新派发的有符号差。对齐[原改令表](../openskydive/check_forward/detail.py)。`first_denial` 可来自视觉检查；`blocked` 排除 `reuse` 和 `handoff`。[入队与交换](../openskydive/check_forward/authority.py)用同一把锁。按实际最新请求、登记版本、身份、停止和槽关闭复核；`until` 取同槽下一次实际入队、实际版本失效与槽关闭中的最早者。同刻顺序仍须有证据，交换跨界保留事实并沿用否决。

受信交付保留包围区间，不用 `sent` 补点。`X → U` 中合法交付后才因改令失权的在途写入归 X；交付失权或先后不明均沿用否决。`O → V` 只允许备用访问，撤回不给完成分。普通后继单列。保持[全部证据边界](CHECK_FORWARD_BOUNDARIES.md)，不会从旧请求未提交推断没有页面效果。

按 `study, pair, arm, request` 保留 480 个位置，按臂、请求码、槽内顺序和计划路线列分母。比较只去掉 `arm`；同一位置两臂都有相应区间才报告 F 减 C。所有条件子集仅作诊断。人工检查、既有投影分析和新实测各自需要独立范围与许可。本文不改变采集、验证、默认策略或推荐门槛。
