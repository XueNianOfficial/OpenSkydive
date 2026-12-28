# Relay · 首次派发的离线诊断

简体中文 · [English](SESSION_WAIT_DIAGNOSTICS.en.md) · [时间线设计](SESSION_WAIT_DISPATCH.md) · [范围协调](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150008693)

**静态实现，尚未运行。** `dispatch01` 把时间、授权、得分分开。它用[原任务表](CHECK_FORWARD_PLAN.json)和[冻结的排程函数](../openskydive/check_forward/plan.py)展开预排，输入、运算和返回值都在内存。没有读档入口；调用方先核来源及许可。人工夹具只能使用 `artificial_fixture`。历史分支只接受[原报告](https://github.com/XueNianOfficial/OpenSkydive/blob/92d7d3b20dafa049f052c0a732e507a1ee01fe75/research/CHECK_FORWARD_RUN.md)列明的 `force01` 受测版本和含换行的规范内容摘要。`wait01` 的观测不在本版输入范围。

## 如何阅读输出

- [报告](../openskydive/dispatch_study/report.py)逐项保留 `study, pair, arm, request`，两臂共 480 项。只有对应两项都能测到同一区间，才有该区间的 F 减 C。按臂、码、槽内顺序及预排路线列分母。路径不全、未派发、未核实各占独立类别；未核实中的已证未启动另有状态。禁止用其他位置补对。
- [时钟](../openskydive/dispatch_study/clocks.py)的 `cuts` 按计划和实际入队分别定位第一次到达 30 ms 的区间。`under30` 只表示时间，原始端点恰好在界上归入左边结束的区间。`progress` 对每个阶段区分更早到达、恰到界上、后来才到、最终未到、证据缺失、已证未启动。权限另报 `live`、`planned_live` 和失效阶段。撤回时可以同时出现“最终未派发”和“已经失权”。
- `stages` 中 `allowed`、`timely`、`authorized_under30` 依次要求权限、服务时限、严格小于 30 ms。`first30_a` 和 `first30_d` 另需最终正确。`p50_x100, p95_x100` 按有值记录的有符号纳秒差做线性插值，保存放大 100 倍后的整数；最小值、最大值及原时刻仍用纳秒。空样本没有分位数。
- [写入者](../openskydive/dispatch_study/writer.py)用登记事件顺序、锁内最新序号、版本和关闭边界核对守卫，分开首拒绝和首次阻止。登记结束前的交集另列；登记后只在实际等待范围内累计旧处理、排空、交接和余量。无旧写入者的余量可以包含调度及其他工作。
- [视觉](../openskydive/dispatch_study/sources.py)逐次查首候选、首发布、实读来源、送达和编码入口。被拒的缓存送达帧可以越过帧号下限，实际来源仍在下限或之前。分别记录拒读至原始返回和至有效返回；清理只有前者。有效初读的视觉分段单独汇总。若阈值落在取图日志内、却因端点校准差落在主机区间外，标为 `outside_host_interval`，保留两端差，不移动阈值。
- [动作](../openskydive/dispatch_study/actions.py)核 Delta 归属、状态交换、派发依据、页面日志和受信输入。保存先后两条命令，位移重读沿用原提议。交付区间取末次输入调用开始到页面队列读取结束。已撤销、跨界和有效交付分列。对后继另以计划、实际入队和登记为起点保存旧动作及新派发的有符号差。原 `revision.stage` 作为已核上下文保留，另核拦截条件和在途标记的一致性。

## 人工检查范围

|文件|方法数|边界|
|---|---:|---|
|[时钟和交接](../tests/test_dispatch_clocks.py)|37|相等、相邻纳秒、缺口、撤回、重叠交集和排空。|
|[事件和报告](../tests/test_dispatch_report.py)|56|人工 `X → U` 和 `O → V`、命令交换、交付包围区间、跨界位置、未配对及已配对的预排。|
|[视觉来源](../tests/test_dispatch_sources.py)|43|候选在调用前返回、入口图替换、缓存送达、代次切换、拒读和失权清理。|

合计 136 个方法。人工记录只构造诊断所需字段，包含指定的成功标签与故意不完整的场景，不能验证整条闭环的正确性。这里没有采集、训练、推理、实机调度或性能测量。人工检查通过后仍须另行申请才可读取既有无图投影；原图、回放和其他证据继续封存。历史批只有 20 项已核、460 项未启动，完整对 0/12，维持否决。
