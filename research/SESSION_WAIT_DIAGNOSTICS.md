# Relay · 首次派发的离线诊断

简体中文 · [English](SESSION_WAIT_DIAGNOSTICS.en.md) · [时间线设计](SESSION_WAIT_DISPATCH.md) · [范围协调](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150008693)

**`dispatch01` 人工检查 136/136 通过。** 这一批只验证时间、授权和得分的计算。它用[原任务表](CHECK_FORWARD_PLAN.json)和[冻结的排程函数](../openskydive/check_forward/plan.py)展开预排，输入、运算和返回值都在内存。没有读档入口；调用方先核来源及许可。人工夹具只能使用 `artificial_fixture`。历史分支只接受[原报告](https://github.com/XueNianOfficial/OpenSkydive/blob/92d7d3b20dafa049f052c0a732e507a1ee01fe75/research/CHECK_FORWARD_RUN.md)列明的 `force01` 受测版本和含换行的规范内容摘要。`wait01` 的观测不在本版输入范围。

## 如何阅读输出

- [报告](../openskydive/dispatch_study/report.py)逐项保留 `study, pair, arm, request`，两臂共 480 项。只有对应两项都能测到同一区间，才有该区间的 F 减 C。按臂、码、槽内顺序及预排路线列分母。路径不全、未派发、未核实各占独立类别；未核实中的已证未启动另有状态。禁止用其他位置补对。
- [时钟](../openskydive/dispatch_study/clocks.py)的 `cuts` 按计划和实际入队分别定位第一次到达 30 ms 的区间。`under30` 只表示时间，原始端点恰好在界上归入左边结束的区间。`progress` 对每个阶段区分更早到达、恰到界上、后来才到、最终未到、证据缺失、已证未启动。权限另报 `live`、`planned_live` 和失效阶段。撤回时可以同时出现“最终未派发”和“已经失权”。
- `stages` 中 `allowed`、`timely`、`authorized_under30` 依次要求权限、服务时限、严格小于 30 ms。`first30_a` 和 `first30_d` 另需最终正确。`p50_x100, p95_x100` 按有值记录的有符号纳秒差做线性插值，保存放大 100 倍后的整数；最小值、最大值及原时刻仍用纳秒。空样本没有分位数。
- [写入者](../openskydive/dispatch_study/writer.py)用登记事件顺序、锁内最新序号、版本和关闭边界核对守卫，分开首拒绝和首次阻止。登记结束前的交集另列；登记后只在实际等待范围内累计旧处理、排空、交接和余量。无旧写入者的余量可以包含调度及其他工作。
- [视觉](../openskydive/dispatch_study/sources.py)逐次查首候选、首发布、实读来源、送达和编码入口。被拒的缓存送达帧可以越过帧号下限，实际来源仍在下限或之前。分别记录拒读至原始返回和至有效返回；清理只有前者。有效初读的视觉分段单独汇总。若阈值落在取图日志内、却因端点校准差落在主机区间外，标为 `outside_host_interval`，保留两端差，不移动阈值。
- [动作](../openskydive/dispatch_study/actions.py)核 Delta 归属、状态交换、派发依据、页面日志和受信输入。保存先后两条命令，位移重读沿用原提议。交付区间取末次输入调用开始到页面队列读取结束。已撤销、跨界和有效交付分列。对后继另以计划、实际入队和登记为起点保存旧动作及新派发的有符号差。原 `revision.stage` 作为已核上下文保留，另核拦截条件和在途标记的一致性。

## 人工检查结果

|文件|通过 / 预排|边界|
|---|---:|---|
|[时钟和交接](../tests/test_dispatch_clocks.py)|37 / 37|相等、相邻纳秒、缺口、撤回、重叠交集和排空。|
|[事件和报告](../tests/test_dispatch_report.py)|56 / 56|人工 `X → U` 和 `O → V`、命令交换、交付包围区间、跨界位置、未配对及已配对的预排。|
|[视觉来源](../tests/test_dispatch_sources.py)|43 / 43|候选在调用前返回、入口图替换、缓存送达、代次切换、拒读和失权清理。|

按[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150552301)、[批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150611232)及[窗内确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150738540)，受测 `a0f0d4e0370bd30850341113406801860e19d387`，隔离标准库环境，单线程执行一次。独立只读复核从静态文件清单重新提取名称，逐项比对预排、启动和通过顺序。没有失败、错误、跳过、预期失败、意外成功或越界操作。两个进程均实退 0，已[签退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8150759817)。不再执行本组。

|核对对象|SHA-256|
|---|---|
|13 件文件与有序方法名的合并清单|`a0b1e96a68e5041f56236a341d562b7fa03ded7f81a85bc685d347d9d921b238`|
|136 个方法的完整名称顺序|`2424a5efd0ccfec8fcd7082da3f2b035d0f986e020b096f077e376e13534c77a`|
|本机回执|`e65383d047bf588b92806077ee4aa9695d27d728d24fcb589e74148d8aa270da`|

### 三个虚构例子

1. 同一条 F 臂 X 从入队起在 29.8 ms 派发。计划时刻比入队早 0.5 ms，故从计划起在 30.3 ms 派发，阈值落在第二条命令结束到派发守卫之间。该 X 随后失权，两个口径的正确首派发得分都是 0。
2. 后继 U 登记结束后等了 40.82 ms。旧处理占 31.82 ms，交接占 2 ms，排空占 6 ms，余量 1 ms。实际入队起第 30 ms 仍在旧处理内。登记前另有 0.18 ms 旧处理重叠，不能重复计入等待。
3. 缓存送达第 3 帧，来源为第 2 帧，下限也为 2。该次拒读后第 4 帧在 22 ns 后返回。相同的原始返回若只用于失权清理，到有效返回的间隔为空。

人工记录只构造诊断所需字段，包含指定的成功标签与故意不完整的场景，不能验证整条闭环的正确性。这些数字来自虚构时钟。没有采集、训练、推理、实机调度或性能测量。既有无图投影须另行申请；原图、回放和其他证据继续封存。历史批只有 20 项已核、460 项未启动，完整对 0/12，维持否决。
