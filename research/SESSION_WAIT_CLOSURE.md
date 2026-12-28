# Relay · `wait01` 怎样证明一次中断的范围

简体中文 · [English](SESSION_WAIT_CLOSURE.en.md) · [预排](SESSION_WAIT_PROTOCOL.md) · [初次准入](SESSION_WAIT_INITIAL.md) · [接收端](SESSION_WAIT_RECEIVER.md)

**离线核对与人工结果。** 本页说明如何用独立保存的记录判断哪些会话已经关闭，哪些仍未知，哪些可以确认没有启动。当前实现接收外部提供的事实。尚未连接实机监控、进程创建或任务核验，不能证明任何真实会话已执行。

## 区分正常超时、停查和越界

[首次准入核对](../openskydive/session_wait/initial.py)用累计 CPU 锚点复算相邻差分，逐项核对睡眠前的入口、当时可见的行数、是否进入睡眠、实际采样和对应守卫。入口与检查分别取当时的游标；同刻行先于守卫。终止决定另记时刻和游标。接收端停止与排空分开，排空行保留在原始流里。

|人工情形|需要保留的证据|可以得出的判断|
|---|---|---|
|第 179 秒恰好进入循环|剩余时间够再睡 1 秒，须继续；第 180 次仍未合格才算次数用尽。|`exhausted`。|
|第 179 秒后 1 ns 进入循环|剩余不足，最后一次入口没有采样或检查。|`remaining`。|
|检查在第 30 秒结束，收行到第 180 秒|检查空洞 150 秒；即使末次入口确实发现剩余不足，也要保留中断。|不能核实持续检查，24 个会话都不能据此声称未启动。|
|第 180 秒后才进入、检查或作出决定|入口或检查记 `late`；若只迟在决定，保留原原因及越界时刻。|均不通过。|

分别报告循环入口、CPU 采样、检查之间的最大间隔，以及第一个超过 3 秒的空洞。这是额外的连续性证据要求。原联合条件和服务时限不变。首次准入前，检查间已恢复的不健康行重置整卡合格段；守卫看到的末行仍不健康或过旧则致命。联合准入后逐行检查，另查守卫、登记结束和停止时刻的读数年龄。遇到致命条件，保留首次可见位置；随后恢复不能撤销它。

## 从意向到关闭

[单会话核对](../openskydive/session_wait/binding.py)从本批预排和外部上下文确定名称、次序、上次回执、预约、版本、解释器和父进程。意向、票据、目录、启动标志、时钟、封存、进程回执和入链各有独立证据。链上的指纹按规范 JSON 本体计算；文件摘要还包括末尾 LF。

1. 先登记意向，再发票、建目录和写票据。创建调用的开始、挂起返回、加入 Job 和恢复分列。不能把调用开始算作已创建。要求初始账仅有挂起的根进程，CPU 累计量为 0。
2. 子进程身份和创建时刻必须与实际 Job、启动标志和任务时钟一致。核对固定 10 秒两端的 CPU 读数，另报全生命周期 CPU。端点误差超过 ±5 ms 时保留进程事实并标出门槛失败。
3. 从发票起，末次归零读数须严格早于 40 秒，关闭并入链须严格早于 45 秒。独立核对 UTC 预约、单调时钟顺序和自然归零。前一个回执已入链才能作为下一次交接的依据。

|已知事实|处理|
|---|---|
|只核实单个回执|保留关闭记录和可核成本，不给出后续未启动结论。任务正确性另核。|
|登记已写，缺完整回执，目录可能为空|该会话保持未知。若写入后才越界，禁止建目录。|
|外层完整、监控覆盖、工作器封存和所有前缀一致|只对最后一个已写意向之后的连续尾部认定未启动。|
|监控缺口、外层未核实或封存不一致|保留能独立核实的关闭记录，其余未知。即使有 24 个回执也不能断言整批通过。|

## 收尾时保留第一个错误

[故障处理](../openskydive/session_wait/finalize.py)要求在开始前提供全部处理函数。工作器依次尝试采集、结束解释器核对、系列封存和工作器记录；外层依次尝试监督、Job 记录、汇总、输入复查及外层记录。每个函数须明确返回成功。异常按发生顺序记录，末尾重新抛出最早的异常并保留原栈。写入回执的函数只能记录此前的前缀；调用方另核最后一次写入和实际退出。原始异常、调用栈、主机证据和进程标识留本机。

## 初次人工检查：70/72 通过，整体失败

按[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145682096)、[批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147227460)和[窗内确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147354599)，`initial01` 只用人工时钟、内存字节、异常和进程记录。单次套件于 2026-12-28 10:32:47 UTC 写出回执并以状态 1 退出。10:32:56 UTC 独立只读核对确认原失败，[签退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147373037)后不重跑。

|模块|通过/预排|检查内容|
|---|---:|---|
|[进程及封存](../tests/test_session_wait_binding.py)|30/30|身份、顺序、时限、资源端点、尾部与停止后排空。|
|[收尾](../tests/test_session_wait_finalize.py)|18/18|单项和组合故障、首次异常、封存缺失和外层核对。|
|[准入](../tests/test_session_wait_initial.py)|22/24|循环边界、停查、时钟越界和恢复时机。两项构造人工记录时报错。|

预排与启动的有序名称相同。2 个错误，无断言失败、跳过、预期失败、意外成功或受限操作。两个错误均为 `TypeError: Loop.edit() got multiple values for argument 'index'`。辅助函数的 `index` 形参用于选择记录位置，替换记录的同名字段也会给它传值。

- `test_missing_reordered_or_foreign_evidence` 在第 152 行中断。此前已核对错误指纹；乱序入口和缺失末次检查的断言未执行。
- `test_typed_clocks_and_intent_are_required` 在第 265 行中断。此前已核对非法 CPU 记录；7 种非法循环字段组合的断言未完成。

上述 9 个缺口均不计入首轮通过。没有真实监控、进程创建或模型调用。人工核对无法证明实机上持续检查到超时或未启动尾部。

|标识|值|
|---|---|
|受测版本|`2b6a8cb0e059ae60f098bb0a5ed84f97d3ad3192`|
|24 件源码清单|`3dc7f3d7f60627e73d4fe3c8952332f9a4db3ccfeaa6d2abf4806d013e09f45c`|
|72 个有序名称|`f193845800be402cac5b8d18607a7878c617410843d0e9ec176f6eb94349befe`|
|原始失败回执|`e4e01fd24c43dfa1b12fe514048767ec137196907158a0987e1286e72e298902`|

## 修订夹具后单独核对：2/2 通过

按[补充许可](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147392352)和[范围回报](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147485458)，只修改[测试辅助函数](../tests/test_session_wait_initial.py)第 44 行，改为 `def edit(self, index, /, **changes):`。这样可用位置参数选择一条记录，并用关键字替换其中的 `index` 字段。两个测试方法的正文及整个 `openskydive` 目录都与首轮相同。

|方法|这次执行到的断言|
|---|---|
|`test_missing_reordered_or_foreign_evidence`|拒绝乱序的循环入口及缺失的末次检查，共 2 处。|
|`test_typed_clocks_and_intent_are_required`|拒绝布尔序号、浮点时刻、布尔游标、整数睡眠标志、缺采样、缺检查、未睡眠却带采样这 7 种组合。|

[确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147800068)后按预排顺序执行两个完整方法一次，也保留了方法内的指纹与 CPU 前置断言。2026-12-28 10:51:01 UTC 写完回执，退出 0；10:51:06 UTC 独立只读复核通过，退出 0，随后[签退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147813599)。9 处遗漏均已在新版本覆盖。其余 70 项未重跑，首轮仍为 70/72，整轮失败。

|标识|值|
|---|---|
|修订测试版本|`e970830c915bfd6a49525d0dd43119c7bfe6d7b7`|
|两版共用的 `openskydive` 树|`8baf1b300d4220ffad9952d587210e4f1552c0df`|
|6 件源码清单|`49a2e9c3199d39319693a4cf4abcc0b6f6aa82c5213b0b87c00fea6c487cf23c`|
|2 个有序名称|`2c24c1a6fc88bb69ebad1617c32edc746b1a57a80459bc1eae5ab00fb58577e9`|
|补充检查回执|`0d633fba43dc8ee7dfccd9c397385636db2e3e3db36a9e23c1c1064633e5a11c`|
