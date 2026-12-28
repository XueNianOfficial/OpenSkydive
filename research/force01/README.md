# Relay · `force01` 分析材料 / Analysis materials

[正式结果](../CHECK_FORWARD_RUN.md) · [Results](../CHECK_FORWARD_RUN.en.md) · [协议](../CHECK_FORWARD_PROTOCOL.md) · [Protocol](../CHECK_FORWARD_PROTOCOL.en.md)

**结论。** 只有 `P01F` 经过完整核验。20 项有记录，460 项未启动，0/12 对会话完整。5 个保存请求中的 37 次强制前向都使用了与旧来源相同的像素，原调用实际读到了这些结果，判断仍为 `wait`。整批未通过，不估算配对收益或净成本。已冻结的实施说明反映采集前状态。

**Finding.** Only `P01F` passed full verification. There are 20 observed positions, 460 unlaunched positions and 0/12 complete session pairs. All 37 forced forwards across 5 save requests used the same pixels as their respective prior sources. The original calls consumed those results and still returned `wait` decisions. The series failed. Neither paired benefit nor net cost can be estimated. The frozen implementation notes describe the pre-collection state.

## 如何查阅 / Reading guide

|问题 / Question|实现 / Code|人工用例 / Artificial checks|
|---|---|---|
|第二次准入为何失败？ / Why did admission fail on the second check?|[admission_span.py](admission_span.py) · `lost_admission`|[20 cases](test_admission_span.py)|
|新窗口如何取起点？ / Where should a new window start?|[handoff_sketch.py](handoff_sketch.py) · `Handoff`|[32 cases](test_handoff_sketch.py)|
|哪个调用消费了结果？ / Which call used a result?|[uptake.py](uptake.py) · `describe`|[Attribution](test_uptake.py)|
|分母和计分如何呈现？ / How are denominators and scores presented?|[forward_tables.py](forward_tables.py) · `render`|[Tables](test_forward_tables.py)|

后两组共 40 项人工检查。四组各自的输入与许可独立于正式采集。此处保留原始程序和用例字节，平级导入以本目录为起点，未接入应用或默认测试发现。所有人工用例仅说明构造条件下的行为。交接草图未用于 `force01` 采集。

The final two suites contain 40 artificial cases in total. The fixtures and their approvals are separate from the collection. These files retain the original program and test bytes. Peer imports resolve from this directory. They are outside the application and its default test discovery. Artificial checks describe the constructed scenarios only. Collection did not use the handoff sketch.

- [采信诊断方案](uptake.md) · [Analysis plan](uptake.en.md) 是原分析所用的历史版本。正文中的计划及未执行说明按当时的状态保留。 / These are the historical specifications used for analysis. Prospective language refers to their original dates.
- [等候窗口选项](../cold-window-options.md) · [Admission options](../cold-window-options.en.md) 比较不同的重新计时规则。 / This note compares alternative rules for restarting the clock.

## 证据边界 / Evidence limits

正式分析先以外部回执摘要调用 [`release.inspect`](../../openskydive/check_forward/release.py#L291-L353)，核压缩字节、规范内容和逐项复算。`uptake.describe` 接收已核对象，`forward_tables.render` 接收同一对象与分析结果，返回五份 Markdown 文本。只传入满足格式的字典不能证明真实性。准入分析还需要单独保管的相对时钟、游标和阈值标志。摘要只能核对已有文件。

The formal analysis first called [`release.inspect`](../../openskydive/check_forward/release.py#L291-L353) with an external receipt digest, checking compressed bytes, canonical content and an independent recount. `uptake.describe` accepts the verified object. `forward_tables.render` takes the same object and the analysis result, returning five Markdown texts. A dictionary satisfying a schema cannot establish authenticity. Admission analysis also needs the separately held relative clocks, cursors and threshold flags. Digests only check files already at hand.

这里没有采集或实机执行入口。原始会话、私有进程记录、监控、模型、图像和本机回放均不随代码分发。核对真实模型和真实页面所需的材料无法从这些人工用例恢复。

This directory has no collection or live execution entry point. Original sessions, private process records, monitoring data, models, images and local replays are excluded. The fixtures cannot reconstruct the evidence required to check the real models or page.
