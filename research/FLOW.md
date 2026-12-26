# Flow · 视频输入与时间感知

[English](./FLOW.en.md) · [采集实现](../openskydive/flow/benchmark.py) · [逐帧证据](./flow/) · [真实时间戳诊断](./FLOW_CLOCK.md) · [合成计时消融](./FLOW_TIME.md) · [计时模型输出](./flow/time.json)

[事件跳算与恢复首帧](FLOW_ACTIVATION.md) · [指针反馈](FLOW_SERVO.md) · [掉帧重试](FLOW_REACQUIRE.md) · [撤销窗口](FLOW_CANCEL.md) · [在途动作](FLOW_PREDISPATCH.md) · [研究建议](STREAMING_RESEARCH_AGENDA.md)

**先让模型及时看到变化，再用源时间戳驱动记忆。** 在隔离页面上，四线程 Reader 通过视频轨在 30 ms 内认出了 162/192 次变化，原截图路径为 50/192。视频轨的 P95 仍为 36.97 ms。所有计时截至 Reader 输出，不含 Qwen、规划、鼠标派发和环境响应。项目默认执行路径保持不变。

OpenAI [公开介绍](https://openai.com/index/meet-skydive/)描述了边操作边接收实时桌面视频，以及感知时间流逝的能力。这里独立验证两条工程假设。公开介绍没有给出具体采集 API、零拷贝承诺或内部计时机制。

## 一次变化，四条路径

同一台 i9-14900KF、Edge 159.0.4402.78 无头模式、冻结的 Relay Reader 在 CPU 上运行。每轮 8 个种子，每个布局依次切换 24 次窗口，名义时长 40、80、160 ms 各 8 次。每个种子四路共用场景、顺序和目标，按四轮平衡顺序轮换。两种线程数是分开运行的批次，机器负载和调度未锁定。初次单线程归档没有 `threads` 字段，保留原件。

| CPU 线程 | 路径 | 送达 P50 | 变化至首次正确 P50 / P95 | 切换前正确 /192 | 30 ms 内正确 /192 | 短变化及时 /64 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CDP 截图 | 15.45 | 64.85 / 82.02 | 129 | 1 | 1 |
| 1 | CDP 推流 | 19.86 | 63.55 / 77.64 | 128 | 0 | 0 |
| 1 | 视频轨 | 5.74 | 50.12 / 63.23 | 143 | 0 | 15 |
| 1 | 自有画布 | 4.57 | 50.39 / 64.13 | 142 | 0 | 14 |
| 4 | CDP 截图 | 15.45 | 32.85 / 48.77 | 182 | 50 | 55 |
| 4 | CDP 推流 | 17.53 | 35.94 / 47.95 | 181 | 14 | 53 |
| 4 | 视频轨 | 6.11 | 24.56 / 36.97 | 192 | 162 | 64 |
| 4 | 自有画布 | 4.78 | 23.28 / 33.18 | 192 | 165 | 64 |

单位为毫秒。短变化按下次切换截止。送达从被编码帧的页面绘制调用完成算到 Python 拿到 480×288 RGB。首次正确从窗口首次绘制开始，包含等待新采样、传输、排队和模型推理。未得到正确判断的事件不进入延迟分位数，仍留在成功率分母。四线程截图有 1 次无识别帧、9 次过晚。逐帧分类按 12 个窗口分数的最大值判定，不设弃答。表中统计的是有限布局上的重复测量。

- CDP 路径复用 Studio 的 JPEG 92 截图与推流，解码后缩小。视频轨用 [captureStream](https://www.w3.org/TR/mediacapture-fromelement/) 和 [MediaStreamTrackProcessor](https://www.w3.org/TR/mediacapture-transform/) 读取 [VideoFrame](https://www.w3.org/TR/webcodecs/)，先缩小，再通过本机回环传递 RGBA。自有画布跳过视频轨，直接读出相同尺寸。由此避开 JPEG 和逐次截图，仍需像素回读、传输和转换。比较的是整条实现路径，无法分离每一项开销。
- 页面每次刷新都画序号，首次与最后一段不计分。采集端用序号去重、绑定绘制记录，送进过滤器和模型前遮住标记。序号会使静止画面持续重绘，测试不能推断无标记桌面的空闲功耗。仅保留一帧待处理输入，晚到结果仍按其原始窗口计分。发送端忙时跳过新帧。以 `all_` 开头的计数包含预热和收尾。
- 前后各测 12 次跨时钟往返，各取最低 RTT 的中点估计偏移，取两端偏移均值。按更大 RTT 的一半、偏移漂移的一半和 0.2 ms 之和向迟到方向留量。这是经验估计。页内绘制计时可能在相邻刷新相等，窗口边界仍须满足最短时长。这里没有测物理显示器或捕获用户桌面。

## 怎样减少重复推理

另跑四线程配对组。比较当前 RGB 和上次放行的 RGB，最迟在放行后 100 ms 的首个新样本再检查。未传到 Python 的帧没有补偿。这里节省的是 Reader 调用，传输依然发生。下表列全程调用数，命中仅统计正式变化。

| 场景与方法 | Reader 调用 | P50 / P95（ms） | 切换前正确 | 30 ms 内正确 |
|---|---:|---:|---:|---:|
| 静止背景，连续 | 1853 | 25.55 / 39.06 | 190/192 | 141/192 |
| 静止背景，完全重复跳过 | 304 | 16.41 / 24.27 | 192/192 | 190/192 |
| 移动光标，连续 | 1283 | 27.10 / 39.68 | 142/144 | 90/144 |
| 移动光标，完全重复跳过 | 1256 | 29.32 / 42.95 | 142/144 | 77/144 |
| 移动光标，按面积 | 1224 | 29.71 / 44.75 | 144/144 | 68/144 |
| 新布局移动光标，连续 | 1793 | 26.00 / 38.45 | 189/192 | 133/192 |
| 新布局移动光标，面积与色差 | 304 | 16.29 / 22.08 | 192/192 | 192/192 |

双路按种子交替先后，三路试遍六种顺序。移动光标用 12×12 色块模拟。完全重复判定在移动组没有跳过一帧。只按面积过滤时，缩小图像有至少 128 个像素改变即放行，六轮合计仅跳过 8 帧。根据这次失败，另选种子 28501–28508，只统计任一通道变化大于 32 的像素，仍要求至少 128 个。第一次整组运行在 28503 上出现三次传输错误，已[保留失败记录](./flow/rejected/video.json.gz)，审计拒绝该整组。表中最后两行来自完整重跑。

**不建议将面积和色差过滤器默认打开。** [反例测试](../tests/test_flow_video.py)显示它会暂时忽略 10×10 高亮提示和大块低对比度更新。短暂提示可能在下次强制复核前消失。新布局只改变既有生成器的种子，未覆盖真实桌面、自然视频、文字输入、滚动或任意光标。

## 研究决策

在[相同训练步数的单速与事件调度对照](./FLOW_MULTIRATE_CONTROL.md)中，事件模型在一次改口的 128 帧组中三个种子均通过 64/64。加入第二次改口的新组中，恢复主目标时三个种子均为 0/64。后续应把指令数量和顺序作为独立测试因素。

新增两组独立实验。在[中断恢复实验](./FLOW_MULTIRATE.md)中，固定四次指令，比较每帧、定期和按事件更新慢记忆。在[采样实验](./FLOW_GAP_CLOCK.md)中，第一次看见目标就请求后续观测，比确认缺口后再补采更有效。额外采样只有一半能送达时，保守计时策略在 512 条中只通过 210 条，低于直接累计的 283 条。两组都使用合成观测，仍需在联合闭环里验证。

视频轨继续作为隔离实验输入，时间差优先来自源 PTS。四线程对 100 ms 停留的首个有效采样命中 52/64，首次看到之前的时长仍不可恢复。合成实验中 GRU 负责选择可见目标，整数时钟执行已知时限，掉帧后对照完整轨迹仍有 8 次误动。两个研究目前分别运行。

下一项闭环实验应先让画面携带短暂小通知、相似文本和遮挡，比较全帧、低分辨率变化检测和可学习的局部重读。在用户改口、等待动作结果、时钟空档时强制取新证据，单列误动、漏看、过期派发、首个有效动作 P95 与 Reader 调用数。仅在同等任务正确率下讨论节省的计算量。

## 复核与重跑

已有 [CPU 单线程](./flow/one/summary.json)、[四线程](./flow/four/summary.json)、[静止](./flow/static/summary.json)、[移动](./flow/motion/summary.json)、[新布局](./flow/contrast/summary.json)摘要及同目录下的原始分数和相对时刻。归档不含截图或模型文件。项目环境装好 desktop 依赖即可运行测试。重跑采集另需本机 Edge 和 [Relay](./RELAY.md) 训练的 `artifacts/relay/observer.pt`。运行时间随机器负载变化。

```powershell
python -B -m pytest -q tests/test_flow_video.py tests/test_flow_clock.py tests/test_flow_time.py
python -B -m openskydive.flow.metrics research/flow/contrast/video.json.gz
python -B -m openskydive.flow.clock
python -B -m openskydive.flow.time_policy
python -B -m openskydive.flow.benchmark --threads 1 --output artifacts/flow/one
python -B -m openskydive.flow.benchmark --threads 4 --output artifacts/flow/four
python -B -m openskydive.flow.benchmark --threads 4 --pair-static --output artifacts/flow/static
python -B -m openskydive.flow.benchmark --threads 4 --motion --count 6 --output artifacts/flow/motion
python -B -m openskydive.flow.benchmark --threads 4 --contrast --output artifacts/flow/contrast
```
