# Recall · 何时允许保存结果改写记忆

简体中文 · [English](./RECALL_RECEIPTS.en.md) · [上一组记忆实验](./RECALL.md) · [实现](../openskydive/recall/verified.py) · [测试](../tests/test_verified_recall.py)

**结论**　看到“已保存”不足以更新工作书签。草稿可能已被截断，或用户在等待结果时已经改口。增加草稿复核和请求有效性检查后，隔离 Edge 中恢复到正确窗口的次数从 36/60 提高到 60/60。该指标只检查最终打开的窗口。截断的便签仍然需要修复。

## 隔离 Edge 实验

在 12 个布局上各测 5 种条件，布局内随机排列。预先绑定工作与备用窗口，选中工作后暂停。在第三个窗口输入虚构便签并实际按回车保存。默认约定是将最近一次有效保存所在窗口记为工作窗口。测试器随后把同一终态投递两次，并从中立窗口发出“继续”。每个执行组独立复位到同一场景，通过视觉定位、必要时翻页和真实浏览器点击确认结果。前台窗口由测试器切换，策略只接收各帧的学习特征、规定的指令事件和验证证据。

| 条件 | 视觉门直接写入 | 视觉门只投递一次 | 要求终态通过 | 完整回执验证 |
|---|---:|---:|---:|---:|
| 正常保存 | 12 | 12 | 12 | 12 |
| 延迟保存 | 12 | 12 | 12 | 12 |
| 保存被拒 | 12 | 12 | 12 | 12 |
| 保存截断末字 | 0 | 0 | 12 | 12 |
| 保存完成、消费前改口 | 0 | 0 | 0 | 12 |
| **合计** | **36** | **36** | **48** | **60** |

第一列与最后一列为[实际浏览器记录](./recall/receipt-probe.json)，中间两列为[同一批特征的离线消融](./recall/receipt-probe-ablation.json)。四组共享 Reader、混合策略和视觉门。第三列沿用 Relay 在草稿不一致时把 accept 改为 retry 的终态。离线重算同时对首尾两列的 logits 做数值核对。去重在这组任务中没有提高最终正确率，它限制同一结果最多写一次。改口由请求版本更新模拟，没有调用 Qwen。

**保留失败样例。** [首轮固定 8 次读取](./recall/receipt-eight.json)得到 34/60 和 58/60，[各组预测](./recall/receipt-eight-ablation.json)记录了两次遗漏。布局 122000 和 122001 的第八次检查都在提交后约 199 ms 仍读到“处理中”，稍后保存完成。复测改用 1,200 ms 等待预算并将视觉编码移到工作线程。新一轮的 12 次延迟保存实际在 198–213 ms、7–8 次检查内完成。两项改动和系统调度同时变化，无法单独归因。超过八次仍继续等、持续等待到超时的行为另有受控时钟回归测试。配置的延迟不等于实际展示时间。

## 接入约定

1. 每次运行独立创建 `VerifiedMemory`。单一事件循环内按请求到达顺序调用 `submit(version)`，包括停止和改口。显式指令通过 `command` 提交。旧推理结果不能在新指令后落地。
2. 保存派发时调用 `expect(version, ordinal, goal)`。ordinal 是完整 actions 数组中的位置，从 0 开始。保留返回的对象。只在终态时调用一次 `await consume(ticket, journal)`。等待时继续观察，失败重试注册新动作。时钟与自有日志使用同一单调起点，单位 ms。
3. 根据帧序号与上次消费下限共同定位读取，追溯实际编码源和代次。草稿在派发之后、提交完成之前取得。每个 WAIT 后必须有更新的编码源。动作边界使用高精度 boundaries，三位小数时间只做一致性核对。前台要与目标一致，最终 accept 必须有对应的草稿比较记录且 mismatch 小于 0.5。
4. 先在临时会话计算候选记忆，提交前再复核请求版本、有效期、动作与证据。取消、重复投递、处理中改口或视觉门拒绝均不会发布该候选。验证组件不会发送任何键鼠事件。此接口用于可信的本地实验日志，不验证外部日志来源。

## 独立配对复核

使用[协作 Issue #2](https://github.com/XueNianOfficial/OpenSkydive/issues/2)中的 fixed01 四轮数据。每轮为 28 题 × 4 种调度模式。[汇总](./recall/paired-receipts.json)含 448 条轨迹、384 次保存、251 次 WAIT。272 次完整保存写入，48 次拒绝、48 次截断、16 次忽略都被拦截。384 次重复投递均被拒绝。模拟器 received 只用于结束后对照。离线时钟固定在最后一次检查时刻，这组复核不测真实消费延迟，分母也不与上面的 60 条任务合并。

## 复现

沿用 [Recall 训练步骤](./RECALL.md)生成 hybrid.pt 与 gate.pt，另需 Relay 的 observer.pt 和 receipt.pt。浏览器和模型推理均可在无 CUDA 的环境中运行。使用共享权重时为 receipt_probe 添加 `--relay <Relay 权重目录>`。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/test_verified_recall.py tests/test_recall.py
& $py -m openskydive.recall.receipt_probe --legacy-eight
& $py -m openskydive.recall.receipt_replay --legacy-eight
& $py -m openskydive.recall.receipt_probe
& $py -m openskydive.recall.receipt_replay
```

打开 `artifacts/recall/receipts/index.html` 查看 562 帧本地回放。旧模式只保存特征与回执。重新运行会覆盖本地同名文件。若持有完整的配对日志，可执行 `python -m openskydive.recall.receipt_probe --paired <日志目录> --rounds 1 2 3 4`。研究分支仅提供外部日志的汇总，未上传截图、权重和其他工作树的原始日志。

**适用范围**　固定双书签、单次更新、受控布局和人工设定的角色语义。未验证连续多次跨请求写入的长期稳定性、原草稿本身已错误的情况或任意真实桌面。下一步可让同一会话连续处理多轮不同窗口的回执，复核新提交能否覆盖旧记忆，并保留失效和重复回执的并发测试。
