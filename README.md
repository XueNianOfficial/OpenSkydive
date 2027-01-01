# OpenSkydive

简体中文 · [English](README.en.md)　｜　[研究进展](docs/STATUS.md) · [运行与复现](docs/REPRODUCE.md) · [全部实验](research/README.md) · [爱发电](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)

OpenSkydive 研究如何让本地模型一边看屏幕、一边操作，并在用户改口时及时撤回旧计划。一个贯穿项目的问题是，模型看见了正确按钮，等鼠标按下时，按钮还在那里吗？

## 从这里开始

| 想做什么 | 入口 | 需要准备 |
| --- | --- | --- |
| 体验 Windows 桌面助手 | [Native v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) · [配置本机视觉服务](https://github.com/XueNianOfficial/OpenSkydiveNative/blob/main/README.md#本机视觉服务) | 未签名的 x64 独立客户端。AI 功能另需本机服务，键鼠操作逐项确认 |
| 回看同一次改口的两种结果 | [中文双路回放](research/REVISION_LANGUAGE_REPLAY.md) · [这一轮的结论](research/REVISION_MEMORY.md) | 从仓库用 Python 和 NumPy 在本地生成，含 96 句合成输入的实际模型输出。无需 GPU，不操作桌面 |
| 看模型如何改口、纠错 | [Relay 回放 ZIP](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-14/Relay-14.zip) · [Atlas 回放 ZIP](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) | 完整解压后打开 `index.html`。离线浏览，不用 GPU，不会操作桌面 |
| 训练或检查策略 | [开发指南](DEVELOPMENT.md) · [架构](docs/INTERNALS.md) · [评测](EVALUATION.md) | Python 3.12。可先运行 CPU 合成示例，正式实验按路线准备数据和权重 |

**画板由 AI 绘制。** 透明层上的矢量图形和文字允许点击穿透。下一次画板请求会把可见标注合成到模型输入图像。隐藏后仍保留可编辑的图层信息，清空才会同时移除两者。研究策略权重尚未接入客户端。

## 从一次取消开始

在仓库根目录运行以下命令，新建离线回放。生成页面只需要 Python 3.12 标准库。浏览器不会接管键盘、鼠标或桌面。

```powershell
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html
```

按[回放指南](research/TEMPO_REPLAY.md)打开 `artifacts/tempo/viewer/compare.html`，默认是第 77 条。两路都把新指令识别成取消。左路松手已经发出，副本仍在收件 50 ms 后落地。右路多等了几格，保住了改口的机会。拖动时间轴，把每格的建议、实际发出和生效结果逐列对照。第 126 条则是另一个错误，用户只是复述旁人的话，模型却当成了要执行的指令。

![第 8 格，左路松手已生效，右路还有机会取消](docs/tempo.png)

[144 条请求的结果](research/TEMPO.md) · [逐句原始数据](research/tempo_evidence/results/calls.csv) · [复算与恢复记录](research/TEMPO_EVAL.zh-CN.md)

**本分支的结果来自隔离实验。** 144 条请求的逐条记录通过了恢复核验，原进程的收尾记录缺失。加载、预热和退出状态未知。所有轨迹都从副本已按住开始。这些研究策略均未接入实机控制。

### 找准了，为什么还会做错？

在同一页面点 **C · 追问**。第 5 号里，一路误撤销，一路追问后没找到目标，第三路找到换位后的卡片并正确松手。点旧快照可以放大对照 AI 的圈框和当前画面。再看第 22 号，定位准确反而让模型把转述的话执行了。回放精选 8 例，[完整对比](research/REFER.md)涵盖 96 组对话。

## 研究进展 · 2027-01-01

| 问题 | 观察 | 适用范围 |
| --- | --- | --- |
| 模型自己选择起步时机有用吗？ | [Tempo](research/TEMPO.md) 里固定等三格的普通任务完成时间为 494.0 ms，略优于学习节奏。双模型一致才采纳，含糊句的终结率从 42.25% 降至 18.68%，明确句完成率也从 91.40% 降至 71.69% | 144 个合成场景和 144 条消息。终结包括松手与取消。两项学习策略都保留为实验 |
| 该不该动手？ | [两轮指代](research/REFER.md)里，把学习定位换成相关匹配，严格完成从 484 次增至 576 次，错误终结也从 140 次增至 180 次 | 每种方法 1,152 条相同分支。新增 40 次错误均为未获授权的松手。已给定旧图框，答复由脚本提供 |
| 旧图块能追上移动的对象吗？ | [真实背景迁移](research/REFER_TRANSFER.zh-CN.md)中，受控重绘换位后学习法命中 38/712 和 38/584，简单相关匹配为 268/712 和 306/584 | 来自两套公开训练分区。真实相邻帧里可核对的 122 个图块均未移动。[新设计](research/FOLLOW_DESIGN.md)固定提示图和末帧，只换中间路径 |
| 拖动过程中用户改口怎么办？ | [两帧记忆和快慢控制](research/REVISION_MEMORY.md)在等中文分类时暂停新动作，成功从 352/640 增至 582/640，错放从 96 次降至 0 次。查看[实测判分](research/REVISION_EVAL_LANGUAGE.zh-CN.md) | 80 句明确要求，每句 8 个隔离分支。12 句歧义里只有 5 句判为不确定，尚不能依此开放实机操作 |
| 增大模型能改善操作吗？ | [12 组训练](research/DESKTOP_RESULTS.md)中，只用动作数据，约 77 万至 2,466 万参数的联合命中从 **15.27% 升至 18.19%**。加入录屏后为 18.47% | AgentNet Windows/macOS 测试集 4,923 个定位目标。需动作类别正确且预测落点误差 ≤ 0.05 |
| 还应继续扩容吗？ | [约 9,848 万参数的对照](research/DESKTOP_SCALE_RESULTS.md)提高 0.47 个百分点，95% 区间跨零，训练耗时约翻倍 | 两个开发集等权。保留原默认配置。另见 [Ubuntu 完整轨迹](research/DESKTOP_CONTINUITY.md) |
| 能及时改口和停止吗？ | [中文时长任务](tools/stream_clock_blind_results.md)最佳原始策略完成 5,874/6,720。暂停 8、12、24、48 帧时合规恢复分别为 94/96、49/96、0/96、0/96。V1 大型混合组两次训练各只识别出 312 次停止中的 19、22 次 | 前者是合成闭环，后者预测人类下一步。二者都不足以授权无人值守操作 |
| 坐标能保留多久？ | [Flow](research/FLOW_RETRIEVAL.md) 在一组每帧换位的场景中，192 次首次选择全部正确，20 ms 后沿用旧坐标仅 15 次正确 | 合成压力测试。[隔离浏览器](research/DUPLEX_CAUSAL_HEADLESS_RESULT.md)还区分了按下、抬起、应用效果和视觉确认 |

[可行性判断](FEASIBILITY.md) · [计时口径与未通过的 GPU 实验](docs/STATUS.md) · [下一轮实验](research/STREAMING_RESEARCH_AGENDA.md) · [数据来源](SOURCES.md)

## 看一次纠错

打开 Relay **第 23 条**。页面提示已保存，但便签少了一个字。沿时间线比较草稿、首次保存和补写后的画面。**第 15 条**展示用户中途改口时，已有动作和新计划如何交接。回放包含 28 个任务、306 帧，发布版本固定在第十四阶段。

![Relay 回放中的屏幕、验证分数和并行时间线](docs/relay.png)

[Relay 的 178 条轨迹](research/RELAY.md)来自固定的隔离 Edge 任务。启用验证后最终完成 28/28，关闭验证时 15/28。全程无误开或误写为 23/28，改口与停止处理正确 10/10。并行与串行的端到端中位数分别为 1,361 ms 和 1,090 ms，本轮串行更快。

<details>
<summary>更早的 Atlas 回放与历史实验</summary>

[Atlas](research/ATLAS.md) 展示跨页面记忆与中文规划。[Duplex](research/DUPLEX.md) 研究并发调度，[Recall](research/RECALL.md) 检查跨窗口回执，[Flow](research/FLOW.md) 追踪画面证据的有效期。参见[按问题编排的完整目录](research/README.md)。

![Atlas 回放中的桌面和记忆更新](docs/atlas.png)
</details>

## 参与项目

欢迎提交可复现的反例、跨设备计时或文档修正。先读[交接指南](docs/AGENT_HANDOFF.zh-CN.md)和[分支记录](docs/BRANCHES.md)。请勿上传真实桌面截图、指令原文或模型缓存。

[研究讨论](https://github.com/XueNianOfficial/OpenSkydive/issues/2) · [赞助与设备合作](SPONSORS.md) · [通过爱发电支持项目](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)
