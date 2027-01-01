# 研究进展与可用版本

[English](STATUS.en.md) · [项目首页](../README.md) · [评测口径](../EVALUATION.md) · [全部研究](../research/README.md)

截至 2027-01-01，项目有三种可用成果。**操作电脑**请使用独立的 Windows 客户端。**看完整任务**请下载固定回放。**研究下一步动作**请从本仓库的离线训练与判分程序开始。三者的模型、输入和权限不同。

## 已经发布的桌面功能

[OpenSkydiveNative v0.3.2](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) 提供 Windows x64 源码与未签名程序。压缩包 SHA-256 为 `15db86d5ac8b80d6135121862e52590a3a94b75db28a6802e8c248492c64333f`。本轮仅整理研究仓库。

- 实机路径支持捕获、移动、拖动、键鼠按下和抬起、文本输入。已有输入验证在隔离桌面执行。接入 [本机服务](https://github.com/XueNianOfficial/OpenSkydiveNative/blob/main/README.md#本机视觉服务)后，仍需逐项确认客户端的键鼠操作。
- 画板由 AI 在透明穿透层绘制。下一次画板请求可读到标注像素及图层信息。隐藏只去掉像素，清空同时删除图层。建议验证时按“显示、隐藏、清空”依次检查这两种输入。
- **已知风险**。本地复核使用四张重复底图。只存在同名标注、问题只问按钮时，16 次读图中 15 次误选。答案没有交给执行器。该诊断说明画板标注可能被误认成操作目标，无法用它估计真实误点率。

## 可以从代码和报告核对的研究

| 研究线 | 已获得的证据 | 保留的限制 |
| --- | --- | --- |
| [改口的时机](../research/TEMPO.md) / [逐格回看](../research/TEMPO_REPLAY.md) | 学习节奏相对固定等三格的配对效用差 −0.00322，区间 [−0.00603, −0.00044]。144 条 BF16 Qwen 文本收件至主机返回 P95 为 133.27 ms，至前台采用为 150.16 ms | 模拟控制。32 个前台分支共用一次判断。144 条原记录核验通过，启动耗时与进程退出状态未知 |
| [换位与追问](../research/REFER.md) / [完整对比](../research/REFER_EVAL.zh-CN.md) | 48 组需要追问，原答只发现 19 组。40 组可通过补答消歧，配合学习定位时严格完成 102/480 个分支 | 回信来自脚本。已提问但回信过期、缺席或问题号不对的 8,160 个分支中，没有一次靠无效答复取得操作许可 |
| [视觉证据](../research/REFER_VISION.zh-CN.md) / [公开背景](../research/REFER_TRANSFER.zh-CN.md) | 开发集换位后旧坐标 0/128，学习重排 92/128，相关匹配 128/128。公开背景重绘时，学习法拒绝了大部分可见位置 | 已提供两个历史提议框。公开相邻帧 324 块中，122 块可唯一核对，全部原地不动 |
| [拖动中改口](../research/REVISION_MEMORY.md) / [可复算结果](../research/REVISION_EVAL_README.zh-CN.md) | 同分布 200 ms 时改口，完整控制器 288/288 组全成，关掉显式已发命令后为 118/288。中文分类时暂停新动作的逐条成功率为 582/640 | 前者直接给类别，后者实测 Qwen。模拟器从已按住副本起算。外观漂移、语言歧义和已提交的动作都可能导致失败 |
| [时间指代](../research/REVISION_TIME_DESIGN.md) / [双钟结果](../research/revision_evidence/clock/rates.csv) | 画面逐帧不变，只改中间时标。时间选择器在 384 对中有 211 对两路均成功，均匀重建时间为 0 对 | 涵盖 48 个合成场景，每场要求全部 16 种条件都成功时仅 3 场通过。只检验约一秒这一档的完整中文输入 |
| [事件起点与实际放置](../research/REVISION_EVAL_T3.zh-CN.md) / [松手前检查](../research/REVISION_EVAL_PERMIT.zh-CN.md) | 在同一批回复上改用事件首次观测时刻，双钟成功 254/384 对。另 48 场延迟放行，训练过的单图禁止检测从原控制的 542/768 提高到 768/768 | 前者为已见输入的离线重放，整句只通过 4/48。后者是独立合成编辑器试验，专用颜色规则也全过。不能合为整机分数 |
| [Atlas](../research/ATLAS.md) / [Relay](../research/RELAY.md) | 固定页面中的中文规划、记忆更新、执行中改口和保存纠错 | 下载包只回放历史轨迹。Relay 最终成功 28/28 与全程正确 23/28 是两项指标 |
| [Duplex](../research/DUPLEX.md) / [Recall](../research/RECALL_DENSE.md) | 异步处理与回执验证。一次配对的观测到点击中位数由 73.71 降至 46.96 ms | 结构化事件，240 次查询/组。没有达到 30 ms |
| [Stream Policy](../tools/stream_policy_blind.md) / [Stream Clock](../tools/stream_clock_blind_results.md) | 合成网格中，时长、改口、按住、暂停和恢复可以逐帧计分 | 暂停 24 帧和 48 帧时，主表最佳策略合规恢复均为 0/96。帧间隔是模拟时间 |
| [Flow](../research/FLOW_RETRIEVAL.md) / [因果审计](../research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) | 发现旧位置失效、抬起时换目标、外部效果冒充自身成功等反例。16 个固定浏览器控制均有记录 | 浏览器读图、指令输出和裁判有替身。合并代码不改变默认派发 |
| [语言核验](../research/duplex_mdeberta_nli_pilot_independent_result.md) / [事务历史](../research/duplex_transaction_ast_origin_expansion_review.md) | 补充嵌套重复和历史来源检查。[MiniLM](../research/duplex_pretrained_minilm_preflight_negative.md) 与 mDeBERTa 均保留负结果 | 结构合法不能证明语义正确。未上线新验证器 |
| [会话交接](../research/SESSION_WAIT.md) / [来源记账](../research/SOURCE_EDGE.md) | 离线复算会话等待规则和来源事件。前轮比较中断，完整配对 0/12 | 不能比较两种采集策略的速度，也没有 Windows 原生流的加速结论 |

## 桌面策略的三次比较

1. **V1 独立测试**。[公开对照](../research/DESKTOP_RESULTS.md)包含 3 档容量、2 种监督、2 个种子。59,607 个动作步骤按训练、开发、测试分为 47,685 / 5,961 / 5,961。144 段录屏提供变化监督，其中 114 段训练。大模型加入录屏的联合命中差为 +0.28 个百分点，95% 配对区间 [−0.24, +0.83]。
2. **V1 与 V2 开发对照**。[Ubuntu](../research/DESKTOP_CONTINUITY.md) 补充 3,120 条完整轨迹、49,348 步，分区为 34,439 / 7,381 / 7,528 步。[扩容实验](../research/DESKTOP_SCALE_RESULTS.md)未用终测。加入 Ubuntu 后，大型 X 模型在 V2 增加 13.18 点，V1 下降 2.95 点。XU 对 LU 的容量收益仅 +0.4683 点，未达预设门槛。V1 上 7,680 次预测的各组最高 P95 为 10.26 ms，不含采集与执行。
3. **本地冻结图文特征复核 B1**。仅有汇总，原始预测和特征留在本地。V1 开发集 5,961 行中有 5,013 个目标。两个种子 51271、51272 在第 3,000 步逐样本重算。仅快分支 A 为 16.71%，加入冻结视觉 V 为 22.65%，仅加入冻结文本 T 为 16.76%，两者都有 B 为 22.98%。按 1,457 个连通组配对重抽 2,000 次，V−A 为 +5.945 点 [4.984, 6.936]，B−V 为 +0.329 点 [−0.237, 0.904]。缓存特征不能用于推断实时耗时。B 的批量与单图对比在 11,922 行次中有 321 次预测格变化，联合判定 30 次由对变错、28 次由错变对。

## 未通过的 GPU 实验

本地 dev-v01 只完成首个种子的一部分。5,961 行自然序列上，原生与 CUDA Graph 路径七项输出和状态一致，主机输入就绪至取回结果的 P95 分别为 39.47 和 6.86 ms。随后在原生断帧同步对照出现 `cudaErrorIllegalAddress`。整轮按失败记录，故障来源未定位，不能宣布 30 ms 达标或将异常归因于 CUDA Graph。三个独立短诊断通过，未覆盖长程异步现场。dev-v02 未启动。

## 如何继续

先看[研究计划](../research/STREAMING_RESEARCH_AGENDA.md)和[分支处理记录](BRANCHES.md)。[复现指南](REPRODUCE.md)区分公开示例、需自行准备数据的实验和只保留汇总的诊断。协议里的未来时态和旧版执行命令属于当时的冻结记录。当前协作流程以[交接指南](AGENT_HANDOFF.zh-CN.md)为准。
