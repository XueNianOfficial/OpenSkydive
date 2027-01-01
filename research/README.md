# 研究目录 · Research index

[首页](../README.md) · [English](../README.en.md) · [研究进展](../docs/STATUS.md) · [Status](../docs/STATUS.en.md) · [评测](../EVALUATION.md) · [Metrics](../EVALUATION.en.md)

先按问题找入口，再展开目录查看原始协议、完整结果与反例。同一条目优先并列两种语言。下方覆盖本目录及子目录中的 437 份研究文档（不含本页）。冻结方案保留实验当时的版本、步骤和结论。旧分支的去向见[提交与归档表](../docs/BRANCHES.md)。

Start with a question or expand a section for protocols, results and counterexamples. Paired links give both languages where available. This index covers 437 research documents below this directory, excluding this page. Frozen reports retain their original scope and paths. See the [branch record](../docs/BRANCHES.md) for superseded names.

| 想查什么 · Question | 阅读顺序 · Reading path |
| --- | --- |
| 同一句话为何有时来不及？ · Timing | [回放 / Replay](TEMPO_REPLAY.md) · [结果](TEMPO.md) · [Findings](TEMPO.en.md) |
| 对象换位后怎样找回？ · Relocation | [视觉](REFER_VISION.zh-CN.md) · [真实背景](REFER_TRANSFER.zh-CN.md) · [Transfer](REFER_TRANSFER.en.md) · [运动 / Motion](FOLLOW_DESIGN.md) |
| 何时可以动手？ · Authorization | [追问 / Clarification](REFER_DESIGN.md) · [语音](SPEECH_ACTION_DESIGN.md) · [Speech](SPEECH_ACTION_DESIGN.en.md) |
| 拖动中改口 · Revising a drag | [研究结论](REVISION_MEMORY.md) · [Findings](REVISION_MEMORY.en.md) · [回放 / Replay](REVISION_LANGUAGE_REPLAY.md) · [验收 / Validation](REVISION_VALIDATION.md) |
| 训练用了哪些数据？ · Training data | [V1](DESKTOP_REPRODUCTION.md) → [V2](DESKTOP_CONTINUITY.md) → [扩容方法 / Methods](../docs/desktop-scale.zh-CN.md) → [开发集结果 / Development](DESKTOP_SCALE_RESULTS.md) |
| 模型能否及时改口？ · Revisions | [Policy 盲测](../tools/stream_policy_blind.md) → [Clock 方案](../tools/stream_clock_blind.md) → [独立结果 / Results](../tools/stream_clock_blind_results.md) → [激活 / Activation](FLOW_ACTIVATION.md) |
| 模型点击后发生了什么？ · Effects | [Relay](RELAY.md) → [回执 / Receipts](RECALL_RECEIPTS.md) → [浏览器控制 / Controls](DUPLEX_CAUSAL_HEADLESS_RESULT.md) |
| 下一轮优先解决什么？ · Priorities | [GPU 与记忆 / Status](../docs/STATUS.md) → [计划 / Agenda](STREAMING_RESEARCH_AGENDA.md) → [交接 / Handoff](../docs/AGENT_HANDOFF.zh-CN.md) |

<details>
<summary><strong>拖动中改口的时机 · Timing a revision</strong> (12)</summary>

- [为什么听懂仍来不及](TEMPO.md) · [What was already in flight?](TEMPO.en.md)
- [离线双路回放 · Offline replay](TEMPO_REPLAY.md)
- [研究问题与判据](TEMPO_DESIGN.md) · [Design and criteria](TEMPO_DESIGN.en.md)
- [起步时机登记](TEMPO_PACE_PROTOCOL.zh-CN.md) · [训练与开发](TEMPO_PACE_RESULT.zh-CN.md)
- [中文指令登记](TEMPO_INTENT_PLAN.md) · [独立字符模型](TEMPO_INTENT.md)
- [独立评测登记](TEMPO_EVAL_PROTOCOL.zh-CN.md) · [全量结果](TEMPO_EVAL.zh-CN.md) · [Evaluation](TEMPO_EVAL.en.md)

</details>

<details>
<summary><strong>标记、换位与追问 · Visual identity and clarification</strong> (17)</summary>

- [为什么定位更准却多做错了 40 次](REFER.md) · [Why did better localization cause 40 more errors?](REFER.en.md)
- [设计与判据](REFER_DESIGN.md) · [Design and criteria](REFER_DESIGN.en.md)
- [模型训练登记](REFER_VISION_PROTOCOL.zh-CN.md) · [训练与开发](REFER_VISION.zh-CN.md) · [Visual development](REFER_VISION.en.md)
- [两轮授权登记](REFER_DIALOG_PLAN.md) · [问题编号与回执](REFER_DIALOG.md)
- [独立评测登记](REFER_EVAL_PROTOCOL.zh-CN.md) · [定位器替换](REFER_NCC_DIALOG.zh-CN.md) · [Paired locator control](REFER_NCC_DIALOG.en.md)
- [迁移登记](REFER_TRANSFER_PROTOCOL.zh-CN.md) · [公开背景](REFER_TRANSFER.zh-CN.md) · [Public backgrounds](REFER_TRANSFER.en.md)
- [双画风视觉与对话验收](REFER_EVAL.zh-CN.md) · [Relocation and clarification](REFER_EVAL.en.md)

</details>

<details>
<summary><strong>发声、理解与动手 · Speech and action</strong> (10)</summary>

- [发声与执行的三个时刻](SPEECH_ACTION_DESIGN.md) · [Speech, understanding and effects](SPEECH_ACTION_DESIGN.en.md)
- [语言读出与缓存登记](SPEECH_PROBE_PROTOCOL.zh-CN.md) · [训练顺序和转录误差](SPEECH_PROBE_DIAGNOSTICS.zh-CN.md)
- [低余量回退诊断](SPEECH_PROBE_FALLBACK.zh-CN.md)
- [语音、许可与物理结果的独立验收](SPEECH_EVAL_PROTOCOL.zh-CN.md)
- [中文许可头的训练与运行](SPEECH_PROBE_RUNBOOK.zh-CN.md)
- [离线语音交付与并发复查 · Audio and controller integration](SPEECH_AUDIO.md)
- [只提前退回澄清](SPEECH_EXIT_DESIGN.md) · [Early deferral](SPEECH_EXIT_DESIGN.en.md)

</details>

<details>
<summary><strong>相同末帧下的运动 · Motion with matching final frames</strong> (6)</summary>

- [为什么需要中间帧](FOLLOW_DESIGN.md) · [When do we need video?](FOLLOW_DESIGN.en.md)
- [图像变化与跳帧](FOLLOW_CAPTURE.md) · [Pixel changes and drops](FOLLOW_CAPTURE.en.md)
- [几何与像素对照](FOLLOW_PIXEL_PLAN.md) · [学习对应、卷积 GRU 和速度匹配](FOLLOW_VISION_PROTOCOL.zh-CN.md)

</details>

<details>
<summary><strong>拖动中的视觉记忆与改口 · Visual memory and changing requests during a drag</strong> (96)</summary>

- [拖动时收到新要求能否及时换目标](REVISION_MEMORY.md) · [Can a drag change course before release?](REVISION_MEMORY.en.md)
- [三个研究问题与验收门槛](REVISION_DESIGN.md) · [Three research questions and acceptance criteria](REVISION_DESIGN.en.md)
- [离线回放 · Replay a revision](REVISION_REPLAY.md)
- [中文改口双路回放 · Replaying measured requests](REVISION_LANGUAGE_REPLAY.md)
- [实测一条流的命令行](REVISION_LANGUAGE_CLI.md) · [Run an isolated stream](REVISION_LANGUAGE_CLI.en.md)
- [复算记忆与语言分支](REVISION_EVAL_README.zh-CN.md) · [Recompute memory and language results](REVISION_EVAL_README.en.md)
- [回归测试与交付核验 · Validation](REVISION_VALIDATION.md)
- [编辑器、观测与物理判分](REVISION_PROTOCOL.zh-CN.md) · [Editor, observations and outcome rules](REVISION_PROTOCOL.en.md)
- [首轮封存验收设计](REVISION_PROTOCOL_EVAL.zh-CN.md)
- [视觉控制器及消融](REVISION_CONTROL.md) · [Motor controller and ablations](REVISION_CONTROL.en.md)
- [控制训练登记](REVISION_CONTROL_REGISTER.zh-CN.md)
- [快控权重与运行锁定](REVISION_CONTROL_LOCK.zh-CN.md)
- [同时移除两种记忆的对照](REVISION_CONTROL_DOUBLE.zh-CN.md)
- [能否提前为改口留出时间](REVISION_MARGIN.md) · [Preserving the option to revise a drag](REVISION_MARGIN.en.md)
- [提前等待实验登记](REVISION_MARGIN_REGISTER.zh-CN.md)
- [M1　历史、在途命令与截止时间](REVISION_EVAL_M1.zh-CN.md) · [M1 · History, pending commands and deadlines](REVISION_EVAL_M1.en.md)
- [训练两图视觉记忆](REVISION_MEMORY_TRAIN.md) · [Train the two-frame memory](REVISION_MEMORY_TRAIN.en.md)
- [单帧和双帧训练登记](REVISION_MEMORY_TRAIN_PLAN.md)
- [M2　连续亮起与相邻事件](REVISION_EVAL_M2.zh-CN.md) · [M2 · Events of varying duration](REVISION_EVAL_M2.en.md)
- [M2 独立验收登记](REVISION_EVAL_MIXED.zh-CN.md)
- [M2 混合时长训练登记](REVISION_MEMORY_TRAIN_MIXED_PLAN.md)
- [M3　位置与颜色改变后](REVISION_EVAL_M3.zh-CN.md) · [M3 · Position and color changes](REVISION_EVAL_M3.en.md)
- [M3 变换与对照的验收登记](REVISION_EVAL_TRANSFORM.zh-CN.md)
- [训练空间读出器](REVISION_MEMORY_TRAIN_READER.md) · [Train the spatial readers](REVISION_MEMORY_TRAIN_READER.en.md)
- [M3 结构与增强的训练登记](REVISION_MEMORY_TRAIN_READER_PLAN.md)
- [M4　用操作结果教写入](REVISION_EVAL_M4.zh-CN.md) · [M4 · Learning from action outcomes](REVISION_EVAL_M4.en.md)
- [为什么用后来的操作成败训练记忆](REVISION_ACTION_VALUE.md)
- [M4　如何生成并使用未来操作收益](REVISION_MEMORY_TRAIN_ACTION.md) · [M4 · Fitting the action outcome teacher](REVISION_MEMORY_TRAIN_ACTION.en.md)
- [M4 操作价值预实验登记](REVISION_MEMORY_TRAIN_ACTION_PILOT.md)
- [M4　操作结果监督的训练登记](REVISION_MEMORY_TRAIN_ACTION_PLAN.md)
- [M4　覆盖与实际操作的独立对照登记](REVISION_EVAL_ACTION.zh-CN.md)
- [M5　联合变换下的独立测试](REVISION_EVAL_M5.zh-CN.md) · [M5 · Testing a combined camera and clock change](REVISION_EVAL_M5.en.md)
- [M5　增强写入和整套读写](REVISION_MEMORY_TRAIN_ROBUST.md) · [M5 · Augmenting the writer and reader](REVISION_MEMORY_TRAIN_ROBUST.en.md)
- [M5　把增强移到选帧时的训练登记](REVISION_MEMORY_TRAIN_ROBUST_PLAN.md)
- [M5　外观与采样时钟验收登记](REVISION_EVAL_ROBUST.zh-CN.md)
- [M6　独立许可检验](REVISION_EVAL_PERMIT.zh-CN.md) · [M6 · Checking release readiness](REVISION_EVAL_PERMIT.en.md)
- [M6　检查提前松手的原因并训练许可判断](REVISION_PERMIT.md) · [M6 · Diagnosing premature release](REVISION_PERMIT.en.md)
- [M6　为什么要单独检验松手时机](REVISION_PERMIT_DESIGN.md)
- [M6　单图与双图许可训练登记](REVISION_PERMIT_REGISTER.zh-CN.md)
- [M6　迟放、禁用和停止检查登记](REVISION_EVAL_PERMIT_PLAN.zh-CN.md)
- [M6　训练时平滑最大值的对照登记](REVISION_PERMIT_SMOOTH_REGISTER.zh-CN.md)
- [M6　训练聚合对照的独立登记](REVISION_EVAL_PERMIT_SMOOTH_PLAN.zh-CN.md)
- [L1　等待的得失](REVISION_LANGUAGE.md) · [L1 · Waiting for a language result](REVISION_LANGUAGE.en.md)
- [L1 独立计时验收与重放](REVISION_EVAL_LANGUAGE.zh-CN.md) · [L1 · Independent timing and replay checks](REVISION_EVAL_LANGUAGE.en.md)
- [L1 中文异步计时登记](REVISION_LANGUAGE_REGISTER.zh-CN.md)
- [L2　如何处理连续三次改口](REVISION_LANGUAGE_BURST.md) · [L2 · Handling three successive requests](REVISION_LANGUAGE_BURST.en.md)
- [L2 连续改口实验登记](REVISION_LANGUAGE_BURST_REGISTER.zh-CN.md)
- [L3　语义未决时的动作](REVISION_LANGUAGE_FAST.md) · [L3 · Motion while meaning is unresolved](REVISION_LANGUAGE_FAST.en.md)
- [L3　方向建议和误动的独立判分](REVISION_EVAL_LANGUAGE_FAST.zh-CN.md) · [L3 · Scoring suggestions and unintended moves](REVISION_EVAL_LANGUAGE_FAST.en.md)
- [L3 快速语言实验登记](REVISION_LANGUAGE_FAST_REGISTER.zh-CN.md)
- [T1　只改变播放时钟的配对设计](REVISION_TIME_DESIGN.md)
- [T1　训练时间选择器并实测语义服务](REVISION_TIME.md) · [T1 · Training and timing the selector](REVISION_TIME.en.md)
- [T1　时间选择器和计时登记](REVISION_TIME_GATE_REGISTER.zh-CN.md)
- [T1　只校准一个固定偏移的追加诊断](REVISION_TIME_OFFSET.md)
- [T1　时间指代和实际放置](REVISION_EVAL_T1.zh-CN.md) · [T1 · Time references and placements](REVISION_EVAL_T1.en.md)
- [T1　双时钟实验的独立登记](REVISION_EVAL_CLOCK.zh-CN.md)
- [T1　计时前的浮点核对](REVISION_EVAL_CLOCK_NUMERIC.zh-CN.md)
- [T1　原题保护与背景文字核对](REVISION_EVAL_CLOCK_TRANSPORT.zh-CN.md)
- [T1b　收件时刻真的重要吗](REVISION_EVAL_T1B.zh-CN.md) · [T1b · Does the time of receipt matter?](REVISION_EVAL_T1B.en.md)
- [T1b　固定画面和三钟两格检查](REVISION_EVAL_CLOCK_B.zh-CN.md)
- [T2　清晰画面和事件起点分开保存](REVISION_EVAL_T2.zh-CN.md) · [T2 · An onset time separate from the retained frame](REVISION_EVAL_T2.en.md)
- [T2　同一事件最早观测时刻的在线继承](REVISION_ONSET_REGISTER.zh-CN.md)
- [T2　同等存储下首次时标的独立登记](REVISION_EVAL_ONSET.zh-CN.md)
- [T3　计入等待时间和在途命令后，还能放对吗](REVISION_EVAL_T3.zh-CN.md) · [T3 · Replaying past decisions under the same delay](REVISION_EVAL_T3.en.md)
- [T3　首次时标能否改善交付的复核登记](REVISION_EVAL_CLOCK_ACTION.zh-CN.md)
- [V-Mem　未来提问未知时保留哪些图块](REVISION_MEMORY_TRAIN_VMEM.md) · [V-Mem · Retaining patches before a query](REVISION_MEMORY_TRAIN_VMEM.en.md)
- [公开训练录屏上的分组、预算与指标登记](REVISION_MEMORY_TRAIN_VMEM_PLAN.md)

</details>

<details>
<summary><strong>桌面数据、训练与终测 · Desktop data and policies</strong> (9)</summary>

- [AgentNet 动作分类明细 · Action classification by seed](DESKTOP_CLASSES.md)
- [Ubuntu V2 完整轨迹](DESKTOP_CONTINUITY.md) · [Ubuntu V2 complete trajectories](DESKTOP_CONTINUITY.en.md)
- [桌面动作与录屏工作集](DESKTOP_DATA.md)
- [公开桌面数据独立评测](DESKTOP_EVAL.md)
- [真实桌面单步策略与录屏变化预测](DESKTOP_POLICY.md)
- [桌面单步模型的开发集诊断](DESKTOP_POLICY_DEV.md)
- [离线重建桌面工作集 · Rebuild the desktop study offline](DESKTOP_REPRODUCTION.md)
- [桌面策略 V1 独立评测](DESKTOP_RESULTS.md) · [Desktop policy V1 independent evaluation](DESKTOP_RESULTS.en.md)
- [桌面策略扩容的开发集结果](DESKTOP_SCALE_RESULTS.md) · [Scaling a desktop policy on two development sets](DESKTOP_SCALE_RESULTS.en.md)

</details>

<details>
<summary><strong>连续指令与计时 · Streaming and time</strong> (3)</summary>

- [持续屏幕操作的下一轮实验](STREAMING_RESEARCH_AGENDA.md) · [Next experiments for continuous control](STREAMING_RESEARCH_AGENDA.en.md)
- [Stream Clock V2 · 中文时长指令与动作驱动的持续计时](STREAM_CLOCK.md)
- [Stream Policy V1 · 合成桌面中的中文增量指令与持续视觉策略](STREAM_POLICY.md)

</details>

<details>
<summary><strong>视觉记忆、定位与换位 · Visual memory and localization</strong> (16)</summary>

- [Flow · 首帧目标记忆何时有用？](FLOW_AFFORDANCE.md) · [Flow · Can the first screen tell us which buttons still work?](FLOW_AFFORDANCE.en.md)
- [Flow · 画面较旧时要求第二次确认，值得吗？](FLOW_AGE_CONFIRM.md) · [Flow · Should older evidence require confirmation?](FLOW_AGE_CONFIRM.en.md)
- [Flow · 屏幕另一半为什么会改变判断](FLOW_GAIN.md) · [Flow · Why the other half of the screen changes a prediction](FLOW_GAIN.en.md)
- [Flow · 错配的像素能否给出看似可靠的光照增益](FLOW_GAIN_CONTROLS.md) · [Flow · Can misaligned pixels pass a contrast gain check?](FLOW_GAIN_CONTROLS.en.md)
- [Flow gain controls · protocol fixed before generating the observations](FLOW_GAIN_CONTROLS_PROTOCOL.md)
- [Flow · 画面换色后如何复核目标状态](FLOW_MASK.md) · [Flow · Checking target state after a background colour change](FLOW_MASK.en.md)
- [Flow · Visual evidence between changes in shape](FLOW_MASK_PROTOCOL.md)
- [Flow · 能否在等待下一帧时先算好动作？](FLOW_PRECOMPUTE.md) · [Flow · Can the policy prepare an action while it waits for video?](FLOW_PRECOMPUTE.en.md)
- [Flow · 拒绝点击之后，何时值得多算一次？](FLOW_REACQUIRE.md) · [Flow · When does another correction pay off?](FLOW_REACQUIRE.en.md)
- [Flow · 亮度变化与视频中断后如何重新确认目标？](FLOW_RECONFIRM.md) · [Flow · When can a resumed task act again?](FLOW_RECONFIRM.en.md)
- [Flow · 恢复后再看一次，能否及时行动？](FLOW_RENEW.md) · [Flow · Can one more observation rescue a resumed action?](FLOW_RENEW.en.md)
- [Flow · 采样间距能否帮助预测目标消失](FLOW_RENEWAL.md) · [Flow · Does sampling cadence help predict disappearance?](FLOW_RENEWAL.en.md)
- [Flow · 找到目标后，坐标还能用多久？](FLOW_RETRIEVAL.md) · [Flow · How long does a retrieved location remain valid?](FLOW_RETRIEVAL.en.md)
- [Flow · 看得见指针，能否点准目标？](FLOW_SERVO.md) · [Flow · Does a visible pointer improve clicks?](FLOW_SERVO.en.md)
- [Flow · 用 42,504 字节保存四个目标的视觉记忆](FLOW_SPARSE_ANCHOR.md) · [Flow · Four visual references in 42,504 bytes](FLOW_SPARSE_ANCHOR.en.md)
- [Flow · 何时可以复用上一帧的定位](FLOW_TILES.md) · [Flow · Reusing tile detections across frames](FLOW_TILES.en.md)

</details>

<details>
<summary><strong>动作时机、撤回与预算 · Dispatch and compute budgets</strong> (33)</summary>

- [Flow · 视频输入与时间感知](FLOW.md) · [Flow · How quickly can the Reader see a window change?](FLOW.en.md)
- [Flow · 目标消失后，记忆与一次重试有多少帮助](FLOW_ABSENCE.md) · [Flow · Memory and one retry after a target disappears](FLOW_ABSENCE.en.md)
- [Flow · 画面没变，循环模型可以少算多少？](FLOW_ACTIVATION.md) · [Flow · How often can the fast recurrent layer sleep?](FLOW_ACTIVATION.en.md)
- [Flow · 新画面上的局部识别复用](FLOW_BANDS.md) · [Flow · Reusing parts of recognition on a fresh frame](FLOW_BANDS.en.md)
- [Flow · Can a fast visual check safely reuse parts of earlier recognition?](FLOW_BANDS_PROTOCOL.md)
- [Flow · 移动目标的配对亮度校正](FLOW_BAND_GRID.md) · [Flow · Paired illumination correction for moving targets](FLOW_BAND_GRID.en.md)
- [Flow · 策略跟得上视频帧吗？](FLOW_BUDGET.md) · [Flow · Can the policy keep up with incoming frames?](FLOW_BUDGET.en.md)
- [Flow · 点击提议发出后，还能否撤销？](FLOW_CANCEL.md) · [Flow · Can we cancel a proposed click in time?](FLOW_CANCEL.en.md)
- [Flow · 丢帧和排队时，哪一个时钟最接近画面变化](FLOW_CLOCK.md) · [Flow · Which clock tracks elapsed time when samples are skipped or queued?](FLOW_CLOCK.en.md)
- [Flow · 第二路画面能否在派发前拦下错误](FLOW_CONTINUOUS_MONITOR.md) · [Flow · Can a second observation stream prevent dispatch errors?](FLOW_CONTINUOUS_MONITOR.en.md)
- [Flow · 任务恢复后，何时唤醒循环策略？](FLOW_DEADLINES.md) · [Flow · Can a resumed task act before its next command?](FLOW_DEADLINES.en.md)
- [Flow · 恢复任务时，刚送达的画面还有用吗？](FLOW_DELIVERY.md) · [Flow · Can a resumed task trust a delayed frame?](FLOW_DELIVERY.en.md)
- [Flow · 派发前修改坐标，还是缩短等待？](FLOW_DISPATCH.md) · [Flow · Should a pending action change position or leave the queue sooner?](FLOW_DISPATCH.en.md)
- [Flow · Does revising an action in flight beat shortening its queue?](FLOW_DISPATCH_PROTOCOL.md)
- [Flow · 提议和派发之间，目标何时消失](FLOW_DISPATCH_WINDOW.md) · [Flow · When does a target disappear between proposal and dispatch?](FLOW_DISPATCH_WINDOW.en.md)
- [Flow · 恢复任务前，模型能判断按钮是否可用吗？](FLOW_EVIDENCE.md) · [Flow · When should a resumed task wait?](FLOW_EVIDENCE.en.md)
- [Flow · 在看漏之前请求下一帧](FLOW_GAP_CLOCK.md)
- [Flow · 恢复任务后的首次提议与派发前否决](FLOW_INSTANT_VETO.md) · [Flow · Can a dispatch-time veto protect an instant read?](FLOW_INSTANT_VETO.en.md)
- [Flow · Independent return and veto replication](FLOW_INSTANT_VETO_PROTOCOL.md)
- [Flow · 快速观察与慢速记忆](FLOW_MULTIRATE.md)
- [Flow · 单速与纯事件调度的同预算专训对照](FLOW_MULTIRATE_CONTROL.md)
- [Flow · 在派发前和派发后纠正操作](FLOW_PREDISPATCH.md) · [Flow · Correcting actions before and after dispatch](FLOW_PREDISPATCH.en.md)
- [Flow · 目标移动后，位置和可用状态能否同时恢复](FLOW_PROBE_MOTION.md) · [Flow · Recovering location and availability after motion](FLOW_PROBE_MOTION.en.md)
- [Flow · 确认消息晚到时会发生什么](FLOW_PROBE_TIMING.md) · [Flow · Late replies to on-demand checks](FLOW_PROBE_TIMING.en.md)
- [Flow · 多次改口后如何恢复主任务](FLOW_RESUME.md) · [Flow · Restoring a task after repeated revisions](FLOW_RESUME.en.md)
- [Flow · 画面更新后，要撤回排队中的动作吗？](FLOW_REVISIONS.md) · [Flow · Should a pending action be withdrawn when the picture changes?](FLOW_REVISIONS.en.md)
- [Flow · 消失概率预测能否改善中断恢复](FLOW_RISK_ROUTE.md) · [Flow · Can disappearance forecasts improve resumption?](FLOW_RISK_ROUTE.en.md)
- [Flow · 恢复任务后，旧画面能替现在的目标作证吗？](FLOW_SOURCE.md) · [Flow · Can an earlier view confirm the target after an interruption?](FLOW_SOURCE.en.md)
- [Reusing a slow visual observation after interrupting a task](FLOW_SOURCE_PROTOCOL.md)
- [Flow · 恢复时看见状态条，能否少出错并保住时限？](FLOW_STATUS.md) · [Flow · Does an immediate status read help after interruption?](FLOW_STATUS.en.md)
- [Flow · Returning to a cached target with a visible status check](FLOW_STATUS_PROTOCOL.md)
- [Flow · 在派发前按需确认目标](FLOW_TARGET_PROBE.md) · [Flow · Checking a target on demand before dispatch](FLOW_TARGET_PROBE.en.md)
- [Flow · 看见多久才行动](FLOW_TIME.md) · [Flow · Learning when to act](FLOW_TIME.en.md)

</details>

<details>
<summary><strong>记忆与回执 · Memory and receipts</strong> (7)</summary>

- [Recall · 暂停期间，什么信息值得写入记忆](RECALL.md) · [Recall · When should a screen observation change memory?](RECALL.en.md)
- [Recall · 用新名称绑定和更新多个窗口](RECALL_ALIASES.md) · [Recall · Binding multiple windows to new names](RECALL_ALIASES.en.md)
- [并行研究复核 · 2026-12-26](RECALL_AUDIT.md) · [Parallel research review · 2026-12-26](RECALL_AUDIT.en.md)
- [Recall · 连续改写工作窗口时，能否记住备用窗口](RECALL_DENSE.md) · [Recall · Replacing the work bookmark while retaining the backup](RECALL_DENSE.en.md)
- [Recall · 何时允许保存结果改写记忆](RECALL_RECEIPTS.md) · [Recall · When should a save update memory?](RECALL_RECEIPTS.en.md)
- [Optional live receipt publication contract](recall/PUBLICATION_CONTRACT.md)
- [Bounded receipt staging (opt-in CPU experiment)](recall/RECEIPT_STAGING.md)

</details>

<details>
<summary><strong>在线感知与短暂变化 · Online perception</strong> (22)</summary>

- [在线记忆：在保存回执处核验视觉发布](ONLINE_PUBLICATION.md) · [Online memory: checking visual publication at save receipt consumption](ONLINE_PUBLICATION.en.md)
- [在线记忆：显式验证视觉发布的配对方案](ONLINE_PUBLICATION_PROTOCOL.md) · [Online memory: paired check of explicit visual publication at consumption](ONLINE_PUBLICATION_PROTOCOL.en.md)
- [在线记忆：只在 Reader 前向时限制工作线程](ONLINE_READER.md) · [Online memory: restricting the worker during Reader inference](ONLINE_READER.en.md)
- [在线记忆：Reader 工作线程调度对照方案](ONLINE_READER_PROTOCOL.md) · [Online memory: Reader thread scheduling protocol](ONLINE_READER_PROTOCOL.en.md)
- [持续读屏下的在线记忆提交](ONLINE_RECALL.md) · [Committing live memory during continuous visual observation](ONLINE_RECALL.en.md)
- [Pulse · 坐标变化够不够新](PULSE_CHANGE.md) · [Pulse · Does a location change establish freshness?](PULSE_CHANGE.en.md)
- [Can a changed position identify a fresh observation?](PULSE_CHANGE_PROTOCOL.md)
- [瞬变画面：下游能否及时拿到正确位置？](PULSE_CONSUMPTION.md) · [Transient icons: can a consumer get the right location in time?](PULSE_CONSUMPTION.en.md)
- [瞬变画面：从发布到实际定位的预注册](PULSE_CONSUMPTION_PROTOCOL.md) · [Transient frames: preregistering publication through live localization](PULSE_CONSUMPTION_PROTOCOL.en.md)
- [瞬变定位：Windows 监督失败与一次复验](PULSE_CONSUMPTION_RETRY.md) · [Transient localization: Windows supervision failure and one replication](PULSE_CONSUMPTION_RETRY.en.md)
- [图标短暂换位时，视觉预测何时可用？](PULSE_PUBLICATION.md) · [When does vision publish a brief icon swap?](PULSE_PUBLICATION.en.md)
- [短暂图标变化：被动发布的实测方案](PULSE_PUBLICATION_PROTOCOL.md) · [Brief icon changes: passive publication study](PULSE_PUBLICATION_PROTOCOL.en.md)
- [瞬变定位：有限重新编码的收益与代价](PULSE_REENCODE.md) · [Transient localization: benefits and costs of bounded re-encoding](PULSE_REENCODE.en.md)
- [瞬变定位：有限重新编码预注册](PULSE_REENCODE_PROTOCOL.md) · [Transient localization: preregistering bounded re-encoding](PULSE_REENCODE_PROTOCOL.en.md)
- [两次读出相同坐标，能排除旧画面吗？](PULSE_SOURCE_PAIRS.md) · [Can two matching locations rule out stale frames?](PULSE_SOURCE_PAIRS.en.md)
- [连续两次独立来源确认的回放约定](PULSE_SOURCE_PAIRS_PROTOCOL.md)
- [rpage01–24 · Reader 加快后，为什么首派发只快了 0.216 ms？](READER_PAGE.md) · [rpage01–24 · Why did a faster Reader save only 0.216 ms at first dispatch?](READER_PAGE.en.md)
- [rpage01–24 · CPU Reader 分块在持续感知中的页面对照方案](READER_PAGE_PROTOCOL.md) · [rpage01–24 · CPU Reader partitions during continuous perception on the page](READER_PAGE_PROTOCOL.en.md)
- [rstripe01 · 在同一张图上并行运行 CPU Reader](READER_STRIPES.md) · [rstripe01 · Parallel CPU Reader inference on one image](READER_STRIPES.en.md)
- [rstripe01 · 原 CPU Reader 横向分块对照](READER_STRIPES_PROTOCOL.md) · [rstripe01 · Width partitioning for the original CPU Reader](READER_STRIPES_PROTOCOL.en.md)
- [Source-edge work accounting (CPU shadow)](SOURCE_EDGE.md)
- [Source-edge proposal handling: frozen CPU shadow protocol](SOURCE_EDGE_PROTOCOL.md)

</details>

<details>
<summary><strong>采集、可见性与归因 · Capture and attribution</strong> (29)</summary>

- [snap02 准入超时与 snap03 方案](CAPTURE_ADMISSION.md) · [snap02 admission timeout and snap03 protocol](CAPTURE_ADMISSION.en.md)
- [Relay · 上一张图有人在等，下一张能暂停吗？](CAPTURE_DEMAND.md) · [Relay · A read is waiting for the last frame. Can the next capture wait?](CAPTURE_DEMAND.en.md)
- [Relay · 核对截图等待的证据](CAPTURE_DEMAND_EVIDENCE.md) · [Relay · Checking the evidence on capture timing](CAPTURE_DEMAND_EVIDENCE.en.md)
- [Relay · 下一张图开始时，有人在等上一张吗？](CAPTURE_DEMAND_PROTOCOL.md) · [Relay · When the next capture starts, is anyone waiting for the last one?](CAPTURE_DEMAND_PROTOCOL.en.md)
- [截图等待 · Capture demand · `capture-demand01`](CAPTURE_DEMAND_TABLES.md)
- [第一条提议之后，还来得及重新截图吗？](CAPTURE_HISTORY.md) · [Is there time for a new screenshot after the first proposal?](CAPTURE_HISTORY.en.md)
- [snap01 · 自有无头页面的分段计时方案](CAPTURE_PROBE_PLAN.md) · [snap01 · Timing the owned headless page](CAPTURE_PROBE_PLAN.en.md)
- [snap01 入口失败与 snap02 新方案](CAPTURE_PROBE_RETRY.md) · [snap01 entry failure and a separate snap02 plan](CAPTURE_PROBE_RETRY.en.md)
- [snap04 · 串行截图的等待与返回](CAPTURE_STAGES.md) · [snap04 · Waiting for and receiving serial screenshots](CAPTURE_STAGES.en.md)
- [snap04 · 串行截图分段计时与预约前筛查](CAPTURE_STAGES_PROTOCOL.md) · [snap04 · Serial capture timing and screening before a reservation](CAPTURE_STAGES_PROTOCOL.en.md)
- [snap04 · 如何复算一张图的等待、采集与像素判分](CAPTURE_STAGE_EVIDENCE.md) · [snap04 · Reconstructing the wait, capture and pixel verdict](CAPTURE_STAGE_EVIDENCE.en.md)
- [snap03：冷准入未通过](CAPTURE_TIMEOUT.md) · [snap03: cold admission timed out](CAPTURE_TIMEOUT.en.md)
- [首派发之后：打开何时得到验证？](CAPTURE_VERIFICATION.md) · [After the first dispatch: when is the open verified?](CAPTURE_VERIFICATION.en.md)
- [Relay · 编码入口能识别哪些缓存拒读？](CHECK_ROUTING.md) · [Relay · Which cache rejections are visible at encoder entry?](CHECK_ROUTING.en.md)
- [Relay · 动作检查的逐帧证据与回放](CHECK_ROUTING_EVIDENCE.md) · [Relay · Frame-level evidence and replay for action checks](CHECK_ROUTING_EVIDENCE.en.md)
- [Relay · 动作核验帧的归属与时钟](CHECK_ROUTING_METHOD.md) · [Relay · Attribution and clocks for action checks](CHECK_ROUTING_METHOD.en.md)
- [Relay · 能在编码入口识别等待中的动作检查吗？](CHECK_ROUTING_PROTOCOL.md) · [Relay · Can we recognize a waiting action check at encoder entry?](CHECK_ROUTING_PROTOCOL.en.md)
- [动作核验帧 · Action checks · `route01`](CHECK_ROUTING_TABLES.md)
- [effect01 · 验证图出现了，能证明这次点击吗？](EFFECT_BOUNDARY.md) · [effect01 · Can the verification image establish which click occurred?](EFFECT_BOUNDARY.en.md)
- [effect01 · 如何复核一次视觉验证](EFFECT_BOUNDARY_EVIDENCE.md) · [effect01 · How to audit a visual check](EFFECT_BOUNDARY_EVIDENCE.en.md)
- [effect01 · 派发期间的截图能提供什么验证证据？](EFFECT_BOUNDARY_PROTOCOL.md) · [effect01 · What can captures during dispatch tell us about verification?](EFFECT_BOUNDARY_PROTOCOL.en.md)
- [Relay · 每次会话交接要等多久？](SESSION_WAIT.md) · [Relay · How long does each session handoff take?](SESSION_WAIT.en.md)
- [visit01 · 如何核对每一次访问？](VISIT_EVIDENCE.md) · [visit01 · How to check each visit](VISIT_EVIDENCE.en.md)
- [visit01 · 运行与核验条件](VISIT_EXECUTION.md) · [visit01 · Execution and verification](VISIT_EXECUTION.en.md)
- [Relay · 两次点击都送达了，究竟访问了几次？](VISIT_IDENTITY.md) · [Relay · Both clicks arrived. How many visits occurred?](VISIT_IDENTITY.en.md)
- [visit01 · 截至这次请求，哪些访问能确定？](VISIT_PREFIX.md) · [visit01 · Which visits can we identify by the end of the current request?](VISIT_PREFIX.en.md)
- [visit01 · 两次打开，同样的画面能对应不同的访问记录吗？](VISIT_PROTOCOL.md) · [visit01 · Can the same images accompany different visits across two opens?](VISIT_PROTOCOL.en.md)
- [为什么两次点击的先后可能无法从画面恢复？](VISIT_SEMANTICS.md) · [Why can the order of two visits be impossible to recover from images?](VISIT_SEMANTICS.en.md)
- [visit01 · 核对表 / Evidence tables](VISIT_TABLES.md)

</details>

<details>
<summary><strong>因果控制与并发 · Causal controls and concurrency</strong> (21)</summary>

- [Reader / Qwen: do not turn event elapsed time into kernel overlap](DEVICE_OVERLAP_AUDIT.md)
- [第十五阶段 · Duplex 分支审查与复现](DUPLEX.md) · [Stage 15 · Duplex review and reproduction](DUPLEX.en.md)
- [Causal dispatch evidence · Stage A virtual controls](DUPLEX_CAUSAL_DISPATCH_CONTROLS.md)
- [Frozen protocol · Causal dispatch and effect evidence (stage A)](DUPLEX_CAUSAL_DISPATCH_PROTOCOL.md)
- [C1 implementation candidate — **browser not launched**](DUPLEX_CAUSAL_HEADLESS_CANDIDATE.md)
- [Stage C1 frozen qualification: actual isolated headless DOM event adapter](DUPLEX_CAUSAL_HEADLESS_PROTOCOL.md)
- [C1 actual qualification — isolated headless browser, 16 fixed controls](DUPLEX_CAUSAL_HEADLESS_RESULT.md)
- [Stage B · Actual coroutine boundaries, virtual action/effect oracle](DUPLEX_CAUSAL_LIVE_ADAPTER_CONTROLS.md)
- [Frozen Stage B: actual coroutine edges, virtual input oracle](DUPLEX_CAUSAL_LIVE_ADAPTER_PROTOCOL.md)
- [Anonymous pulse exchange adapter (offline)](DUPLEX_PULSE_EXCHANGE.md)
- [Transient visual exposure audit (GPT6.2 Astra / 5)](DUPLEX_TRANSIENT_WINDOW_AUDIT.md)
- [Nsight Systems SQLite: CPU-only Reader / Qwen overlap bridge](NSYS_OVERLAP.md)
- [Independent synthetic controls for graph replay identity](NSYS_REPLAY_CONTROLS.md)
- [Reader 与 Qwen 的实测设备时间线](OVERLAP.md) · [Reader and Qwen on the same device timeline](OVERLAP.en.md)
- [Reader 与 Qwen 的设备重叠：窄窗口方案](OVERLAP_PROTOCOL.md) · [Reader and Qwen device overlap: short capture protocol](OVERLAP_PROTOCOL.en.md)
- [Duplex 视觉调度 · Relay 配对实验](PAIRED.md) · [Duplex visual scheduling · paired Relay trials](PAIRED.en.md)
- [Optional transient publication receipt (CPU-verified producer hook)](PAIRED_PUBLICATION_AUDIT.md)
- [Published paired bridge: ROI route and terminal/Reader drainage](paired_terminal_roi.md)
- [Relay: capture waits versus physical Reader drain](relay_eyes_shutdown.md)
- [Relay: capture failure while the Reader is in flight](relay_upstream_liveness.md)
- [Shutdown races: paced Reader launch and cancelled capture cleanup](shutdown_races.md)

</details>

<details>
<summary><strong>规划与语义校验 · Planning and semantic checks</strong> (25)</summary>

- [中文导航：冻结模型的四个入口](NAVIGATION.md) · [Chinese navigation: four routes through the frozen model](NAVIGATION.en.md)
- [历史中文导航样本：冻结的语言评估方案](NAVIGATION_PROTOCOL.md) · [Frozen language protocol for historical Chinese navigation requests](NAVIGATION_PROTOCOL.en.md)
- [Exact navigation ledger: CPU contract experiment](duplex_exact_navigation_contract.md)
- [Synthetic CPU navigation verifier prototype: frozen data and evaluation protocol](duplex_learned_verifier_protocol.md)
- [Learned navigation verifier: synthetic CPU calibration failure](duplex_learned_verifier_result.md)
- [Listwise/null developer implementation freeze (before training)](duplex_listwise_verifier_dev_method.md)
- [Independently authored listwise/null verifier: development null collapse](duplex_listwise_verifier_developer_result.md)
- [Same-source listwise + null navigation verifier: preregistration (no training yet)](duplex_listwise_verifier_preregistration.md)
- [Pilot schema amendment before any model scoring — group repeat](duplex_mdeberta_nli_group_repeat_amendment.md)
- [Independent mDeBERTa task feasibility pilot: negative result](duplex_mdeberta_nli_pilot_independent_result.md)
- [Frozen independent 48-source feasibility contract — pretrained mDeBERTa](duplex_mdeberta_nli_pilot_protocol.md)
- [Pre-registered second independent NLI checkpoint feasibility gate](duplex_mdeberta_nli_preflight_protocol.md)
- [Second independent pretrained NLI checkpoint — preflight passed, no pilot](duplex_mdeberta_nli_preflight_result.md)
- [Spent independent navigation blind pilot: negative coverage result](duplex_navigation_blind64_report.md)
- [Contextual navigation contract: main-derived compatibility experiment](duplex_navigation_context.md)
- [Navigation proposal audit: falsifiable shadow route](duplex_navigation_proposal_audit.md)
- [Spent proposal-only independent pilot 2: source admission improved, semantic coverage failed](duplex_navigation_proposal_blind48_report.md)
- [Conservative navigation revisions: frozen CPU split and model-free control](duplex_navigation_revision.md)
- [Independent pretrained MiniLM navigation verifier — preflight rejected](duplex_pretrained_minilm_preflight_negative.md)
- [Route-consistent priority ROI scheduling (CPU fixture)](duplex_roi_route_threshold.md)
- [Shadow transaction AST compiler — CPU structural gate passed](duplex_transaction_ast_cpu_result.md)
- [Independent history invariant review and narrow structural hardening](duplex_transaction_ast_history_review.md)
- [Nested Repeat order: bounded, independent shadow history review](duplex_transaction_ast_nested_order_review.md)
- [Bounded older-origin interval and minimum-repeat expansion review](duplex_transaction_ast_origin_expansion_review.md)
- [Shadow compositional transaction AST — preregistered CPU compiler](duplex_transaction_ast_protocol.md)

</details>

<details>
<summary><strong>基础架构与各阶段原型 · Architecture and prototypes</strong> (17)</summary>

- [能否训练一个持续观察、接收纠正、推理和操作的桌面模型？](ARCHITECTURE.md) · [Can We Train a Desktop Model That Continuously Observes, Takes Corrections, Reasons, and Acts?](ARCHITECTURE.en.md)
- [第十三阶段 · 语言条件视觉定位与可学习记忆更新](ATLAS.md) · [Stage 13: Language-Conditioned Visual Grounding and Learnable Memory Updates](ATLAS.en.md)
- [Atlas 后续五次提交审查](ATLAS_REVIEW.md)
- [云端研究复核 · 哪些结果可以用于主线](CLOUD_REVIEW.md) · [Cloud review · What can be used on main](CLOUD_REVIEW.en.md)
- [第十一阶段 · 全屏视觉注意力、动态对象记忆和可抢占操作](CONTINUUM.md) · [Stage 11 · Full-Screen Visual Attention, Dynamic Object Memory, and Preemptible Execution](CONTINUUM.en.md)
- [第七阶段 · 云港虚拟桌面](DESKTOP.md) · [Stage 7 · Cloud Harbor Virtual Desktop](DESKTOP.en.md)
- [冻结 Qwen 的 CUDA Graph 解码与浏览器实测](FASTDECODE.md) · [CUDA Graph decoding with frozen Qwen and browser evaluation](FASTDECODE.en.md)
- [第九阶段 · 随机布局下的视觉定位与中文改派](GROUNDING.md) · [Stage 9 · Visual Grounding Under Randomized Layouts and Chinese Rerouting](GROUNDING.en.md)
- [第十阶段 · 从桌面画面到单步动作](MOTOR.md) · [Stage 10 · From Desktop Frames to Single-Step Actions](MOTOR.en.md)
- [第八阶段 · 云港桌面的视觉循环策略](PILOT.md) · [Stage 8 · Recurrent Visual Policy for the Cloud Harbor Desktop](PILOT.en.md)
- [第三阶段 · 仅凭连续画面探索和修订计划](PIXELS.md) · [Stage 3 · Exploring and Revising Plans from Continuous Frames Alone](PIXELS.en.md)
- [第六阶段 · 动作预测与画面纠错](PREDICTIVE.md) · [Stage 6 · Action Prediction and Frame-Based Error Recovery](PREDICTIVE.en.md)
- [第四阶段 · 屏幕记忆与循环规划](RECURRENT.md) · [Stage 4 · Screen Memory and Recurrent Planning](RECURRENT.en.md)
- [第十四阶段 · Relay 持续感知与操作验证](RELAY.md) · [Stage 14 · Relay](RELAY.en.md)
- [跨时间步持续推理与执行中修订计划](ROUTES.md) · [Continuous Cross-Step Reasoning and Mid-Execution Plan Revision](ROUTES.en.md)
- [第五阶段 · 流式中文指令与执行中改口](STREAMING.md) · [Stage 5 · Streaming Chinese Instructions and Mid-Execution Switching](STREAMING.en.md)
- [第十二阶段 · 异步桌面采集、对象发现和持续记忆](STUDIO.md) · [Stage 12: Asynchronous Desktop Capture, Object Discovery, and Persistent Memory](STUDIO.en.md)

</details>

[公开数据复现工具 / Data tools](../tools/desktop_reproduction/README.md) · [完整指南 / Reproduction](../docs/REPRODUCE.md) · [来源 / Sources](../SOURCES.md)
