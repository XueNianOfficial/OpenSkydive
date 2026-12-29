# 如何核对已保存的分数

[研究结论](REVISION_MEMORY.md) · [English](REVISION_EVAL_README.en.md)

项目构造了隔离编辑器、中文要求和模拟轨迹。V-Mem 另用已有公开训练录屏的图像和合成查询，只提供匿名汇总。没有采集个人桌面、麦克风或聊天记录。这些实验检验同一段历史是否能支持后来不同要求，以及屏幕或语言变化后的真实控制结果。同一批底图上的换要求、换模型、换外观不增加独立样本。

| 项目 | 问题 | 最小独立单位 | 进一步阅读 |
| --- | --- | --- | --- |
| M1 | 同样两幅历史图，哪些写入方法能让所有未来要求成立 | 同一底层场景及它的全部历史、交换和种子 | [环境](REVISION_PROTOCOL.zh-CN.md) · [封存判据](REVISION_PROTOCOL_EVAL.zh-CN.md) |
| M2 | 一段提示连续保持几帧时，能否区分两次同侧事件 | 同一个场景的四种历史 | [混合时长](REVISION_EVAL_MIXED.zh-CN.md) |
| M3 | 换位置、换颜色后，读出和行动分别损失了多少 | 同一场景的全部外观、历史、模型及交换 | [相机变化](REVISION_EVAL_TRANSFORM.zh-CN.md) |
| M4 | 后续实际动作效果监督能否改善写入 | 同一场景的三种历史图像质量和所有后续 | [组合评分](REVISION_EVAL_M4.zh-CN.md) |
| M5 | 整体视觉训练增强能否修复覆盖和操作 | 同场所有相机、时钟、历史和种子 | [独立核验](REVISION_EVAL_M5.zh-CN.md) |
| M6 | 拖动中看到许可后再放手是否可靠 | 同一场景的许可灯、无关绿块、换位和中途改口 | [放行判分](REVISION_EVAL_PERMIT.zh-CN.md) |
| 提前减速 | 能否为以后修正目标预留时间 | 同一底图中所有等待策略与后续 | [执行结果](REVISION_MARGIN.md) |
| L1 | 中文改口尚未辨明时，继续发旧命令与暂停新输入有何差异 | 同一句独立文字输入及其八条分支 | [异步测量](REVISION_LANGUAGE_REGISTER.zh-CN.md) |
| L2 | 连续三次明确改口时如何处理队列 | 一个固定脚本的四种操作条件 | [队列](REVISION_LANGUAGE_BURST.md) |
| L3 | 小模型先移动时，动作和歧义风险如何变化 | 每条新语句及所有策略的八条轨迹 | [独立核验](REVISION_EVAL_LANGUAGE_FAST.zh-CN.md) |
| 命令行 | 哪条命令在何时发出并实际生效 | 同一场景的四个示例，不作总体成功率估计 | [单流运行](REVISION_LANGUAGE_CLI.md) |
| T1 | 只换历史显示时标，系统能否放到不同真目标上 | 同一场景及其唯一对应的文字要求 | [协议](REVISION_EVAL_CLOCK.zh-CN.md) |
| T1b | 固定查询参照时刻能否掩盖问题 | T1 时间组的同一场景和六种时钟组合 | [补充约定](REVISION_EVAL_CLOCK_B.zh-CN.md) |
| T2 | 更新图片时能否保留事件首次出现时刻 | 同一场景的两种相机、四种历史和六种问法 | [验收](REVISION_EVAL_T2.zh-CN.md) |
| T3 | 记对事件能否多挽回一些按时放置 | 复用 T1 的 48 个时间场景及原慢答与在途命令 | [执行复核](REVISION_EVAL_T3.zh-CN.md) |
| V-Mem | 在未知提问时刻下找回过去的图块 | 既有训练录屏按视觉近重复分组 | [训练与检索](REVISION_MEMORY_TRAIN_VMEM.md) |

## 只复算公开的计数

使用常规 Python 3.12 运行，不要用 `-O` 关闭断言。M6 可另加 `--intervals`，用 NumPy 重做配对区间。语言小表中 `language_fast_compact` 检查开发题，`score_language_fast` 检查独立计时题。V-Mem 只能从汇总复核分母与分层恒等式，不能还原图像或重复训练。

在工作树根目录运行。下列入口仅依赖 Python 标准库和随附的小表。它们核验文件摘要、分母、整组结果和关键分项，作用是把汇总追溯至逐场景或逐句结果。没有模型和原始轨迹时，无法借此独立验证推理输出和屏幕来源。

~~~text
python -m openskydive.revision_memory.report_revision verify --out research/revision_evidence/m1
python -m openskydive.revision_memory.report_revision verify-mixed --out research/revision_evidence/m2
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
python -m openskydive.revision_memory.report_revision verify-transform --out research/revision_evidence/m3
python -m openskydive.revision_memory.report_action_value verify
python -m openskydive.revision_memory.report_robust verify
python -m openskydive.revision_memory.score_language_fast verify --out research/revision_evidence/language_fast
python -m openskydive.revision_memory.clock_audit_report
python -m openskydive.revision_memory.clock_audit_interpolate verify
python -m openskydive.revision_memory.clock_audit_onset verify
python -m openskydive.revision_memory.clock_audit_action verify
python -m openskydive.revision_memory.clock_audit_action_erratum
python -m openskydive.revision_memory.permit_audit_report
python -m openskydive.revision_memory.training_report
python -m openskydive.revision_memory.margin_compact
python -m openskydive.revision_memory.language_burst_compact
python -m openskydive.revision_memory.language_fast_compact
python -m openskydive.revision_memory.language_cli_check
python -m openskydive.revision_memory.memory_video_check research/revision_evidence/vmem
~~~

M1 的 masks.csv.gz 每行存一组 16 个试验。位号 4h+q 从最低位数，h 依次是左左、左右、右左、右右，q 依次为第一次、第二次、保持、取消。won 的一个置位表示对应分支通过。每四位都是 1 表示同历史四种要求全部成立，整数 65535 表示一整组 16 条都对。wrong、early、late 分别编码错放、早签发和迟到终结。stop_ups 与 stop_extras 是总命令数，前者已经包含在后者里，不能相加。

M2 的 events.csv.gz 按场景收纳 4 条历史。first 和 second 各用 4 位表示预测为右的历史编号集合。两个真实方向的掩码恒为 12 和 10。covered 记录两次提示是否各自留到至少一幅，duplicate 记录两个槽是否都来自同一次。某一位读对的含义与真实覆盖分开。只有接入闭环的主方法才有 won0、won1，对应不换位、换位的 16 项。

L1 的 messages.csv 以 rank 配对同一次试验的两种派发规则，记录相对计算时间，保持与停止不能互换。12 条歧义输入只报告输出分布。branches.csv.gz 按每个明确句、测量来源和重放规则保存 8 条结果。timed 是实测签发后复算，instant_gold 为立即得到正确类别，instant_prediction 为立即使用真实预测。same_grid 固定为前台可用耗时折算的 50 毫秒格数，same_slot 固定为该次运行实际采用模型结果的格号。前者消除现场时钟偏移，后者保留现场偏移。两者都是以已测输入为条件的离线重放。

M3 的 readouts.csv.gz 逐场景保存两个四位方向预测和覆盖掩码，当前方法名以 online 开头时共用同一在线缓存，以 privileged 开头时使用真实两个首帧。actions.csv.gz 的 success0、success1 是每种路径在两种交换条件下的 16 项结果。重新计算时，相机变化作用于历史的读出和动作以后的实时反馈，只有标记为 base 的行动路径在读出以后提供无变换的相机输入。

M4 的 events.csv.gz 为每段 24 帧历史记录 276 个候选对的两方向预测，顺序按 i 从 0 到 22、j 从 i+1 到 23。choices.csv.gz 记录实际保留，paths.csv.gz 记录四种头输出的签发和判决。按场景、历史、离散方向和分支联结，重建每种策略的效果。M5 的 masks.csv.gz 在原始签发验收后压缩为方向、所选帧号和两个 16 位结果掩码。

L3 和 T1 用匿名 rank 按整句联结，不将同一次语义调用的换位、历史和时钟重复当作独立样本。两者的 branches.csv.gz 区分实测和真值参考。T1 的 choice.csv 不按换位重复计数，另存校准与固定时标等选指对照。T1b 的 decisions.csv 仅描述离线选择，不能当作实发动作。

T2 对固定缓存中选中的图逐个检查事件身份，分别保留图像时标与首次观测时刻。T3 复用 T1 预测和采用格，闭环重放时只改变选择依据。成对核对两套时钟，未完成和迟到都留在统计中。额外的 `clock_audit_action_erratum` 校验初次导出的数字与文本比较问题。它用原始签发和成功标记重算一个辅助计数。常规核验使用以上只读命令。

M6 从实际派发的动作重建队列，全程未许可时安全持按单列。训练平滑对照与原试验使用同一批场景。`training_report` 复核 [T1](REVISION_TIME.md) 和 [M6](REVISION_PERMIT.md) 的开发记录，包括没学会的初始化。它不读取权重运行推理。

## 重建物理效果

本地全量记录保留选帧、读出、守护前后命令及每格生效资料。M1、M2 可使用各自登记的 check 命令独立重放签发记录。L1 需要配套语言协议锁和原始调用日志，由 score_language 分别重建已测命令和所有反事实。原始文件、模型权重和个人机器的路径不随公开压缩表发送。

命令 0 至 4 分别是等待、左移、右移、松手、取消。每格先结算到期命令，随后读屏、接收当前输入并发送一条命令。物理计分的截止格为 16。场景采用模拟 50 毫秒步长，不能据此推导软件在真实桌面每 50 毫秒完成一次操作。
