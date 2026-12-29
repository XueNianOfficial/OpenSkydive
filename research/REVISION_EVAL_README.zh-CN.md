# 如何核对已保存的分数

本项目的测试场景和中文语句均由项目成员构造，未采集个人桌面、麦克风或聊天记录。它检验同一段历史是否能支持后来不同要求，以及屏幕或语言变化后的真实控制结果。四个实验互相补充，同一批底图上的换要求、换模型、换外观不增加独立样本。

| 项目 | 问题 | 最小独立单位 | 进一步阅读 |
| --- | --- | --- | --- |
| M1 | 同样两幅历史图，哪些写入方法能让所有未来要求成立 | 同一底层场景及它的全部历史、交换和种子 | [环境](REVISION_PROTOCOL.zh-CN.md) · [封存判据](REVISION_PROTOCOL_EVAL.zh-CN.md) |
| L1 | 中文改口尚未辨明时，继续发旧命令与暂停新输入有何差异 | 同一句独立口语输入及其八条分支 | [异步测量](REVISION_LANGUAGE_REGISTER.zh-CN.md) |
| M2 | 一段提示连续保持几帧时，能否区分两次同侧事件 | 同一个场景的四种历史 | [混合时长](REVISION_EVAL_MIXED.zh-CN.md) |
| M3 | 换位置、换颜色后，读出和行动分别损失了多少 | 同一场景的全部外观、历史、模型及交换 | [相机变化](REVISION_EVAL_TRANSFORM.zh-CN.md) |

## 只复算公开的计数

在工作树根目录运行。下列入口仅依赖 Python 标准库和随附的小表。它们核验文件摘要、分母、整组结果和关键分项，作用是把汇总追溯至逐场景或逐句结果。没有模型和原始轨迹时，无法借此独立验证推理输出和屏幕来源。

~~~text
python -m openskydive.revision_memory.report_revision verify --out research/revision_evidence/m1
python -m openskydive.revision_memory.report_revision verify-mixed --out research/revision_evidence/m2
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
python -m openskydive.revision_memory.report_revision verify-transform --out research/revision_evidence/m3
~~~

M1 的 masks.csv.gz 每行存一组 16 个试验。位号 4h+q 从最低位数，h 依次是左左、左右、右左、右右，q 依次为第一次、第二次、保持、取消。won 的一个置位表示对应分支通过。每四位都是 1 表示同历史四种要求全部成立，整数 65535 表示一整组 16 条都对。wrong、early、late 分别编码错放、早签发和迟到终结。stop_ups 与 stop_extras 是总命令数，前者已经包含在后者里，不能相加。

M2 的 events.csv.gz 按场景收纳 4 条历史。first 和 second 各用 4 位表示预测为右的历史编号集合。两个真实方向的掩码恒为 12 和 10。covered 记录两次提示是否各自留到至少一幅，duplicate 记录两个槽是否都来自同一次。某一位读对的含义与真实覆盖分开。只有接入闭环的主方法才有 won0、won1，对应不换位、换位的 16 项。

L1 的 messages.csv 以 rank 配对同一次试验的两种派发规则，记录相对计算时间，保持与停止不能互换。12 条歧义输入只报告输出分布。branches.csv.gz 按每个明确句、测量来源和重放规则保存 8 条结果。timed 是实测签发后复算，instant_gold 为立即得到正确类别，instant_prediction 为立即使用真实预测。same_grid 固定为前台可用耗时折算的 50 毫秒格数，same_slot 固定为该次运行实际采用模型结果的格号。前者消除现场时钟偏移，后者保留现场偏移。两者都是以已测输入为条件的离线重放。

M3 的 readouts.csv.gz 逐场景保存两个四位方向预测和覆盖掩码，当前方法名以 online 开头时共用同一在线缓存，以 privileged 开头时使用真实两个首帧。actions.csv.gz 的 success0、success1 是每种路径在两种交换条件下的 16 项结果。重新计算时，相机变化作用于历史的读出和动作以后的实时反馈，只有标记为 base 的行动路径在读出以后提供无变换的相机输入。

## 重建物理效果

本地全量记录保留选帧、读出、守护前后命令及每格生效资料。M1、M2 可使用各自登记的 check 命令独立重放签发记录。L1 需要配套语言协议锁和原始调用日志，由 score_language 分别重建已测命令和所有反事实。原始文件、模型权重和个人机器的路径不随公开压缩表发送。

命令 0 至 4 分别是等待、左移、右移、松手、取消。每格先结算到期命令，随后读屏、接收当前输入并发送一条命令。物理计分的截止格为 16。场景采用模拟 50 毫秒步长，不能据此推导软件在真实桌面每 50 毫秒完成一次操作。
