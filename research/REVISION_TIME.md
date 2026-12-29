# T1　用两张缓存图回答「开口前一秒」

[English](REVISION_TIME.en.md) · [综合导读](REVISION_MEMORY.md) · [训练登记](REVISION_TIME_GATE_REGISTER.zh-CN.md) · [独立判分](REVISION_EVAL_T1.zh-CN.md)

**应让同一张图带着它实际到达的时标，并把查询锚在收到文字的时刻。** 在逐帧相同、只改中间时标的 384 对模拟拖动中，学习门有 211 对两边都执行成功。改用帧号等距插值是 0 对，误用语言模型回复时刻是 76 对。直接找最近保留图有 155 对。只看选时，按训练集校准 32 毫秒的简单规则就与学习门持平。

## 模型实际看到了什么

视觉使用冻结的 M5 `full_aug` 79501，快控为完整 731229。每条历史 24 张 RGB 都依次经过同一个在线写入器。它不知道以后会问什么，最终只能留下两张图。分叉时用这两张图及新画面读取方向。两个时标统一移到分叉时刻为零的时间轴。之后每 50 毫秒一格，控制器用当前 RGB、初始参考、已发命令和隐藏状态继续推进。

用户在第 2 或第 4 格送达一句完整中文。实际语音和识别时延不在本实验内。每句仅调用一次冻结的本机 Qwen3.5-4B。后台只获得固定背景和这一句话，做一次纯文本前向，同时保存原始首词元和 A–F 的分数。动作只依据六选一分类，分别为首闪、次闪、保持、撤销、按时间选、不确定。语义待决或需要澄清时只发等待。已经发出的旧命令仍能生效。只有按时间选才取两次提示的时间分数。

令 q 为本句收件格乘 50 再减 1,000，单位毫秒。每个保留时标减 q 再除 1,000，得到带符号的秒差。两个候选共享一个 1→16→16→1 的 SiLU 网络，末层无偏置，每个模型 320 参数。对两个分数作 softmax，再平均三组种子的概率，平局取第一槽。它看不到位置、目标颜色、卡片身份或真实开始时间。教师按真正开始发亮的首帧离 q 最近者给序号标签。

## 训练和反证

训练区 240 场，左右及右左两种历史、两种时标与两个收件格，共 1,920 行。CPU 单线程，种子 731351–731353，各独立训练 600 步 AdamW，批量 128，学习率与权重衰减均为 0.01。保留末步。开发区 32 场，学习门双钟都选对 105/128，直接最近 98/128。单种子为 98、100、105，等距时间和去掉时标均为 0。

看到开发差异后，在正式题前[另登记一次常数校准](REVISION_TIME_OFFSET.md)。复算同一训练表后，对 −250 至 250 的整数毫秒遍历，先最大化单支正确数，再按绝对值和带符号值从小到大破平。唯一最优为 q 后移 32 毫秒，训练命中 1,774/1,920，未校准 1,720。正式选择层双钟均正确 167/192，学习门 166/192。校准没有进实发四臂。384 个保留时刻中有 206 个晚于真实开始，时差中位数 14.5 毫秒。证据支持校正保留时间偏差，尚不足以判定要用神经网络。另见[三钟检验](REVISION_EVAL_T1B.zh-CN.md)和[保留起点的改动](REVISION_ONSET_REGISTER.zh-CN.md)。

## 四臂如何共用一次回复

每句包含两种历史、两种时标、换位与否和两个收件格。四臂共享同一句回复及其前台可见时刻。第一臂用原时标和学习门，第二臂直接选离 q 最近的保留时标，第三臂用首末时标和帧号线性插值后交同一学习门，第四臂把 q 错移到后台回复实际可读的时间再算分。第 4 格与第 2 格收件的两批各 32 条轨迹，起步错开两格。每格先统一采样是否已收到答复，再依次处理两个批次。统计单位为场景，时间类只有 48 个独立场景。每场八对，两钟必须同时成功。16 个分支全成的时间句仅 3/48。

正式第一次在加载任何模型前被背景字段的严格校验拦下，0 个正式调用。原题包额外说明两次亮起与各句独立。保留原件，另按[传输校验](revision_evidence/clock_transport/transport.json)把顶层背景换成运行器锁定的短背景，说明正按住副本向首张拖动、还没松手。96 句正文、编号和顺序逐字节不变。第二次是唯一一次正式推理。两份背景可能产生不同预测，未测原版背景。

本机 RTX 5090、PyTorch 2.12.1+cu132、Transformers 5.27.1。CPU 先加载视觉、快控、时钟门并预演，独立进程再从本地加载 BF16 Qwen，SDPA、关闭外部内核、禁用联网，分配器上限 12 GiB。正式测试前另暖机三句。96 次收件至前台可读中位 161.89 毫秒、P95 193.09 毫秒，均不含模型加载。将四条各 24 帧的现成历史一起写入，中位 102.98 毫秒。前台每格最长工作 42.93 毫秒，未超格。135.86 秒整段耗时从启动文本工作进程前计到其退出，含文本模型加载和暖机，未单独计冷启动。以上没有采集真实屏幕，也不能折算成单流延迟。

## 如何核对

前两条命令只需要标准库，可以在源码树重新计算[训练记录](revision_evidence/clock_train/training.json)中的开发配对和正式小表。重新训练还需[视觉权重](REVISION_MEMORY_TRAIN_ROBUST.md)和[控制权重](REVISION_CONTROL.md)位于各自的原定位置，输出目录必须是新目录。`mock` 固定回复时间类并等待约 145 毫秒，只检查接线。`formal` 额外要求本机 `models/Qwen3.5-4B`、CUDA 及充足显存，重跑墙钟可能改变结果。以下命令须在仓库根目录运行。

```powershell
python -S -m openskydive.revision_memory.training_report
python -S -m openskydive.revision_memory.clock_audit_report
python -m openskydive.revision_memory.time_train --out artifacts/time/rebuild
python -m openskydive.revision_memory.time_run --mode mock --weights artifacts/time/rebuild --out artifacts/time/mock-new
python -m openskydive.revision_memory.time_run --mode lock --weights artifacts/time/rebuild --out artifacts/time/lock-new
python -m openskydive.revision_memory.time_run --mode formal --weights artifacts/time/rebuild --lock artifacts/time/lock-new/protocol.json --inputs research/revision_evidence/clock_transport/inputs.json --out artifacts/time/formal-new
```

原实验锁与[执行摘要](revision_evidence/clock_train/summary.json)供核对。新生成的锁只说明此次代码和权重，不能替代原始时钟记录。
