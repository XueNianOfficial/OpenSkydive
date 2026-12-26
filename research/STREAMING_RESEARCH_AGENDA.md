# OpenSkydive 下一轮流式研究建议

[动态计算与改口实验](FLOW_ACTIVATION.md) · [执行端实验](https://github.com/XueNianOfficial/OpenSkydive/blob/021dd60352ffeeaa0bba34abf8fe944b22f0c221/research/FLOW_PREDISPATCH.md) · [协作和复核](https://github.com/XueNianOfficial/OpenSkydive/issues/2)

**建议首先实现两件事。让新指令无条件唤醒策略，让每个动作携带提出时的指令版本和目标画面时间。** 对重复画面可以少算，但仍需处理计时、取消、回执和超时。实验采用合成状态或图像，现阶段保留默认策略。以下是各方向的研究依据、可推翻的假设和建议实验。

## 一条可测试的执行路径

1. 采集线程按帧报告采集起止、桌面更新时间、指针时间和变动区域。送入有界队列，普通旧画面可合并。把改口、失效、动作回执、丢帧区间单独保序传递。
2. 快层读取本次可见证据、目标热点偏差和经过时间。重复输入可只更新时钟。指令、失效、焦点变化和超时强制重新计算。先用规则路由和等价的计算后丢弃对照，再训练路由器。
3. 慢层并行维护任务堆栈和选中的目标身份。对不确定事件追加一次或两次推理。只有版本仍有效的结果能替换计划。可预测下一段鼠标移动，任何点击、按键和拖拽提交都需单独检查。
4. 执行器在最后可撤销时刻检查版本、目标证据的采集时刻、焦点和在途写入。改口可取消队列，下游已接受的操作要继续追踪。状态未知时等待或要求确认。不能仅凭旧截图重试开关。
5. 记录原始输出、第一次提议、首次正确提议、首次可执行动作和最终效果。统计显存、排队、感知、推理、授权、派发和确认各阶段 P50/P95。取消、弃权和超时单列。吞吐、单步用时、动作完成用时分别报告。

## 十个方向的交叉审查

| 方向和研究依据 | 对本项目的推断与试验 | 何时应停止或降级 |
|---|---|---|
| 全双工交互。[Skydive](https://openai.com/index/meet-skydive/) · [MiniSkydive 论文](https://arxiv.org/abs/2612.35593) · [实现](https://github.com/MiG-NJU/MiniSkydive) | 让指令、感知、执行独立推进，记录旧计划最后可撤销点。逐个注入改口并追踪版本传播。 | 不从外部演示推断其模型内部实现。不同仓库和外部基准成绩不能充作本项目结果。 |
| 动态计算。[LongCat-Flash](https://arxiv.org/abs/2509.01322) · [Skip RNN](https://arxiv.org/abs/1708.06834) · [ACT](https://arxiv.org/abs/1603.08983) | LongCat 用零计算专家改变每个 token 的计算预算。先测本项目跳过整个快层和输出头的上限，再训练 0、1、2 次循环的路由。给漏改口和错点单独损失。 | 只统计激活参数量无法说明批量为一的尾延迟。若路由开销吞掉收益或出现错误提交，保留固定策略。 |
| 增量视觉。[Eventful Transformers](https://arxiv.org/abs/2308.13494) · [Déjà Vu](https://arxiv.org/abs/2506.14107) · [StreamMem](https://arxiv.org/abs/2508.15717) | 相对上次实际编码的区域计算变化，积累微小位移。对比全图、局部重编码、缓存加一次跨边界重读。允许压缩背景记忆，动作证据仍需保留来源。 | 禁用依赖未来帧的优化。小图标、光标或短暂信息被压缩掉时回退。 |
| Windows 原生流。[桌面复制](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/desktop-dup-api) · [帧信息](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_2/ns-dxgi1_2-dxgi_outdupl_frame_info) | 优先在受控合成窗测 GPU 纹理、移动矩形和脏区。指针可能已在画面内，也可能需单独读取。按旋转、DPI、多屏和指针热点校准。 | 仅指针刷新不能更新目标画面时间。测拷贝次数和首个可用特征的年龄，不能预设零拷贝。 |
| 光标反馈。[GUI-Cursor](https://arxiv.org/abs/2509.21552) · [PrecisionCUA](https://arxiv.org/abs/2604.13019) · [GUI-Actor](https://arxiv.org/abs/2506.03143) | 独立热点、RGB 箭头、无指针三组配对。用真实落点残差回传修正移动，另测同位置换控件和小字遮挡。已有[移动实验](https://github.com/XueNianOfficial/OpenSkydive/blob/021dd60/research/FLOW_SERVO.md)支持静态定位。 | 热点仅证明光标位置。目标移动、失效、身份不明时禁止把“落点准”直接视为可点。 |
| 执行与规划重叠。[实时动作分块](https://arxiv.org/abs/2506.07339) · [训练时动作条件](https://arxiv.org/abs/2512.05964) · [掩码动作分块](https://arxiv.org/abs/2601.20130) | 借鉴机器人控制，已提交的前缀保持事实记录，后半段可改写。先在虚拟桌面测 1、2、4 步可撤销移动。 | 鼠标悬停也可能改变布局。跨焦点或界面版本变化必须重算。禁用跨版本预排点击。 |
| 长期记忆和时间。[EventMemAgent](https://arxiv.org/abs/2602.15329) · [可微栈](https://arxiv.org/abs/1506.02516) · [Phased LSTM](https://arxiv.org/abs/1610.09513) | 存 1、2、4 个慢状态检查点。收到明确修正后，仅重放被修正时刻之后的命令，独立保留已发动作。测 16、64、128 ms 迟到和嵌套恢复。 | 同样前缀既可能是新任务也可能是修正，缺证据应延迟选择。不能回滚外界已发生的动作。 |
| 回执与重试。[ROS 2 取消和终态](https://design.ros2.org/articles/actions.html) · [Windows Invoke](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-implementinginvoke) · [SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) | 独立保存每个动作的版本、依赖控件和最终结果。对比立即重试、固定等待、全局和按依赖冻结。 | 输入入队与应用呈现分开记录。两个控件共享焦点或模态框时，不能仅按控件名称隔离。 |
| Qwen 多词预测。[模型卡](https://huggingface.co/Qwen/Qwen3.5-4B#deployment) · [Transformers 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [投机解码](https://proceedings.mlr.press/v202/leviathan23a.html) | 本地模型索引有 15 个 mtp 前缀条目，配置一层。当前推理入口未利用。先对 [Duplex](../openskydive/duplex/streams.py) 和 [Atlas](../openskydive/atlas/semantic.py) 的逐词生成做同后端 0、1、2 个草稿的配对试验。 | 锁定贪心输出和模型版本，测拒绝后的循环状态、KV 和取消。草稿不得触发动作。纯指令编码缺少连续生成步骤，暂无收益实测。 |
| 动态测评。[ChronotopeGym](https://arxiv.org/abs/2611.31522) · [DynamicGUIBench](https://arxiv.org/abs/2604.25380) | 将用户改口、画面变化、模型完成和外界动作分别置于独立时钟。对比首次预测、事后修正和延迟生效。 | 一次恢复得分无法证明连续执行。必须检查临时任务和每次改口的首个有效响应。 |

## 下一次可证伪的实验

- **优先验证短暂目标的首次提议。** 已发布的 [pulse03](PULSE_PUBLICATION.md) 中 65 次严格漏检有 46 次涉及跨边界截图的预测复用。协作组的 [pulse05 实验](https://github.com/XueNianOfficial/OpenSkydive/blob/517fd9ec3d0fd76e4904f23a62bf88d763032fa9/research/PULSE_CONSUMPTION.md) 中，C 角色在 40 ms 组由常规 23/48 提升到优先 41/48 次严格及时定位，但这 41 次之前都有错误位置提议。前一项看发布，后一项看下游定位，分母须分开。采集、发布和定位都没有派发动作。将“跨过确认边界后最多一次真实重编码”与“仅标为过期”和“全部重编码”比较。
- **先验证恢复后的视觉时效。** 在送达时目标已经可见的 320 次恢复中，273 次画面拍得过早，47 次采到目标且全部答对。用可观察的恢复事件启动至多一次额外读取，分开记录相同画面重算、更新的目标画面和只有指针变化。不向策略提供环境真值。
- **让过度复用可以失败。** 8 个未见布局 × 有无短暂改口提示 × 旧写迟到或取消 × 有无可信终态，共 64 个交互条件。改动窗口身份或任务栈，使四个可见位相同却需不同动作。再单独改变提示时长、来源时钟与 B 是否干扰 A。保留每条配对差异、错误动作和未完成原因。
- **预先规定决策标准。** 第一轮筛选要求所有强制唤醒均保留、过期提交和重复写入不增加，正确完成数不降低。报告 P95 单步 30 ms 目标与端到端分布，任何一项未达标就保留研究分支。通过有限测试后仍需独立新场景复核。此处的 64 条和 GPU 实验均为建议计划，尚未执行。
