# 从一帧画面到一次动作

[English](INTERNALS.en.md) · [开发指南](../DEVELOPMENT.md) · [复现指南](REPRODUCE.md)

以“先打开相机，再打开邮件”为例。相机刚打开，用户改口“改为打开日历”。系统需要分清三件事。它看见的画面发生在点击之前还是之后？旧计划中哪些动作已经发出？日历真的成为前台窗口了吗？

仓库将这些问题拆成几组实验。它们用不同的模型、输入和判分器，不能把一组的速度与另一组的成功率拼成一个端到端系统。

| 实验 | 一步的输入与输出 | 证据边界 |
| --- | --- | --- |
| [桌面策略 V1](../openskydive/desktop_policy/model.py) | 操作前画面、文字和历史 → 动作类别、落点、变化图 | 离线人类轨迹，预测不改变下一张图 |
| [Stream Clock V2](../openskydive/stream_clock/model.py) | 合成画面、消息、帧间隔和上个动作 → 网格指针和按放决策 | 行为能改变下一帧，时间由模拟器推进 |
| [Atlas](../openskydive/atlas/runtime.py) | Qwen 计划、图标特征和常用项记忆 → 一次点击 | 隔离浏览器内的已知图标 |
| [Relay](../openskydive/relay/runtime.py) | 计划前缀、连续画面和操作前后证据 → 单次派发与验证 | 隔离页面、有限应用与可重试操作 |
| [Duplex](../openskydive/duplex/runtime.py) 与 [Flow](../openskydive/flow/) | 帧源、编码器、时钟和请求 → 调度、复用与提交判断 | 具体能力取决于实验接入的适配器 |
| [Tempo](../openskydive/tempo/live.py) | 画面、已发动作、计时与新文字 → 移动、松手、保持或取消 | 32 个模拟前台分支共用一次语言判断 |
| [Refer](../openskydive/refer/) | 旧标注、当前底图与有效回复 → 新位置或拒绝 | 脚本回信，已给定两个历史提议 |

## 提问以后，用户说「圈里的那张」

在 [Refer](../research/REFER_DESIGN.md) 的编辑器里，两张备选图可能在用户回答前就换了位置。旧画面能告诉模型“圈里的”指哪张图。当前底图决定哪里还可以放置。将这两次读取分开，才能检验模型记住的是对象还是一对坐标。

```mermaid
sequenceDiagram
    participant User as 用户脚本
    participant Plan as 语言判断
    participant Vision as 视觉记忆
    participant Loop as 动作控制
    participant App as 隔离编辑器
    App->>Vision: 留存初始画面和两个历史提议
    User->>Plan: 首句
    Plan->>Loop: 需要澄清
    Loop->>User: 展示旧快照及 AI 画的圈框，附问题号和任务代次
    App->>Vision: 候选已经换位
    User->>Loop: 回答圈里的那张
    Loop->>Plan: 收件时验证问题号和任务代次
    Plan->>Loop: 形成答复，采纳前再验证一次
    Loop->>Vision: 按旧标记选择证据
    Vision->>Loop: 在新画面重找，返回位置或拒绝
    Loop->>App: 仅在有权限和有效位置时签发移动与松手
    App->>Loop: 队列延迟后生效，保留迟到结果
```

这是一个有效回复的逻辑顺序。实验使用已测的语言和视觉延迟重放脚本，界面变化按事先安排发生。图中顺序不表示后台计算实际并行，也不代表测过真人回答速度。

- [对话](../openskydive/refer/dialog.py)将是否提问、是否收到回复、回复是否仍有效分开。未提出问题的分支无法借用潜在补答。已经过期的答案即使语义正确，也不能签发动作。
- [定位](../openskydive/refer/vision.py)把两块 32×32 RGB 证据和一个角色字节保留在每条流中。已知先后顺序时不用画板。按标记答复时，从旧标记读身份，再用共享候选检验当前屏幕上的位置。两张完全相同的副本可能无法区分。拒绝能避免选错，也可能错过可完成的任务。
- [执行](../openskydive/refer/judge.py)每格最多移动 24 像素。签发与生效之间隔一格或三格，超过期限仍排空。已发出的松手无法撤回。[Tempo 回放](../research/TEMPO_REPLAY.md)第 77 条给出同类时序错误。

另一项[语音试验](../research/SPEECH_ACTION_DESIGN.md)把发声暂停、识别终稿、动作授权拆成三个事件。前者可以暂缓提交，只有后续语义和当前证据才能支持具体操作。连续图像实验则[去掉预先给定的历史框](../research/FOLLOW_DESIGN.md)。两者的观测权限和证据分别记录。

## 桌面策略 V1 如何处理一次观察

[样本构造](../openskydive/desktop_policy/data.py)把观察与监督分开。模型从随机权重训练，输入中没有 Qwen 计划、应用标识、当前动作、未来画面或测试答案。`Policy.forward` 批处理六项输入，`Policy.step` 在同一会话内复用特征。

| 输入 | 形状 | 含义 |
| --- | --- | --- |
| `rgb` | B × 224 × 384 × 3 | 当前 RGB，uint8，等比缩放并居中补边 |
| `tokens` | B × 256 | 最多 256 个 UTF-8 字节，保留完整字符，字节值加一，零为填充 |
| `history` | B × 8 × 4 | 从旧到新的八个历史槽。每项为类别编号、x、y、位置有效位，左侧补零 |
| `prev_rgb` | 同 `rgb` | 同一来源、紧邻上一步的画面 |
| `prev_valid` | B | 上一画面是否有效，与有无动作历史分开 |
| `dt_ms` | B | 帧间毫秒差。AgentNet 无可靠时间戳，按零处理 |

### 计算路径

1. **空间。** 当前帧与前帧共享卷积金字塔。步幅 8、16、32 的特征融合到 28 × 48。有效时保留带符号的特征差和绝对差。缺帧时差分和时间输入一起归零。
2. **文字。** 字节嵌入经一维卷积和两组注意力池化形成指令表示。新消息替换当前表示，未传消息则沿用旧值。
3. **记忆。** 将历史动作嵌入与当前查询拼成九项。查询由文字、空间均值与最大值、差分幅度、有效位和 `log1p(dt_ms / 1000)` 组成。GRU 按顺序读入，四头注意力只让最后一项查询有效历史和自身。每步重算这个有限窗口，跨步缓存只有 `visual`、`message` 和 `history`。
4. **落点。** 有效历史坐标形成软位置图。上下文通过 FiLM 调整空间特征的缩放与偏置。选取 28 × 48 热图的最高分格，在格中心加每轴不超过半格的偏移，输出补边画布上的归一化 `xy`。动作分类使用整张概率图加权汇聚的视觉特征，不能用最高分格代替这一步。
5. **预测变化。** 另一个头输出 14 × 24 变化概率。连续三帧录屏中，前两张作为输入，第三张只用于生成监督。无动作录屏不给动作头提供类别标签。

### 最小状态示例

在已安装依赖的仓库根目录运行下面的 Python 代码。随机初始化和全黑图只用于核对接口。

```python
import torch
from openskydive.desktop_policy.model import Policy, encode_text, encode_history

net = Policy("small").eval()
rgb = torch.zeros((1, 224, 384, 3), dtype=torch.uint8)
event = encode_history([[{"action": "move", "xy_valid": True, "xy": [0.2, 0.7]}]])
with torch.inference_mode():
    first, s = net.step(rgb, encode_text(["打开相机"]))
    second, s = net.step(rgb, previous_action=event[:, -1], state=s,
                         dt_ms=torch.tensor([32.0]))
    revised, s = net.step(rgb, encode_text(["改为打开日历"]), state=s,
                          prev_valid=torch.tensor([False]))
assert revised["action"].shape == (1, 9)
assert revised["xy"].shape == (1, 2)
assert revised["change"].shape == (1, 14, 24)
assert torch.equal(s.history, event)
```

新会话从 `state=None` 开始。`history` 传完整前缀，`previous_action` 只增量加入上一步实际动作，两者互斥。已有状态时默认前帧有效，遇到间断需要显式传 `prev_valid=False` 对应的布尔张量。第三步保留已知移动，同时替换文字并忽略失效视觉差分。这个例子不测模型是否理解改口。

[九类输出](../openskydive/desktop_data/actions.py)包括单击、双击、右击、拖动、滚动、输入、按键、移动、停止。没有要输入的字符串或具体键值。拖动只评分抓取点。`stop` 是分类标签，不能充当系统紧急停止。

在[独立评测](../research/DESKTOP_RESULTS.md)中，联合命中要求类别正确且归一化落点欧氏距离 ≤0.05。4,923 个有坐标的步骤上，大型基础组为 18.19%，增加录屏的混合组为 18.47%，差值区间跨零。清空历史后混合组降至 10.43%，置换非空指令为 18.31%。这支持继续检验模型是否依赖动作惯性，以及在相同画面下改变指令能否改变预测。

### 增加参数后记忆有多长

[扩容模型](../openskydive/desktop_scale/model.py)把金字塔基础通道、融合通道与序列维度从 L 的 72 / 192 / 256 提高至 X 的 144 / 384 / 512。参数量由 24,655,647 增至 98,484,015，残差块数和动作窗口长度不变。[Ubuntu V2](../research/DESKTOP_CONTINUITY.md)虽然记录最多 32 步历史，[该实验](desktop-scale.zh-CN.md)只读取最后八步。增宽模型无法直接检验超过八步的动作记忆。

## 模型怎样感知时间

[Stream Policy](../research/STREAM_POLICY.md)的固定按住时长允许模型靠多等几帧通过。[Stream Clock](../research/STREAM_CLOCK.md)把目标时长放入中文消息，改变帧间隔、目标位置与可见性。输入为 64 × 96 RGB（光标可见）、本帧消息、`dt_ms`、上一步实际动作与内部状态。输出为 96 格空间分布及 `WAIT / MOVE / DOWN / UP / CANCEL` 的分数。

目标时长与已过时间走两条路径。前者使用字符和十进制位值特征，在收到消息时更新。多组数字会被加到一起，带编号的复杂指令仍有歧义。后者让上一步动作决定八个通道各自保留多少历史。

```text
h[t] = sigmoid(g(action[t-1]) + b) * h[t-1] + exp(r) * dt_ms[t] / 128
```

这里的 128 是归一化尺度。[独立盲测](../tools/stream_clock_blind_results.md)中，积分版原始动作成功率 80.30%，移除累积后为 79.17%，移除辅助损失为 87.41%。计时状态与训练目标的贡献应分开评估。外部防护改变动作后会产生不同轨迹，需要另跑一遍。

## Relay 如何处理改口

![Relay 回放及并行时间线](relay.png)

回到开头的例子。[Relay 调度器](../openskydive/relay/runtime.py)维护带版本的请求、单一语言工作线程和唯一动作写入者。[视觉流](../openskydive/relay/streams.py)独立刷新画面。并行模式下可能出现以下顺序。

| 时刻 | 运行时行为 | 回放中要核对的证据 |
| --- | --- | --- |
| 收到第一句 | 规划线程逐个送出已解析的目标，首个目标可先执行 | 请求原文、`raw` 和第一段可用计划 |
| 点击相机 | 观察器定位图标，动作写入者发出点击 | 版本、动作前帧序号、发送和页面接收顺序 |
| 用户改为日历 | `submit` 标记旧请求取消，新计划可以开始准备。新写入者等待旧写入者退出 | 旧版是否继续发出“打开邮件”，已发出的相机点击是否仍留在日志 |
| 旧回执晚到 | 已完成的内容比较仍可保留作审计，标记 `interrupted`，不能推进新计划 | 检查动作与 `checks` 上的中断标记 |
| 日历打开后 | 只取发送完成之后开始采集、序号更新的帧做检查 | `verdict`、`raw`、`capture_ms` 和 `vision_ms` |

取消可以阻止后续派发，无法撤销已发出的点击。抢占成功与新请求最终成功要分别记录。

### 为什么还需要回执

[观察器](../openskydive/relay/model.py)在 960 × 576 的页面截图中定位启动按钮、前台应用和状态标记。背景也可能独立刷新。只测像素变化会把这种刷新错当成操作生效。

- 前后各六维视觉证据和三维动作编码经过 MLP，输出接受、等待或重试。等待期间继续取新帧，等待判定持续超过 1.2 秒会报错。
- 保存被接受时，[内容复核器](../openskydive/relay/receipt.py)再比较提交前草稿与保存后画面。差异概率 ≥0.5 时重试。若草稿本身已错，这项比较没有正确文本可供核对。
- 每次 `operate` 最多尝试六次，翻页和额外重试各限两次。重试范围只覆盖重复切换和本地便签覆盖。付款、发送或删除没有这类保障。

[Relay 的固定 28 题](../research/RELAY.md)最终完成 28 题，严格过程通过 23 题。并行组有 16 题较早开始动作，只有 9 题较早结束。并发调度的收益应按目标单独判断。

## Atlas 如何把语言、图标和记忆连接起来

![Atlas 图标注意力与回放](atlas.png)

Atlas 可以独立追踪一次定位的每个环节。[语义模块](../openskydive/atlas/semantic.py)冻结 Qwen3.5-4B，将计划限制在允许的短代码中。工具名的第 12、22、31 层隐藏表示拼成 7,680 维向量，经投影得到 96 维查询。视觉教师把 640 × 384 图像编码成 12 × 20 个 2,560 维特征。[训练](../openskydive/atlas/train.py)先用 470 步学习教师投影和查询，再用 1,400 步训练卷积学生。学生同时接受定位交叉熵与特征方向一致性监督。训练和开发分别用 600 张、40 张网格图，跨布局测试仍使用已知图标。

[在线视觉](../openskydive/atlas/agent.py)在同一批中计算四个偏移网格。对每个偏移 `(dx, dy)`，第 `r` 行、第 `c` 列的原图中心为 `(32c + 16 − dx, 32r + 16 − dy)`。归一化查询和空间特征的点积乘以 28，与一个从 8 开始学习的空目标分数竞争。目标不在当前页时可以寻找翻页按钮，证据不足时暂停。CUDA Graph 重放固定形状的学生编码，语言规划、CPU 选点和浏览器执行各自计时。

[记忆模块](../openskydive/atlas/model.py)保留最近点击工具的视觉向量 `v`。翻页不改写它。用户要求记为常用项时，文字更新门给出 `g`。每个别名对应向量 `m` 与证据权重 `w`，初值均为零。

```text
m ← (1 − g) m + g v
w ← (1 − g) w + g
```

学习模式在 `g < 0.05` 时跳过写入，`w ≥ 0.5` 才能读出归一化向量。回到主页改变最近点击，却保留常用项。对照实验改为总是写入或只写第一次，见[视觉与记忆消融](../research/atlas_audit.json)。

[会话](../openskydive/atlas/runtime.py)对每个提议绑定计划代次。发送前再核对目标，发送后才收到改口则记为 `preempted_after_dispatch`，不消费新计划。`--verify` 允许在首次未见变化时再看一帧。[Atlas 修复记录](../research/ATLAS_REVIEW.md)说明了这些边界。

## 当图像证据过期时

[Flow 的目标检索试验](../research/FLOW_RETRIEVAL.md)提供了一个反例。在每帧重排位置的合成条件下，种子 5191 的匹配器在原帧选对了 192/192 次，20 ms 后按旧位置模拟派发只对了 15/192 次。检查计划版本仍无法发现目标在同一计划内移动。定位是否正确、派发时目标是否仍在、目标变化是否由这次派发导致，需要三份独立证据。

[Duplex 的 16 条浏览器对照](../research/DUPLEX_CAUSAL_HEADLESS_RESULT.md)实际运行了隔离页面、采集与派发，读图、命令输出和判定仍使用固定替身。它能验证事件的先后顺序，不能给出训练模型的实机正确率。

## 如何读一条延迟记录

- **单步。** Atlas 的 `cycle` 覆盖 `wait + dispatch + execute` 以及启用时的 `verify_ms`。采集可在后台重叠，不应再把 `capture` 整段加上去。各段 P50 相加也不等于整段 P50。
- **整条请求。** [首发 Atlas 的 262 次点击](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_results.json)使用预生成计划，策略 P50 为 1.20 ms，周期 P50 为 37.84 ms。[新指令](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_fresh.json)另计规划 P50 为 1.33 秒。改口还应从接收新输入量到旧计划停止派发、首次正确动作和最终效果。
- **帧的新鲜度。** [Duplex 流](../openskydive/duplex/streams.py)区分最新收到的图和实际编码的来源帧。复用旧特征时看来源序号、采集时间和刷新代次。线程出错或关闭后，应拒绝旧缓存。完整计划 `v3_complete` 和优先视觉是可选路径，见[选择性合入说明](../research/DUPLEX.md)与[配对试验](../research/PAIRED.md)。
- **设备并发。** 主机线程时间有交集不能证明 GPU 核函数并行。参考[设备追踪](../research/OVERLAP.md)、[复查](../research/NSYS_OVERLAP.md)及[会话等待](../research/SESSION_WAIT.md)。缺失或未完成配对需要单列。
- **实机效果。** [OpenSkydiveNative](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) 的系统输入与透明画板需要单独验证。若模型也能看见标注，评测应保留标注前后图像，区分 AI 绘制的变化与应用本身对操作的响应。
