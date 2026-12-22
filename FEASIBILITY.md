# OpenAI Skydive 复刻可行性报告

简体中文 | [English](./FEASIBILITY.en.md) · [项目首页](./README.md) · [59 个来源及证据边界](./SOURCES.md) · [首轮对照测试](./EVALUATION.md)

> [!NOTE]
> 本文为项目最初的立项调研（截止 2026 年 12 月 21 日）。调研之后开展的十三个实验阶段索引如下，最新实现见[第十三阶段 Atlas](./research/ATLAS.md)与[开发环境](./DEVELOPMENT.md)。

## 后续各阶段实验索引

| 阶段 | 报告 | 核心证据与回放 |
|---|---|---|
| 第十三阶段 | [语言条件视觉定位和记忆更新](./research/ATLAS.md) | [计划与注意力回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [闭环记录](./research/atlas_results.json) · [模块消融](./research/atlas_audit.json) |
| 第十二阶段 | [异步采集、动态发现与长程回忆](./research/STUDIO.md) | 画板与输入事件回放（本地 `artifacts/studio/live/index.html`） · [三架构闭环](./research/studio_results.json) · [记忆实验](./research/studio_memory.json) |
| 第十一阶段 | [全屏注意力、动态记忆与抢占恢复](./research/CONTINUUM.md) | 逐帧原始输出与细步耗时（本地 `artifacts/continuum/live/index.html`） · [三架构对照](./research/continuum_results.json) · [并发记录](./research/continuum_concurrent.json) |
| 第十阶段 | [逐步视觉操作与跨窗口对象记忆](./research/MOTOR.md) | 操作与记忆写入回放（本地 `artifacts/motor/live/index.html`） · [时序模块消融](./research/motor_results.json) · [对象槽消融](./research/motor_joint.json) |
| 第九阶段 | [随机布局与中文改派](./research/GROUNDING.md) | 点击定位回放（本地 `artifacts/grounding/replay/index.html`） · [闭环对照](./research/grounding_results.json) · [分段中文输入](./research/grounding_stream.json) |
| 第八阶段 | [桌面视觉循环策略](./research/PILOT.md) | 模型操作回放（本地 `artifacts/pilot/live/index.html`） · [闭环消融](./research/pilot_results.json) · [并发改派时间线](./research/pilot_live.json) |
| 第七阶段 | [任务与屏幕接口](./research/DESKTOP.md) | [云港虚拟桌面](./research/harbor.html) · [环境验证结果](./research/desktop_results.json) |
| 第六阶段 | [动作预测与画面纠错](./research/PREDICTIVE.md) | [36 次转场交互回放](./research/predictive_replay.html) · [实测数据](./research/predictive_results.json) |
| 第五阶段 | [流式中文指令、CUDA Graph 和提前退出](./research/STREAMING.md) | [消融与实时改口实测](./research/streaming_results.json) · [代码](./openskydive/streaming/) |
| 第四阶段 | [GRU 记忆与循环 Transformer 消融实验](./research/RECURRENT.md) | [实测数据](./research/recurrent_results.json) · [模型与评测](./openskydive/recurrent/) |
| 第三阶段 | [连续画面建图与自主改道](./research/PIXELS.md) | [32 帧交互回放](./research/pixel_replay.html) · [实测数据](./research/pixel_results.json) |
| 第二阶段 | [跨时间步推理、执行中改口与返程封路测试](./research/ROUTES.md) | [配对结果和轨迹](./research/route_results.json) |
| 第一阶段 | [Qwen3.5-4B 开发环境、原型实测与复现步骤](./DEVELOPMENT.md) | [模型实现](./openskydive/policy.py) · [运行时](./openskydive/runtime.py) |

## 立项结论

建议先投入两周做 Windows 受控验证。独立开发出支持边说边操作、实时标注、随时接管的同类产品是可行的；但仅凭公开资料无法完整重建 OpenAI 的线上部署，也没有充分依据承诺在通用任务上同时达到原版的速度、准确性、安全性和成本。

决定性差距在于模型到桌面的整条实时链路。OpenAI 明确说明产品使用 GPT-6.1 Terra，能够持续接收桌面视频和语音；而公开 API 中的同名模型只接受文字与图片，音频与视频均标为不支持。工程上可以通过 GPT-Live、Decisions、Responses 与本地执行器组合来逼近体验，但跨模型传递意图、再采集精细画面与动作校验都会引入额外延迟。[GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) · [Meet Skydive](https://openai.com/index/meet-skydive/) · [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [Live 委托与工具](https://developers.openai.com/api/docs/guides/live-delegation)

| “复刻”目标 | 可行性判断 | 决定是否成立的关键依据 |
|---|---|---|
| 浮窗、语音与键盘入口、屏幕标注、快捷键、鼠标让权 | 高 | 原生接口与多种独立实现可供参考，仍需实测多屏与焦点切换 |
| 浏览器、文档、设置等指定流程（用户在场监督） | 中高 | 结合控件树定位、视觉回退与执行后核验，可按场景逐项验收 |
| 用户说话尚未结束即开始动作，并支持中途改口 | 中 | 增量语音已可用，中文否定、指代消解与旧动作撤销必须实测 |
| 任意跨应用长任务、精细拖动、动态画布，接近官方速度与成功率 | 低（尚无可比证据） | 受推理延迟、视觉精度、应用等待与错误恢复共同制约 |
| 消费级硬件全离线、覆盖通用场景且同等性能 | 低 | 虽有预览权重，但高端卡上的局部测试不足以支撑该承诺 |
| 与原版模型权重、训练配方、私有推理服务、审核器一致 | 公开条件下无法完成 | 未找到公开的成套权重、训练配方、运行协议或同等接口 |

以上均为立项时的工程判断：未运行原版、未克隆外部项目或调用付费接口，也未测量本机性能，工作区初始为空。结合当时 Windows 环境，下文以 Windows 11 单屏作为首个验证平台、macOS 作为第二平台，且不预设已有 GPU、API 权限或原版订阅。

## 1. 原版行为清单

| 项目 | 公开资料可确认的行为 |
|---|---|
| 发布与系统门槛 | 2026-12-14 首发 Mac，12-18 补充 Windows；要求 macOS 26 及以上，或 Windows 10 2004（19041）及以上（含 Windows 11）。[Meet Skydive](https://openai.com/index/meet-skydive/) · [ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) |
| 入口与权限 | 从 ChatGPT 桌面侧栏进入；Mac 默认快捷键 `Control + Space`，Windows 默认 `Ctrl + Shift + Space`；屏幕录制、控制权限与可选麦克风分开申请。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 交互方式 | 同一会话内可切换文字与语音，支持未说完即行动及执行中改口；可直接点击、输入、滚动和跨应用导航。[Meet Skydive](https://openai.com/index/meet-skydive/) · [ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) |
| 屏幕示教 | 支持屏幕文字、指向、圈画与简单图形，可清除标记并调节文字与背景色；需区分“告诉我在哪”和“替我点”。[Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 参数与记忆调节 | 提供自定义指令、快捷键、焦点与记忆重置入口；动作速度分 Deliberate、Balanced、Fast，模型速度另有 Default、Fastest；记忆内部结构未公开。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 人工接管与停止 | 移动鼠标或打字可能仅触发暂停，部分动作仍可能继续，停手后可能自动恢复。`Stop` 结束任务；双击 `Esc` 间隔需在一秒内，输入框有焦点时优先点 `Stop`；Mac 窗口关闭键 `X` 仅最小化。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 安全审核 | 部分发送或永久删除操作前会暂停供用户确认。系统卡描述了同步快速筛查与可疑项二级推理，可在动作执行前干预，但不能假定每次敏感操作都会等待人工点击确认。[Meet Skydive](https://openai.com/index/meet-skydive/) · [GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) |
| 数据与隐私 | 官方声明不留存 Skydive 原始屏幕图像、视频与麦克风音频，也不使用该应用数据训练；触发安全机制时可能保留转写文本、屏幕文字摘要与动作记录。另开的 ChatGPT 或 Codex 对话沿用各自设置。[Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |

**使用资格与费用。** Pro 100、200、500 在欧洲经济区、英国与瑞士以外可用，Business Premium 覆盖服务可用地区。首发按全部共享额度用于 Skydive 估算，Default 档每周分别约 5、10、25、5 小时，Pro 500 的 Fastest 档约 2.7 小时。付费超额按秒计费，Default 每分钟 50 credits，Fastest 为 500 credits。后台监听同样消耗额度，用量达 50% 时可能暂停提醒。符合条件的 Plus 与 Business Standard 账户有每周最多 60 分钟的限时体验（截止 2027-01-02 太平洋时间上午 10 时，按账户逐步开放）。以上为消费级产品口径，不能直接换算为 API 成本。[Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) · [假期体验规则](https://help.openai.com/en/articles/20001753-skydive-holiday-promo)

**示例覆盖面。** 官方图文以图层蒙版教学和图表编辑为例，公开视频简介另提及手语字幕、游戏与视频剪辑。演示有助于明确需求范围，不能据此推断随机任务的真实成功率。[Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) · [发布演示](https://www.youtube.com/watch?v=suIHOhNhgao) · [Introducing Skydive](https://www.youtube.com/watch?v=OA4coY6IbQ4)

## 2. 如何读速度与准确性数字

| 公开数字 | 测量对象与使用限制 |
|---|---|
| Default 17 倍、Fastest 26 倍 | 新信息出现至据此点击的响应速度；基线为同一 Terra 在旧版 ChatGPT computer use 的 Fast 档。不能外推到任意任务或语音首动作倍率。[Meet Skydive](https://openai.com/index/meet-skydive/) |
| 约 11 分钟降至约 2 分钟 | 官方 OSWorld 2.1 整项任务约快 5 倍，准确率描述为相近。公告正文不足以还原逐题结果、失败处理与延迟分布。[Meet Skydive](https://openai.com/index/meet-skydive/) |
| 约 0.20 秒与 0.31 秒 | 媒体根据每分钟约 300 次点击及官方倍率倒推，依赖测速条件一致等假设；吞吐量的倒数未必等于单次因果延迟。[R&D World](https://www.rdworldonline.com/openai-skydive-computer-use-arc-agi-captcha/) · [LATENT](https://latent.tokyo/en/articles/2026-12-16-openai-skydive-computer-use-response-time-cost) |
| 594 ms 与 2,328.5 ms | Valen 团队在带文字按钮图上交替测五轮的中位命中耗时，分别为 OCR 加文本与直接传图；不含语音判停、截屏、鼠标移动和人工确认。[Valen 动作对照](https://valen-team.github.io/zh-Hans/open-skydive/reference/benchmark/) |
| 111.7 ms，24/60 | Approximate Labs 的 `pre-v0.2` 自报数据：前者为 RTX PRO 6000 Blackwell Max-Q 上纯动作模式推理中位数，后者为多组件系统在自选 OSWorld 留出集上的完成数。两者对应不同实验，均不能直接对标官方 OSWorld 2.1。[OpenSkydive-9B 模型卡](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) |

整体提速的上限受制于应用等待占比。举例来说，如果某流程有 40% 的时间耗在应用加载与渲染上（此处的 40% 仅为算例假设），即使剩余 60% 加速 17 倍，总提速也只有 $1 \div (0.40 + 0.60 \div 17) \approx 2.30$ 倍。必须记录每步等待应用就绪的耗时，才能判断瓶颈在于换模型、优化采集还是删减多余步骤。

同理，若假设各步独立且出错无法恢复，99% 的单步成功率连走 50 步，全程成功率会降至约 60.5%。因此评测时必须把结果核验、纠错次数、总耗时与用户接管一并统计，不能只看演示里的点击频率。

## 3. 可复用接口与能力缺口

| 组件 | 公开支持的能力 | 仍需自行解决的问题 |
|---|---|---|
| GPT-6.1 Terra | Responses 支持图像与 computer use，可作逐步截图基线。[Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [Computer use 指南](https://developers.openai.com/api/docs/guides/tools-computer-use) | 公开模态缺少原版的直接音视频流；动作执行、画面回传与过期判定由应用自行负责 |
| GPT-Live-1.2 | 支持 WebRTC 全双工语音与视频输入，可将任务委托给 Responses 或自建后端；Responses 委托文档列出 computer use。[GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [GPT-Live 快速入门](https://developers.openai.com/api/docs/guides/live) · [WebRTC](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live) · [Live 委托与工具](https://developers.openai.com/api/docs/guides/live-delegation) | 公开示例基于摄像头，需实测桌面视频轨的分辨率与小字清晰度；不能默认后端自动收到逐帧桌面或 Terra 直接接收音频 |
| Decisions | `gpt-6-luna` 支持有限选项判定，可由转写增量触发。[Decisions](https://developers.openai.com/api/docs/guides/decisions) · [语音触发 Decisions](https://developers.openai.com/api/docs/guides/decisions-voice) | 仅适合“暂停、继续、无动作”等有限集合；单次会话的委托类型固定，需自行设计路由与回退，且分类结果不能等同于授权 |
| Realtime 或本地语音 | Realtime 支持插入图片和中断响应；也可用本地流式识别输出带版本文本。[Realtime 对话](https://developers.openai.com/api/docs/guides/realtime-conversations) · [Valen 中文文档](https://valen-team.github.io/zh-Hans/open-skydive/) | 取消对话响应后还需同步撤销本地排队动作；识别修订、方言与长停顿需单独评测 |
| 本地感知与执行 | Windows 侧有 `Windows.Graphics.Capture`、UI Automation、`SendInput`；Mac 侧可评估 `ScreenCaptureKit`、`CGEvent`。[Windows 屏幕捕获](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) · [Windows UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiauto-win32) · [Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) · [Apple ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-in-macos) · [Apple CGEvent](https://developer.apple.com/documentation/coregraphics/cgevent/post(tap:)) | Windows 输入受完整性级别限制；遇到高权限窗口、受保护画面、失焦或权限被撤回时，必须立即停止并移交用户 |
| 安全与隐私 | 公开了监控设计原则，也可自建本地策略与二次判定。[GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) · [API 数据控制](https://developers.openai.com/api/docs/guides/your-data) | 官方筛查模型、阈值与线上误报率未知；API 数据留存策略须逐端点核实，不能套用 Skydive 消费端的隐私承诺 |

**尚无公开依据的细节。** 本次查阅的模型目录页面、API 变更日志与产品资料中，均未发现可直接创建 Skydive 会话的公开 API、完整客户端源码或系统提示词（社区已有 SDK 提案）。具体传输协议、实际采样帧率、视频编码方式、是否调用控件树、模型内部并行方式以及推理硬件配置均应列为未知。第三方静态包分析同样不足以证明在线服务拓扑。[API 变更日志](https://developers.openai.com/api/docs/changelog) · [社区 API 提案](https://community.openai.com/t/feature-request-skydive-api-sdk-for-autonomous-ai-agents/1442783) · [Valen 分析边界](https://valen-team.github.io/zh-Hans/open-skydive/reference/observations/)

## 4. 优先考察的开源路线

以下同名 OpenSkydive 仓库相互独立，按机制参考价值排序。调研阶段未安装运行，也未做代码安全审计。

| 开源项目 | 重点考察机制 | 选择条件与局限 |
|---|---|---|
| [Valen Team](https://github.com/Valen-Team/open-skydive) · [Valen 中文文档](https://valen-team.github.io/zh-Hans/open-skydive/) | Windows 中文输入、离线语音、虚拟指针、分级确认 | 建议首轮作为端到端参照；演示含脚本，须在陌生界面盲测 |
| [Freefall](https://github.com/walidboulanouar/freefall/blob/main/README.md) · [Freefall 测试说明](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) | 变化帧、规划与快速决策分离、模拟计时 | 适合对照延迟归因；Windows 与 Linux 处于预览状态，模拟测试假设语音识别零耗时 |
| [DeskDive](https://github.com/lymvista/DeskDive) · [ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | 前者的单一执行进程与本地确认；后者的控件树、截图与多步执行 | 适合验证原生执行层；跨平台声明需分平台复测，连续多步需逐步校验 |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) · [skydive-win](https://github.com/shenwz1986/skydive-win) | 快慢路径、画面变化检测、屏幕流背压 | 历史画面、命令行工具与全自动模式会扩大权限面，首轮不启用 |
| [UllrAI](https://github.com/ullrai/OpenSkydive) · [nafisfaysal](https://github.com/nafisfaysal/OpenSkydive) · [Open Dev Society](https://github.com/Open-Dev-Society/OpenSkydive) | 原生 Mac 浮层、多模型适配、语音词表 | 第二阶段参考；最后一个仓库使用 AGPL-3.0，复用前需单独核查许可 |
| [Approximate Labs](https://github.com/approximatelabs/OpenSkydive) · [OpenSkydive-9B 模型卡](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | 本地视觉动作模型、拖拽与标注 | 适合独立研究；团队报告通用标题栏拖动仅 10/30，上游权重与数据条款需另核查 |

选型时，建议先拿 Valen 和 Freefall 在同一批任务上对比成功率、误点率与响应耗时。若某套方案已满足核心需求且执行层可替换，优先基于它扩展；若无法隔离危险操作或无法统一取消，则保留独立的最小执行器。不要以 GitHub 星标数、单次截图耗时或项目名称作为选型依据。

## 5. 建议架构

以下是独立实现方案。第一版仅控制用户选定的测试窗口，先跑通本地语音与变化帧，再用同一批任务评估是否值得接入云端视频流。

1. **观察：** 本地持续采集选定窗口并过滤自身浮层，记录单调时间戳、窗口标识、帧序号、DPI 缩放与坐标变换。只保留短时内存缓冲，处理不过来直接丢弃旧帧。优先使用控件树信息，自绘区域用像素与 OCR 补充。
2. **理解与改口：** 文字或语音增量生成带版本的意图。听到“把这段发给……”时可先预览目标，在收件人、正文与发送许可全部确认前不得提交。收到“不对”、“停”或人工物理接管信号后立即冻结旧计划。
3. **规划：** 已知可见控件上的明确低风险动作走本地快路径；遇到歧义或跨应用操作时，将带时间戳的新画面与意图发给视觉模型。模型只能输出指向、点击、输入、滚动、拖动、等待等结构化动作；示教模式仅开放标注。
4. **执行：** 单一执行器在每步提交前核对任务版本、目标窗口、控件身份、前置状态、权限与确认状态。一旦目标消失、同位置控件被替换、弹窗遮挡或上下文过期，立即重新观察。动作提交后核查实际结果，结果未知时禁止重试提交。
5. **中断：** 独立的本地停止通道使旧版本失效、清空队列、释放程序按住的按键与鼠标，并拦截迟到回复。人工接管后要求显式恢复，比原版自动恢复更保守；已经投递到操作系统的事件可能无法撤回。
6. **保护：** 网页、邮件与文档里的文字一律视为被观察内容，不具指令权限。涉及发送、支付、删除、授权或分享前，清晰展示对象与后果并要求可信本地确认；内容或目标变动即令原确认失效。默认不落盘画面、原声、输入正文及敏感控件值；测试失败即停止操作。

公开社区已有用户反映本想查看状态却误点了同位置“更新”按钮的案例，媒体报道也指出桌面智能体继承了用户的登录态。这两点说明必须核验“此刻该控件具体执行什么动作”，同时隔离可操作的账户与应用范围。[用户误点反馈](https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215) · [Axios](https://www.axios.com/2026/12/19/openai-skydive-security-nightmare)

**隐私取舍。** 本地语音识别能减少原声外传，但云端视觉推理仍可能上传包含敏感信息的截图。API 端点默认的滥用监控日志可能留存最多 30 天（且存在例外），Responses 还另有应用状态留存规则。部署前须逐一核对 `store` 设置、端点政策、组织资格与例外条款，记录实际数据流；若业务要求画面绝不离机，则只能采用经验证的本地路径或拒绝上传。[API 数据控制](https://developers.openai.com/api/docs/guides/your-data)

## 6. 开发与运行成本

下表为自下而上的阶段估算，各阶段均可作为止损点，行间为新增工作量。估算前提是工程师熟悉原生桌面开发与模型集成、优先复用现有组件，且不含从头训练、采购审批或应用商店审核等待时间。

| 阶段 | 人力与周期 | 验收与止损条件 |
|---|---|---|
| ① Windows 可行性验证 | 2 人 × 2 周（4 人周） | 单屏、模拟应用、截图基线、变化帧、强制停止与日志；先证明能安全撤销旧动作 |
| ② 指定流程试用版 | 2–3 人 × 4–6 周（8–18 人周） | 中文语音改口、示教浮层、浏览器与文档、打包、权限与成本统计；通过[测试门槛](./EVALUATION.md)后再扩范围 |
| ③ 双平台有限发布 | 3–5 人 × 8–12 周（24–60 人周） | 增加 macOS、多屏、代码签名更新、故障恢复、隐私检查与回归测试 |
| ④ 全场景性能追平 | 无法可靠估期 | 需要可比原版实验、长期数据与推理资源；前三阶段完成仍不代表性能持平 |

前两阶段串行约需 6–8 周、共 12–22 人周。预算可按团队全成本人周单价乘以上述工作量，再计入设备、代码签名、测试环境与接口费用。若仅面向单平台的少量固定流程，可在第二阶段收尾。

### 一小时 API 费用算例

按调研日美元标准短上下文费率计算，假设无缓存命中、无长上下文溢价。输入与输出均按实际计费 token 计，图像消耗必须依据服务端返回的实际用量折算，不能按帧数直接换算。[API 价格表](https://developers.openai.com/api/docs/pricing) · [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [Decisions](https://developers.openai.com/api/docs/guides/decisions)

| 计费项 | 用量假设 | 费用（美元） |
|---|---|---:|
| Live 持续音视频 | 60 分钟 × \$0.07/分钟（含音频） | 4.20 |
| Terra 规划 | 300 次 ×（3,000 输入 + 200 输出 token），单价每百万 \$1 / \$5 | 1.20 |
| Decisions 可选判断 | 1,200 次 × 500 未缓存输入 token，单价每百万 \$0.10 | 0.06 |
| **组合小计** | 三项同时开启 | **5.46** |

若改为 Live 纯音频（其余假设不变），小计为 \$4.26；若改用本地语音且关闭 Live，另两项合计 \$1.26。若 Terra 频率提高到每秒 1 次且单次用量不变，规划费用升至 \$14.40，搭配持续视频后合计 \$18.66。以上均为算例，未计入其他工具调用、重试、缓存写入、硬件、带宽及税费。实际衡量成本时，应比较“全部尝试总费用 ÷ 验收成功任务数”。

## 7. 最终决策

- **可以立项：** 前提是范围明确限定为用户在场、可控窗口内的桌面协作。首笔投入集中验证中文改口、动态控件误点、停止可靠性及单次成功任务成本。
- **暂不承诺全面对标：** 拿到同条件的原版对照样本后，再按任务族公布成功率、时延分布、误操作率、人工干预频次与成本；缺乏原版样本时，仅声明相对自建基线的改善。
- **暂不从头训练：** 如果本地路径已能稳定执行常见动作而长流程失败率高，优先修结果校验与错误恢复；如果应用响应很快、模型往返占大头，再评估本地视觉动作模型。只有在严格离线需求或实测延迟数据支持时，才为专门训练配置预算。
