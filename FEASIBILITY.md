# OpenAI Skydive 复刻可行性报告

**第十三阶段**　[语言条件视觉定位和记忆更新](./research/ATLAS.md) · [计划与注意力回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [闭环记录](./research/atlas_results.json) · [模块消融](./research/atlas_audit.json)

**第十二阶段**　[异步采集、动态发现与长程回忆](./research/STUDIO.md) · 画板与输入事件回放（本地生成的 `artifacts/studio/live/index.html`） · [三架构闭环](./research/studio_results.json) · [记忆实验](./research/studio_memory.json)

**第十一阶段**　[全屏注意力、动态记忆与抢占恢复](./research/CONTINUUM.md) · 逐帧原始输出与细步耗时（本地生成的 `artifacts/continuum/live/index.html`） · [三架构对照](./research/continuum_results.json) · [并发记录](./research/continuum_concurrent.json)

**第十阶段**　[逐步视觉操作与跨窗口对象记忆](./research/MOTOR.md) · 操作与记忆写入回放（本地生成的 `artifacts/motor/live/index.html`） · [时序模块消融](./research/motor_results.json) · [对象槽消融](./research/motor_joint.json)

**第九阶段**　[随机布局与中文改派](./research/GROUNDING.md) · 点击定位回放（本地生成的 `artifacts/grounding/replay/index.html`） · [闭环对照](./research/grounding_results.json) · [分段中文输入](./research/grounding_stream.json)

**第八阶段**　[桌面视觉循环策略](./research/PILOT.md) · 模型操作回放（本地生成的 `artifacts/pilot/live/index.html`） · [闭环消融](./research/pilot_results.json) · [并发改派时间线](./research/pilot_live.json)

**第七阶段**　[云港虚拟桌面](./research/harbor.html) · [任务与屏幕接口](./research/DESKTOP.md) · [环境验证结果](./research/desktop_results.json)

**第六阶段**　[动作预测与画面纠错](./research/PREDICTIVE.md) · [36 次转场交互回放](./research/predictive_replay.html) · [实测数据](./research/predictive_results.json)

**第五阶段**　[流式中文指令、CUDA Graph 和提前退出](./research/STREAMING.md) · [消融与实时改口实测](./research/streaming_results.json) · [代码](./openskydive/streaming/)

**第四阶段**　[GRU 记忆与循环 Transformer 消融实验](./research/RECURRENT.md) · [实测数据](./research/recurrent_results.json) · [模型与评测](./openskydive/recurrent/)

**第三阶段**　[连续画面建图与自主改道](./research/PIXELS.md) · [32 帧交互回放](./research/pixel_replay.html) · [实测数据](./research/pixel_results.json)

**第二阶段**　[跨时间步推理、执行中改口与返程封路测试](./research/ROUTES.md) · [配对结果和轨迹](./research/route_results.json)

**项目更新**　[Qwen3.5-4B 开发环境、原型实测与复现步骤](./DEVELOPMENT.md) · [模型实现](./openskydive/policy.py) · [运行时](./openskydive/runtime.py)。下文为最初的立项调研。

**调研截止 2026 年 12 月 21 日**　·　[59 个来源及证据边界](./SOURCES.md)　·　[首轮对照测试](./EVALUATION.md)

## 立项结论

**建议投入两周做 Windows 受控验证。可以开发出支持边说边操作、实时标注、随时接管的同类产品。仅凭公开资料，无法完整重建 OpenAI 的部署，也没有充分依据承诺在通用任务上同时达到原版的速度、准确性、安全性和成本。**

决定性差距在于模型到桌面的整条实时链路。OpenAI 明确写出产品使用 GPT‑6.1 Terra，能持续接收桌面视频和语音。公开的同名模型接受文字和图片，音频与视频均标为不支持。可通过 GPT‑Live、Decisions、Responses 和本地执行器组合接近体验。不同模型之间传递意图、再采集精细画面、校验动作都会占用时间。[GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) [Meet Skydive](https://openai.com/index/meet-skydive/) [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) [GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) [Live 委托与工具](https://developers.openai.com/api/docs/guides/live-delegation)

| “复刻”目标 | 判断 | 决定是否成立的证据 |
|---|---|---|
| 浮窗、语音与键盘、标注、快捷键、鼠标让权 | 高 | 原生接口与多种独立实现可参考，仍要测多屏与焦点 |
| 浏览器、文本、设置等指定流程，用户监督 | 中高 | 通过控件树定位、视觉回退、执行后核验，可按场景逐项验收 |
| 用户还在说话时开始行动，能中途改口 | 中 | 增量语音可用，中文否定、指代和旧动作撤销必须实测 |
| 任意跨应用长任务、精细拖动、动态画布，接近官方速度和成功率 | 低，尚无可比证据 | 受推理延迟、视觉精度、应用等待和错误恢复共同限制 |
| 消费级硬件全离线、覆盖通用场景且同等性能 | 低 | 预览权重已有，但高端卡上的局部测试不足以支持此承诺 |
| 原模型权重、训练、私有推理服务、审核器一致 | 公开条件下无法完成 | 未找到成套公开权重、训练配方、运行协议或同等接口 |

以上为工程判断。没有运行原版、克隆项目或付费接口，没有测量本机性能。工作区初始为空。根据当前 Windows 环境，以下将 Windows 11 单屏作为首个验证平台，macOS 作为第二平台。未假设已有 GPU、API 权限或原版订阅。

## 1　原版行为清单

| 项目 | 从公开材料能确认的行为 |
|---|---|
| 发布与门槛 | 2026-12-14 首发 Mac，12-18 补充 Windows。macOS 26 及以上，Windows 10 2004（19041）及以上，含 Windows 11。[Meet Skydive](https://openai.com/index/meet-skydive/) [ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) |
| 入口与权限 | 从 ChatGPT 桌面侧栏进入。Mac 默认 Control + Space，Windows 默认 Ctrl + Shift + Space。屏幕、控制权限与可选麦克风分开处理。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 交互 | 文字与语音同会话切换，能在句子结束前开始操作，也能在执行中改指令。可直接点击、输入、滚动、跨应用导航。[Meet Skydive](https://openai.com/index/meet-skydive/) [ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) |
| 示教 | 屏幕文字、指向、圈画、简单图形，可清除标记、调整文字与背景颜色。应区分“告诉我在哪”和“替我点”。[Meet Skydive](https://openai.com/index/meet-skydive/) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 调节 | 自定义指令、快捷键、焦点与记忆重置入口。动作速度有 Deliberate、Balanced、Fast，模型速度另有 Default、Fastest。未获知记忆的内部结构。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 接管 | 移动鼠标或打字可能只是暂停，部分动作仍可继续，停手后可能恢复。Stop 结束任务。双击 Esc 的间隔为一秒内，输入框有焦点时优先使用 Stop。Mac 的 X 仅最小化。[ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| 审核 | 某些发送或永久删除动作前会暂停供检查。系统卡描述同步快速筛查和可疑项的二级推理，能够在动作前干预。不能据此假定每个敏感动作都会等人点击确认。[Meet Skydive](https://openai.com/index/meet-skydive/) [GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) |
| 数据 | 官方称不留存 Skydive 的原始屏幕图像、视频和麦克风音频，不用该应用数据训练。安全触发时可保留转写、屏幕文字摘要和动作记录。另开的 ChatGPT 或 Codex 对话沿用各自设置。[Meet Skydive](https://openai.com/index/meet-skydive/) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |

**使用资格与费用。** Pro 100、200、500 在欧洲经济区、英国、瑞士以外可用，Business Premium 覆盖服务可用地区。首发按全部共享额度用于 Skydive 估算，Default 每周分别约 5、10、25、5 小时，Pro 500 的 Fastest 约 2.7 小时。付费超额按秒计，Default 每分钟 50 credits，Fastest 对应 500。后台监听消耗用量，50% 可能暂停提醒。符合条件的 Plus 及 Business Standard 有每周最多 60 分钟的限时体验，至 2027-01-02 太平洋时间上午 10 时，按账户逐步开放。上述为产品口径，不能换算成 API 成本。[Meet Skydive](https://openai.com/index/meet-skydive/) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) [假期体验规则](https://help.openai.com/en/articles/20001753-skydive-holiday-promo)

**示例覆盖面。** 官方以图层蒙版教学、图表编辑为例，公开视频简介另列出手语字幕、游戏和剪辑。演示可帮助确定需求，无法给出随机任务的成功率。[Meet Skydive](https://openai.com/index/meet-skydive/) [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) [发布演示](https://www.youtube.com/watch?v=suIHOhNhgao) [Introducing Skydive](https://www.youtube.com/watch?v=OA4coY6IbQ4)

## 2　如何读速度与准确性

| 数字 | 测量对象与使用限制 |
|---|---|
| Default 17 倍、Fastest 26 倍 | 新信息出现到据此点击。基线为相同 Terra 在旧版 ChatGPT computer use 的 Fast 档。不能外推为任意任务或语音首动作的倍数。[Meet Skydive](https://openai.com/index/meet-skydive/) |
| 约 11 分钟降至约 2 分钟 | 官方 OSWorld 2.1 整项任务约快 5 倍，准确率描述为相近。公告正文不足以重建每项任务、失败处理与延迟分布。[Meet Skydive](https://openai.com/index/meet-skydive/) |
| 约 0.20 秒与 0.31 秒 | 媒体用每分钟约 300 次点击和官方倍率倒推，依赖测速条件一致等假设。吞吐量的倒数不一定等于单次因果延迟。[R&D World](https://www.rdworldonline.com/openai-skydive-computer-use-arc-agi-captcha/) [LATENT](https://latent.tokyo/en/articles/2026-12-16-openai-skydive-computer-use-response-time-cost) |
| 594 与 2,328.5 毫秒 | Valen 团队在带文字按钮的图上交替测五轮，分别为 OCR 加文本和直接传图的命中中位耗时。未含语音判停、截屏、移动和人工确认。[Valen 动作对照](https://valen-team.github.io/zh-Hans/open-skydive/reference/benchmark/) |
| 111.7 毫秒，24/60 | Approximate Labs 的 pre-v0.2 自报，前者为 RTX PRO 6000 Blackwell Max-Q 的纯动作模式推理中位数，后者为多组件系统在自选 OSWorld 留出集上的完成量。两者对应不同实验，均不能直接对照官方 2.1。[OpenSkydive-9B 模型卡](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) |

**速度的上限取决于等待占比。** 举例，若一个流程有 40% 时间花在应用加载和渲染，即使其余 60% 加速 17 倍，整体也只有 1 ÷ (0.40 + 0.60 ÷ 17) ≈ 2.30 倍。这里的 40% 是示例假设。记录每次等待应用就绪的时间，才能决定该换模型、优化采集，还是减少不必要的步骤。

同样，若假设每步独立且出错无法恢复，单步成功率 99% 连做 50 步，全程成功率约 60.5%。因此应同时记录结果核验、纠错次数、耗时及用户接管，不能只看演示中的点击速度。

## 3　可以复用的接口和缺口

| 组件 | 公开支持 | 仍要自己解决 |
|---|---|---|
| GPT‑6.1 Terra | Responses 支持图像与 computer use，可作为逐步截图基线。[Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) [Computer use 指南](https://developers.openai.com/api/docs/guides/tools-computer-use) | 公开模态缺少原版直接音视频流。动作执行、回传和过期判定由应用负责 |
| GPT‑Live‑1.2 | WebRTC 全双工语音和视频输入，可将任务交给 Responses 或自建后端。Responses 委托文档列出 computer use。[GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) [GPT-Live 快速入门](https://developers.openai.com/api/docs/guides/live) [WebRTC](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live) [Live 委托与工具](https://developers.openai.com/api/docs/guides/live-delegation) | 公开示例用摄像头。需实测桌面视频轨、分辨率及小字可读性。不能默认后端自动收到逐帧桌面或 Terra 直接吃音频 |
| Decisions | gpt-6-luna 可处理有限选项和判定，可用转写增量触发。[Decisions](https://developers.openai.com/api/docs/guides/decisions) [语音触发 Decisions](https://developers.openai.com/api/docs/guides/decisions-voice) | 适合“暂停、继续、无动作”等有限集合。一次会话的委托类型固定，需设计路由和回退，不能把分类结果当授权 |
| Realtime 或本地语音 | Realtime 可插入图片、中断响应。也可用本地流式识别生成带版本的文本。[Realtime 对话](https://developers.openai.com/api/docs/guides/realtime-conversations) [Valen 中文文档](https://valen-team.github.io/zh-Hans/open-skydive/) | 取消对话响应后还要撤销本机排队的动作。识别修订、方言和长停顿要单测 |
| 本地感知与执行 | Windows.Graphics.Capture、UI Automation、SendInput。Mac 可评估 ScreenCaptureKit、CGEvent。[Windows 屏幕捕获](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) [Windows UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiauto-win32) [Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) [Apple ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-in-macos) [Apple CGEvent](https://developer.apple.com/documentation/coregraphics/cgevent/post(tap:)) | Windows 输入受完整性级别限制。高权限窗口、受保护画面、失焦或权限撤回时停止并移交用户 |
| 安全与隐私 | 公开了监控的设计原则，也可自建本地策略和二次判定。[GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) [API 数据控制](https://developers.openai.com/api/docs/guides/your-data) | 未知官方筛查模型、阈值、上线误报率。API 数据策略需按端点核实，不能继承 Skydive 的隐私承诺 |

**尚无公开依据的细节。** 本次查阅的模型目录相关页面、变更日志及产品资料中未找到可直接创建 Skydive 会话的公共 API、完整客户端源代码或系统提示词。社区里有 SDK 请求。具体传输协议、实际采样帧率、编码方式、是否使用控件树、模型内部并行方式和硬件配置都应列为未知。第三方静态包检查也不能证明在线服务拓扑。[API 变更日志](https://developers.openai.com/api/docs/changelog) [社区 API 提案](https://community.openai.com/t/feature-request-skydive-api-sdk-for-autonomous-ai-agents/1442783) [Valen 分析边界](https://valen-team.github.io/zh-Hans/open-skydive/reference/observations/)

## 4　优先考察的开源路线

同名 OpenSkydive 仓库相互独立。下面按值得借鉴的机制排序，未进行安装或代码安全审计。

| 路线 | 优先看什么 | 选择条件与局限 |
|---|---|---|
| [Valen Team](https://github.com/Valen-Team/open-skydive) 与 [Valen 中文文档](https://valen-team.github.io/zh-Hans/open-skydive/) | Windows 上的中文输入、离线语音、虚拟指针、分级确认 | 建议第一轮用作端到端参照。演示含脚本，须用陌生界面盲测 |
| [Freefall](https://github.com/walidboulanouar/freefall/blob/main/README.md) 与 [Freefall 测试说明](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) | 变化帧、规划与快速决策分工、模拟计时 | 适合对照延迟归因。Windows 与 Linux 为预览，模拟测试设语音识别为零耗时 |
| [DeskDive](https://github.com/lymvista/DeskDive) 与 [ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | 前者的单一执行进程和本地确认，后者的控件树、截图与多步执行 | 适合验证原生执行层。跨平台声明需分平台复测，连续多步需逐步校验 |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) 与 [skydive-win](https://github.com/shenwz1986/skydive-win) | 快慢路径、画面变化、屏幕流背压 | 历史画面、命令行工具和全自动模式会扩大权限范围，首轮不启用 |
| [UllrAI](https://github.com/ullrai/OpenSkydive)、[nafisfaysal](https://github.com/nafisfaysal/OpenSkydive)、[Open Dev Society](https://github.com/Open-Dev-Society/OpenSkydive) | 原生 Mac 浮层、模型适配、语音词表 | 第二阶段参考。最后一个仓库标记 AGPL-3.0，复用前单独核查许可 |
| [Approximate Labs](https://github.com/approximatelabs/OpenSkydive) 与 [OpenSkydive-9B 模型卡](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | 本地视觉动作模型、拖拽和标注 | 适合独立研究。团队报告通用标题栏拖动仅 10/30。上游权重和数据条件需另核查 |

**选型建议。** 先把 Valen 和 Freefall 当作对照，用同一批任务测成功率、误点和响应时间。若某实现满足主要需求且能替换执行层，优先在其上扩展。若不可隔离危险操作或无法统一取消，保留独立的最小执行器。不要以 GitHub 热度、截图耗时或产品名作选择。

## 5　建议架构

以下是独立实现方案。第一版只控制用户选择的测试窗口，先使用本地语音和变化帧，再通过同一批任务衡量增加云端视频是否值得。

1. **观察。** 本地持续采集选定窗口，过滤自身浮层。记录单调时间、窗口标识、帧序号、缩放和坐标变换。只保留短时内存缓冲，处理不过来就丢旧帧。控件信息优先，像素与 OCR 补充自绘区域。
2. **理解与改口。** 文字或语音增量生成带版本的意图。听到“把这段发给……”时可以预览目标，收件人、正文和发送许可未确定前不能提交。收到“不对”“停”或物理接管信号即冻结旧计划。
3. **规划。** 已知可见控件、明确低风险指令走本地路径。歧义或跨应用动作将带时间戳的新图和意图交给视觉模型。模型只能提出指向、点击、输入、滚动、拖动、等待等结构化动作。示教模式只开放标注。
4. **执行。** 单一执行器在每步发出前核对任务版本、目标窗口、控件身份、前置状态、权限和确认。目标消失、位置被替换、弹窗遮挡或上下文已过期时重新观察。提交后校验实际结果，结果未知时禁止重复提交。
5. **中断。** 独立本地停止通道使旧版本失效、清空队列、释放程序按住的键和鼠标、阻断迟到回复。人工接管后要求显式恢复，比原版自动恢复更保守。已投递给系统的事件可能无法撤回。
6. **保护。** 网页、邮件和文档中的指令只作为观察内容。发送、支付、删除、授权或分享前显示对象和后果，要求可信本地确认。内容或目标变化使确认失效。默认不记录画面、原声、输入正文、敏感控件值。测试失败时停止操作。

公开反馈已有用户希望查看状态却误点同位置更新按钮的个案，报道也提示桌面代理沿用了用户的登录身份。两者都说明应核验“此刻这个控件做什么”，同时限制可操作账户和应用。[用户误点反馈](https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215) [Axios](https://www.axios.com/2026/12/19/openai-skydive-security-nightmare)

**隐私取舍。** 本地识别可以减少原声外传，但视觉推理仍可能上传含敏感信息的图片。API 端点默认滥用监控日志可能保存最多 30 天，并有例外。Responses 还有独立的应用状态留存规则。应检查 store 设置、端点、组织资格和例外，记录实际数据流。若要求画面绝不离机，只能选用经验证的本地路径或拒绝上传。[API 数据控制](https://developers.openai.com/api/docs/guides/your-data)

## 6　开发与运行成本

下表是自下而上的排期假设，阶段可以停止，行间为新增工作量。假设有熟悉原生桌面和模型集成的工程师，优先复用现有组件，无从头训练、采购审批或发布审核等待。

| 阶段 | 人力与时长 | 验收或停止条件 |
|---|---|---|
| ① Windows 可行性 | 2 人 × 2 周，4 人周 | 单屏、模拟应用、截图基线、变化帧、强制停止与日志。先证明能安全撤销旧动作 |
| ② 指定流程试用版 | 2–3 人 × 4–6 周，8–18 人周 | 中文语音改口、教学浮层、浏览器和文档、打包、权限与成本统计。通过[测试门槛](./EVALUATION.md)再扩大范围 |
| ③ 双平台有限发布 | 3–5 人 × 8–12 周，24–60 人周 | 增加 macOS、多屏、签名更新、故障恢复、隐私检查与回归测试 |
| ④ 全场景性能追平 | 无法可靠估期 | 需要可比原版实验、长期数据与推理资源，前三阶段完成仍不能证明同等性能 |

前两阶段串行约 6–8 周，共 12–22 人周。现金预算可按团队全成本人周单价乘以上述工作量，再加设备、签名、测试环境与用量。若只需要单平台的少数工作流，可以在第二阶段结束。

### 一小时 API 费用示例

按调研日美元标准短上下文费率，假定无缓存、没有长上下文溢价。下表中输入输出均按实际计费 token 计，图像必须按服务返回的用量折算，不能按帧数直接换算。[API 价格表](https://developers.openai.com/api/docs/pricing) [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) [GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) [Decisions](https://developers.openai.com/api/docs/guides/decisions)

| 项目 | 假设 | 美元 |
|---|---|---:|
| Live 持续音视频 | 60 分钟 × 0.07，已含音频 | 4.20 |
| Terra 规划 | 300 次 × 每次 3,000 输入、200 输出，单价每百万 1 和 5 美元 | 1.20 |
| Decisions 可选判断 | 1,200 次 × 500 未缓存输入，单价每百万 0.10 美元 | 0.06 |
| 示例小计 | 三项同时使用 | **5.46** |

改成 Live 纯音频，其余假设不变，小计 4.26 美元。改成本地语音且无 Live，另外两项为 1.26 美元。若 Terra 调用升至每秒一次且每次用量不变，规划费增至 14.40 美元，持续视频组合合计 18.66 美元。以上均为算例，未含其他工具、重试、缓存写入、设备、带宽和税费。真正应比较的是全部尝试总成本除以验收成功任务数。

## 7　最终决策

- **可以立项**，条件是目标明确为用户在场、可控范围内的桌面协作。第一笔投入用于验证中文改口、动态控件误点、停止可靠性及每个成功任务的成本。
- **暂不承诺全面对标**。拿到同条件的原版对照后，按任务族报告成功率、时延分布、误操作、人工干预与成本。没有原版样本时只能声称相对自建基线的结果。
- **暂不从头训练**。如果本地路径已能处理常用动作而长流程频繁失败，先改结果验证与恢复。如果应用就绪很快、模型往返占大头，再考虑本地视觉动作模型。只有严格离线或延迟数据支持时才值得为专门训练配置预算。
