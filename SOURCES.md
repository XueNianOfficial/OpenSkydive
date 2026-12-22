# Skydive 资料索引

简体中文 | [English](./SOURCES.en.md) · [项目首页](./README.md) · [可行性报告](./FEASIBILITY.md) · [首轮对照测试](./EVALUATION.md)

截至 2026-12-21，本索引共收录 59 个来源链接，包含官方同源译文、不同版本的说明文档以及媒体二手报道。

证据采用分层核实：产品行为、部署方式与可调用能力分别以 OpenAI 产品说明、系统卡和 API 文档为准。GitHub 仓库、模型卡与自报评测仅代表项目方披露，许可证按检索当日仓库展示记录；工程选型前须固定提交并单独核查权重、训练数据与依赖许可。媒体报道与社区帖子仅用于发现问题线索，不能用来推断故障率。

本次检索覆盖中英文网页、官方帮助与开发者站、GitHub、Hugging Face、arXiv 全文索引与视频简介，检索词包括 `OpenAI Skydive`、`Skydive API`、`OpenSkydive`、实时桌面智能体、复刻、延迟、`streaming computer use`、`OSWorld 2.1`。已排除跳伞、同名网络分析器、重复转载及未经证实的私有接口传闻。未发现单独披露 Skydive 完整训练或部署细节的论文；下文论文仅供对照参考。

## 产品与发布记录

| 编号 | 资料 | 用途与证据边界 |
|---|---|---|
| P01 | [Meet Skydive](https://openai.com/index/meet-skydive/) | 首发说明、Windows 补记、实时音视频、对照基线与隐私声明 |
| P02 | [认识 Skydive](https://openai.com/zh-Hans-CN/index/meet-skydive/) | 官方中文译文，与 P01 同源 |
| P03 | [GPT-6.1 Terra 系统卡第 10 章](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) | 模型身份、执行环境、两级同步审核、红队测试与已知局限 |
| P04 | [ChatGPT Learn 使用指南](https://learn.chatgpt.com/docs/features/skydive) | 系统版本门槛、快捷键、配置项与屏幕示教 |
| P05 | [Mac 与 Windows 帮助中心](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) | 中止、恢复、麦克风、额度、账户与数据边界（以动态文档核对首发说明） |
| P06 | [假期体验规则](https://help.openai.com/en/articles/20001753-skydive-holiday-promo) | 体验期限、地区范围、席位资格与重置周期 |
| P07 | [OpenAI 社区公告](https://community.openai.com/t/meet-skydive-use-your-computer-at-the-speed-of-thought/1431315) | 首发当日的产品范围记录 |
| P08 | [发布演示](https://www.youtube.com/watch?v=suIHOhNhgao) | OpenAI 官方视频入口（仅核对元数据） |
| P09 | [Introducing Skydive](https://www.youtube.com/watch?v=OA4coY6IbQ4) | 官方短片，简介列出手语字幕、游戏与视频剪辑（仅核对索引和章节） |
| P10 | [Introducing GPT-6.1 Terra](https://openai.com/index/introducing-gpt-6-1-terra/) | 基础模型定位与推理预算，不能当作 Skydive 实测结果 |
| P11 | [Ironclad 合作研究](https://openai.com/index/advancing-computer-use-with-ironclad/) | 专业软件工作流建模与验收的背景资料，无证据表明其为 Skydive 直接依赖 |

## 公开开发接口

| 编号 | 资料 | 用途与证据边界 |
|---|---|---|
| A01 | [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | 输入模态、工具支持、推理档位与费率 |
| A02 | [Computer use 指南](https://developers.openai.com/api/docs/guides/tools-computer-use) | 动作定义、截图回传、隔离环境与人工审核 |
| A03 | [OpenAI CUA 示例](https://github.com/openai/openai-cua-sample-app) | 传统交互对照代码，与 Skydive 客户端不同 |
| A04 | [GPT-Live-1.2 模型卡](https://developers.openai.com/api/docs/models/gpt-live-1.2) | 全双工语音、视频输入与按时长计价 |
| A05 | [GPT-Live 快速入门](https://developers.openai.com/api/docs/guides/live) | 会话前端与后端职责分工 |
| A06 | [WebRTC](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live) | 摄像头与麦克风示例，桌面视频轨道需另行实测 |
| A07 | [Live 委托与工具](https://developers.openai.com/api/docs/guides/live-delegation) | Responses 委托支持 computer use，另有客户端委托模式 |
| A08 | [Decisions](https://developers.openai.com/api/docs/guides/decisions) | 基于文本、图像与 JSON 的有限选项判断（单独计费） |
| A09 | [语音触发 Decisions](https://developers.openai.com/api/docs/guides/decisions-voice) | 转写增量触发、原生委托与会话配置限制 |
| A10 | [Realtime 对话](https://developers.openai.com/api/docs/guides/realtime-conversations) | 备选语音前端，支持注入图像、打断与截断 |
| A11 | [API 数据控制](https://developers.openai.com/api/docs/guides/your-data) | 逐端点核查日志留存、应用状态、例外与零留存资格 |
| A12 | [API 价格表](https://developers.openai.com/api/docs/pricing) | 按模型、上下文长度与服务档位复算费用 |
| A13 | [API 变更日志](https://developers.openai.com/api/docs/changelog) | 追踪工具与公开接口变更 |
| A14 | [GPT-6.3 Astra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | 可用于对比音频、图像与录像分析路径 |

## 开源实现与模型

| 编号 | 资料 | 用途与证据边界 |
|---|---|---|
| G01 | [Valen Team](https://github.com/Valen-Team/open-skydive) | Apache-2.0；跨平台、离线语音、分层审批 |
| G02 | [Valen 中文文档](https://valen-team.github.io/zh-Hans/open-skydive/) | 交互演示、平台包与工作流（演示含合成语音与脚本） |
| G03 | [Valen 分析边界](https://valen-team.github.io/zh-Hans/open-skydive/reference/observations/) | 明确只做静态检查，未观察已登录会话 |
| G04 | [Valen 动作对照](https://valen-team.github.io/zh-Hans/open-skydive/reference/benchmark/) | 五轮文字按钮定位实测与计时排除项 |
| G05 | [Freefall](https://github.com/walidboulanouar/freefall/blob/main/README.md) | MIT；变化帧、规划与决策分离、Windows 预览 |
| G06 | [Freefall 测试说明](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) | 区分模拟计时、真实调用与实验程序干扰 |
| G07 | [ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | Apache-2.0；辅助功能树与画面混合、多步操作 |
| G08 | [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | Apache-2.0；快速执行、深度规划与历史画面 |
| G09 | [DeskDive](https://github.com/lymvista/DeskDive) | MIT / Apache-2.0；Rust 常驻进程、平台适配与本地确认 |
| G10 | [skydive-win](https://github.com/shenwz1986/skydive-win) | Apache-2.0；Valen 衍生版，Windows 屏幕流限速与背压 |
| G11 | [UllrAI](https://github.com/ullrai/OpenSkydive) | Apache-2.0；SwiftUI、AppKit、设备端语音 |
| G12 | [nafisfaysal](https://github.com/nafisfaysal/OpenSkydive) | MIT；Mac 本地模型及多供应商选项 |
| G13 | [Open Dev Society](https://github.com/Open-Dev-Society/OpenSkydive) | AGPL-3.0；Mac、Whisper、词汇表与引导 |
| G14 | [Approximate Labs](https://github.com/approximatelabs/OpenSkydive) | 本地视觉控制研究、测试方法与预览状态 |
| G15 | [OpenSkydive-9B 模型卡](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | 核对 `pre-v0.2`、测试硬件、失败类型与上游授权 |
| G16 | [同卡测试索引](https://openskydive.ai/benchmarks/) | 第三方速度与定位测评入口（样本与 OSWorld 不同） |
| G17 | [同名项目索引](https://openskydive.ai/which-openskydive/) | 同名开源项目目录（维护者同时也是模型开发者） |

## 评测基准、相关论文与系统接口

| 编号 | 资料 | 用途与证据边界 |
|---|---|---|
| B01 | [OSWorld 项目页](https://osworld-v2.xlang.ai/) | 任务背景与轨迹展示（页面标题仍标 2.0） |
| B02 | [OSWorld-V2 仓库](https://github.com/xlang-ai/OSWorld-V2) | 核查 2.1 版本绑定与运行环境 |
| B03 | [2.1 评测指南](https://github.com/xlang-ai/OSWorld-V2/blob/main/docs/PUBLIC_EVALUATION_GUIDELINE_v2.1.md) | 任务访问、测试资产与自托管网站依赖 |
| B04 | [Realtime-Bench](https://arxiv.org/abs/2610.22155) | 在动态环境下将动作时机纳入成败判定 |
| B05 | [Qwen-UI-Agent](https://arxiv.org/abs/2607.28227) | 跨平台与长程任务研究 |
| B06 | [UI-TARS-2](https://arxiv.org/abs/2509.02544) | 多轮强化学习 GUI 智能体研究 |
| S01 | [Windows 屏幕捕获](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) | 窗口或显示器选取及帧捕获接口 |
| S02 | [Windows UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiauto-win32) | 控件树读取、操作与状态验收 |
| S03 | [Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) | 输入注入接口与完整性级别限制 |
| S04 | [Apple ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-in-macos) | macOS 屏幕采集接口索引 |
| S05 | [Apple CGEvent](https://developer.apple.com/documentation/coregraphics/cgevent/post(tap:)) | macOS 输入事件注入接口索引 |

## 媒体报道与单例反馈

| 编号 | 资料 | 用途与证据边界 |
|---|---|---|
| E01 | [Reuters（经 Fidelity 转载）](https://www.fidelity.com/news/article/company-news/202612151744RTRSNEWSCOMBINED_L6N47Q15N_1) | 发布背景与产品解读 |
| E02 | [R&D World](https://www.rdworldonline.com/openai-skydive-computer-use-arc-agi-captcha/) | 汇总发布后的实测与速度说法 |
| E03 | [LATENT](https://latent.tokyo/en/articles/2026-12-16-openai-skydive-computer-use-response-time-cost) | 明确列出点击耗时倒算所依赖的假设 |
| E04 | [Axios](https://www.axios.com/2026/12/19/openai-skydive-security-nightmare) | 已登录身份带来的企业安全风险（记者测试范围有限） |
| E05 | [用户误点反馈](https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215) | 同位置控件替换与提前动作的个案记录 |
| E06 | [社区 API 提案](https://community.openai.com/t/feature-request-skydive-api-sdk-for-autonomous-ai-agents/1442783) | 开发者需求记录，不含官方可用性承诺 |
