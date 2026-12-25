# OpenSkydive

简体中文 | [English](./README.en.md)

[![Stage 14 · Relay](https://img.shields.io/badge/Stage_14-Relay-1f6feb?style=flat-square)](./research/RELAY.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square)](./pyproject.toml)
[![PyTorch 2.12.1+cu132](https://img.shields.io/badge/PyTorch-2.12.1%2Bcu132-ee4c2c?style=flat-square)](./pyproject.toml)
[![Backbone Qwen3.5-4B](https://img.shields.io/badge/Backbone-Qwen3.5--4B-6f42c1?style=flat-square)](./research/backbone.json)

用中文给出目标，让本地模型看着屏幕一步步操作。OpenSkydive 是一个独立的桌面智能体研究项目，重点研究三个问题：模型如何在执行中途接收新指令、如何跨窗口保留并更新记忆，以及如何在点错之前停下来。

[下载 Atlas 回放](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [底层原理](./docs/INTERNALS.md) · [本地复现](./docs/REPRODUCE.md) · [实验数据](./research/ATLAS.md) · [在爱发电赞助项目](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)

## 第十四阶段 · Relay

[架构、消融和复现](./research/RELAY.md) · [178 条浏览器轨迹](./research/relay_results.json) · [配对复核](./research/relay_audit.json)

双页虚拟桌面支持连续读屏、中文流式规划和键鼠操作。模型核对前台窗口及便签保存结果，在 28 项任务中最终完成 28 项，其中 10 次改口全部通过。按全程无误开窗口、无错误写入的严格标准通过 23 项。本轮串行对照的端到端中位延迟更低。

![Relay 浏览器画面、验证分数和并行时间线](./docs/relay.png)

### 第十三阶段 · Atlas 离线演示

![Atlas 的回放界面。左侧是随操作重排的无文字图标，右侧是语言计划、写入权重与单步耗时。](./docs/atlas.png)

## 先看一次真实实验

下载并解压离线演示包，直接打开根目录下的 `index.html`，选择「环形菜单 → 更新与保留常用工具」。查看回放不需要 Python、显卡或模型权重。

1. 模型打开相机后，收到“把这个设为常用”，记下刚才点击处的视觉特征。
2. 接着打开邮件，用户要求更换常用项，记忆随新特征更新。
3. 再打开主页，用户这次说“不要把这个设成常用项”，模型给出的写入权重只有 0.003。
4. 最后要求“打开常用项”时，模型在已经重排的图标中找回了邮件。

切换到「快捷栏 → 未完成」可查看漏检样例。展开原始输出面板可以看到各位置的注意力分数、翻页判断和具体耗时。所有演示均来自隔离测试页面，不会控制你的桌面。

## 第十三阶段 · Atlas

| 研究问题 | 实测结果 | 证据 |
|---|---|---|
| 当场听到指令，能否规划并执行？ | 12 条指令现场重新生成计划，轻量路径通过 12/12。规划 P50 为 664 ms | [现场记录](./research/atlas_fresh.json) |
| 换一种布局还能找到目标吗？ | 30 个预生成计划各测三种布局，通过 90/90，含 9 次预期停止 | [逐步轨迹](./research/atlas_results.json) |
| 能否放弃旧动作、保留有效记忆？ | 改口与更新测试 6/6，记忆门判对 10/10 条说法，包含视觉检索的组合测试通过 1,439/1,440 | [模块消融](./research/atlas_audit.json) |
| 视觉定位有多快？ | RTX 5090 上视觉决策 P50 为 1.27 ms，P95 为 2.86 ms，完整操作周期 P50 为 42.01 ms | [口径与边界](./research/ATLAS.md) |

**计时从不同位置开始。** 视觉决策已有计划和画面。完整周期还包含等帧、调度、点击和重绘，未计入规划。离线演示保留了 [stage-13 首发版本](https://github.com/XueNianOfficial/OpenSkydive/tree/stage-13) 的失败案例。上述题目已经反复用于开发，分数仅代表固定任务集。

Atlas 目前覆盖 12 种已知工具和两页模拟面板，能处理未见过的布局，但尚未在任意桌面应用上验证。本项目围绕公开资料中披露的 Skydive 能力开展独立实验，与 OpenAI 没有隶属关系，未使用其内部代码或模型权重。

## 在本地试一试

已验证环境为 Windows x64、Python 3.12、NVIDIA CUDA 与 Microsoft Edge。仓库包含源码、训练脚本和评测记录。请先按[从空目录复现](./docs/REPRODUCE.md)下载固定版本的 `Qwen3.5-4B`、准备特征并训练新增层，再运行交互入口：

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas --show --interactive
```

运行后可依次输入“打开相机”、“@请把刚打开的工具设为常用”、“先去主页，再打开常用项”。前缀 `@` 表示这条话是一次记忆更新请求，具体写入多少由模型决定。输入空行即可退出。

## 按研究问题阅读

| 阶段 | 研究方向 | 详细报告 |
|---|---|---|
| 13 | 中文规划、全屏视觉蒸馏与可学习记忆更新 | [Atlas](./research/ATLAS.md) · [底层原理](./docs/INTERNALS.md) · [本地复现](./docs/REPRODUCE.md) |
| 11–12 | 异步采集、无固定槽对象记忆与真实键鼠事件 | [12 · Studio](./research/STUDIO.md) · [11 · Continuum](./research/CONTINUUM.md) |
| 8–10 | 单步视觉策略、随机窗口布局与跨窗口读取 | [10 · Motor](./research/MOTOR.md) · [9 · Grounding](./research/GROUNDING.md) · [8 · Pilot](./research/PILOT.md) |
| 6–7 | 云港虚拟桌面与动作结果预测纠错 | [7 · 云港桌面](./research/DESKTOP.md) · [6 · 预测与纠错](./research/PREDICTIVE.md) |
| 4–5 | 流式中文指令、提前退出与循环记忆消融 | [5 · 流式推理](./research/STREAMING.md) · [4 · 记忆消融](./research/RECURRENT.md) |
| 1–3 | 像素建图、跨步重规划与 Qwen3.5-4B 初始原型 | [3 · 像素建图](./research/PIXELS.md) · [2 · 路线规划](./research/ROUTES.md) · [1 · 初始原型与开发记录](./DEVELOPMENT.md) |

立项与设计文档见[初始可行性调研](./FEASIBILITY.md)、[首轮对照测试设计](./EVALUATION.md)、[架构研究与 CPU 探针](./research/ARCHITECTURE.md)和[资料索引](./SOURCES.md)。

> [!NOTE]
> 各阶段采用的任务、画面尺寸、动作空间与计时边界并不相同，不宜直接把不同阶段的延迟数字排成一张排行榜。

## 支持 OpenSkydive

如果这些实验对你有帮助，欢迎为仓库点一个 Star，或[通过爱发电赞助 OpenSkydive](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)，支持我们在显存更小的显卡上继续训练和测试模型。

如果你能提供 GPU 时长、不同硬件的测试设备或复现记录，请查看[实验计划与支持方式](./SPONSORS.md)，或[提交合作意向](https://github.com/XueNianOfficial/OpenSkydive/issues/new?template=sponsorship.md)。
