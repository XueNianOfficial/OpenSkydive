# OpenSkydive

**用中文给出目标，让本地模型看着屏幕一步步操作。** OpenSkydive 是一个独立的桌面智能体研究项目。它研究模型怎样在操作过程中接收新指令、记住跨窗口信息，以及在点错之前停下来。

[下载离线演示](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [底层原理](./docs/INTERNALS.md) · [本地复现](./docs/REPRODUCE.md) · [实验数据](./research/ATLAS.md) · **[在爱发电赞助项目](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)**

![Atlas 的回放界面。左侧是随操作重排的无文字图标，右侧是语言计划、写入权重与单步耗时。](./docs/atlas.png)

## 先看一次真实实验

下载并解压演示包，打开 `index.html`，选择「环形菜单 → 更新与保留常用工具」。不需要 Python、显卡或模型权重。

1. 模型打开相机，收到“把这个设为常用”，保存刚才点击处的视觉特征。
2. 它打开邮件，用户要求更换常用项，记忆跟着更新。
3. 它又打开主页，这次用户说“不要把这个设成常用项”。模型给出的写入权重只有 0.003。
4. 再次要求“打开常用项”时，模型在已经重排的图标中找到了邮件。

切换到「快捷栏 → 未完成」可查看漏检。展开原始输出能看到各位置的注意力分数、翻页判断和具体耗时。演示全部来自隔离测试页面，不会控制你的桌面。

## 第十三阶段 · Atlas

| 问题 | 实测结果 | 证据 |
|---|---|---|
| 当场听到新指令，能否执行？ | 12 条新指令的计划顺序全部正确，轻量路径完成 11/12 | [现场记录](./research/atlas_fresh.json) |
| 换一种布局还能找到目标吗？ | 三种布局共通过 89/90 次回归测试，含 9 次应当停止的试验 | [逐步轨迹](./research/atlas_results.json) |
| 能否放弃旧动作、保留有效记忆？ | 改口与记忆更新共 6/6，独立的记忆门测试正确理解 8/10 种说法 | [模块消融](./research/atlas_audit.json) |
| 视觉定位有多快？ | RTX 5090 上视觉决策 P50 为 1.20 ms，P95 为 2.86 ms，完整操作周期 P50 为 37.84 ms | [口径与边界](./research/ATLAS.md) |

**1.20 ms 只覆盖已经有计划之后的视觉决策。** 现场新指令的规划中位数为 1.33 秒。两条漏检在单独的 Qwen 视觉复查中都成功了，首次复查约 2.08 秒。复查结果没有回填进上表。[失败复查原始记录](./research/atlas_recovery.json)

Atlas 支持 12 种已知工具和两页模拟面板。它可以处理未见过的布局，尚未验证任意桌面应用。项目围绕公开资料中的 Skydive 能力开展独立实验，与 OpenAI 没有隶属关系，未使用其内部代码或模型权重。

## 在本地试一试

已验证的环境为 Windows x64、Python 3.12、NVIDIA CUDA 和 Microsoft Edge。仓库提供源码、训练方法和评测记录。请先按[从空目录复现](./docs/REPRODUCE.md)下载固定版本的 Qwen3.5-4B、准备特征并训练新增层。完成后运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m openskydive.atlas --show --interactive
```

可以依次输入“打开相机”“@请把刚打开的工具设为常用”“先去主页，再打开常用项”。`@` 表示这句话描述一次记忆更新请求。模型决定要写入多少。空行退出。

## 按研究问题阅读

| 研究方向 | 对应阶段 |
|---|---|
| 中文规划、全屏视觉蒸馏和记忆更新 | [13 · Atlas](./research/ATLAS.md) |
| 异步采集、无固定槽对象记忆和鼠标键盘事件 | [12 · Studio](./research/STUDIO.md) · [11 · Continuum](./research/CONTINUUM.md) |
| 视觉策略、随机窗口和跨窗口读取 | [10 · Motor](./research/MOTOR.md) · [9 · Grounding](./research/GROUNDING.md) · [8 · Pilot](./research/PILOT.md) |
| 虚拟桌面和动作结果预测 | [7 · 云港](./research/DESKTOP.md) · [6 · 预测与纠错](./research/PREDICTIVE.md) |
| 流式指令与循环模型 | [5 · 流式推理](./research/STREAMING.md) · [4 · 记忆消融](./research/RECURRENT.md) |
| 像素建图、重规划和最初原型 | [3 · 像素建图](./research/PIXELS.md) · [2 · 路线规划](./research/ROUTES.md) · [1 · 初始评测](./EVALUATION.md) |

更多资料见[初始可行性调研](./FEASIBILITY.md)、[资料索引](./SOURCES.md)和[早期开发记录](./DEVELOPMENT.md)。不同阶段使用不同任务和计时边界，不宜把各阶段的延迟直接排成一张排行榜。

## 支持 OpenSkydive

如果这些实验对你有用，欢迎点一个 **Star**，或[通过爱发电赞助 OpenSkydive](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link)，帮助我们在显存更小的显卡上训练和测试模型。

如果你能提供 GPU 时长、测试设备或复现结果，欢迎查看[实验计划与支持方式](./SPONSORS.md)，或[提交合作意向](https://github.com/XueNianOfficial/OpenSkydive/issues/new?template=sponsorship.md)。
