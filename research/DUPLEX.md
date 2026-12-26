# 第十五阶段 · Duplex 分支审查与复现

简体中文 | [English](./DUPLEX.en.md) · [项目首页](../README.md) · [实验模块](../openskydive/duplex/)

**结论**　将可独立测试的并发调度、计划校验和离线评测合入主分支。Relay 的默认入口与配置保持不变。[第十四阶段](./RELAY.md)仍是最近一次完成浏览器端到端验证的版本。

## 为什么选择性合入

审查对象为 `research/duplex-stage15-checkpoint-20261226` 的 [9d5f707 快照](https://github.com/XueNianOfficial/OpenSkydive/blob/9d5f70753b5b83642c0891320e2fab1aed2de835/research/DUPLEX_STAGE15_CHECKPOINT_20261226.md)。从 `d7e135e` 算起有 106 个提交，包含与 Relay 和 Atlas 重叠的改动。快照汇集了多条独立研究线。将快照整体合并会同时带入未完成集成验证的原生采集、输入驱动和训练流程。

在独立工作目录中禁用 CUDA 和模型联网，对原样快照的 48 个 `test_duplex*.py` 文件运行 pytest，934 项通过，27 项失败。

| 失败范围 | 数量 | 处理 |
|---|---:|---|
| Windows Graphics Capture 整轮采集 | 17 | 实现与审查时冻结的草案不同，保留原校验并暂缓合入 |
| 采集诊断、计时、脉冲和冻结回放 | 7 | 依赖的源码摘要与预期不符，暂缓合入 |
| 训练与数据分片绑定 | 2 | 训练源码或绑定的草案不匹配，暂缓合入 |
| 旧画面拒绝测试 | 1 | 原测试绕过构造函数，缺少 `seq`。改为正常初始化并保留时间、序号、编码来源和刷新代次断言 |

这些失败中有多项来自同一项前置校验。没有重写冻结摘要，也没有把原分支的测试总数当作主分支的覆盖率。原生客户端、真实桌面输入和采集、数据集与权重均未纳入本次合并。

## 合入内容与修复

- [视觉与语言流](../openskydive/duplex/streams.py)和[异步调度器](../openskydive/duplex/runtime.py)接收外部提供的帧源、推理器与动作适配器。连续视觉区分最新截图与实际编码来源。旧请求被抢占时立即置取消标记，解码线程真正退出后才释放共享模型锁并清除忙碌标记。原默认模式在新增的抢占、重复取消测试上均失败，修复后两种模式均通过。线程如不响应取消，下一次解码需等待。
- 视觉线程出错、帧源故障或关闭后，连续读取拒绝旧缓存。空闲退出时只取消等待下一帧的读取。限频测试等待最后一帧完成编码，避免固定睡眠造成误判。
- 默认使用流式语言路径。`plan_protocol="v3_complete"` 可选用[完整计划](../openskydive/duplex/v3_language_route.py)，在收到完整结果后校验操作和文字来源。[前缀预备](../openskydive/duplex/plan_prep_v3.py)、[计划提交](../openskydive/duplex/plan_commit_gate.py)和[开关状态校验](../openskydive/duplex/toggle_state_gate.py)可独立测试。它们没有全部接入默认执行路径，语法合法也不能保证意图正确。
- [时间线](../openskydive/duplex/evaluate.py)从动作回执统计时间。[配对评分器](../openskydive/duplex/paired_benchmark.py)只处理外部提供的记录。测试使用模拟输入，未验证真实桌面性能或训练模型精度。

## 优先视觉的收益与代价

[原始测量](./duplex_priority.json)来自真实的异步调度代码和 CPU 模拟输入。每组使用相同的 58 帧、10 次变化，模拟编码耗时 4 ms，语言忙碌期常规间隔 50 ms。开启 `priority_vision=True` 后，预测目标附近的变化可提前触发编码，最小间隔 25 ms，另以 100 ms 检查目标区域之外的变化。两轮交换执行顺序。

| 顺序 | 方式 | 检出 | 编码调用 | 已检出变化就绪时间 P50 / P95，ms |
|---|---|---:|---:|---:|
| AB | A 常规 | 4/10 | 10 | 26.99 / 35.43 |
| AB | B 优先 | 10/10 | 17 | 4.70 / 21.92 |
| BA | A 常规 | 6/10 | 11 | 34.34 / 51.26 |
| BA | B 优先 | 10/10 | 17 | 4.82 / 30.59 |

优先模式减少漏检，编码调用合计从 21 次增至 34 次，默认关闭。漏检不参与延迟分位数计算。两轮重复同一序列，不能据此推断真实模型的端到端延迟或任务成功率。[独立刷新测试](./duplex_vision.json)在限频等待和编码期间各注入 100 次动作边界，均未读到旧结果。

## 在 main 复现

按[安装指南](../docs/REPRODUCE.md)准备 Python 环境，使用 `main` 工作副本。以下测试无需模型、GPU 或真实桌面权限。

```powershell
$py = ".\.venv\Scripts\python.exe"
$cases = (Get-ChildItem tests/test_duplex*.py).FullName
& $py -B -m pytest -q --tb=short $cases
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

合入版本的 Duplex 测试连续三轮各通过 302 项。本机启用 `OPENSKYDIVE_CUDA_TEST=1` 并保留已训练产物后，全仓库 421 项通过，其中 119 项属于原有测试。首次安装时部分已有测试会按条件跳过。
