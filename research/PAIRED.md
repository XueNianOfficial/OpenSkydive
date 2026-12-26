# Duplex 视觉调度 · Relay 配对实验

简体中文 | [English](./PAIRED.en.md) · [调度器审查](./DUPLEX.md) · [Relay 发布基线](./RELAY.md) · [实验代码](../openskydive/paired/)

## 接手检查 · 2026-12-26

本地研究分支从 `ccc925a` 单独建工作区；相对 `main` 的 `00083e9` 仅多交接文档。保留原工作区未提交的修改、其他研究分支、原生客户端及发布产物。全程只在项目自己的无头 Edge 页面内操作虚构数据。没有启动系统桌面采集、键鼠注入或原生训练。

- [离线检查](./paired/admission.json)：依赖检查通过，Qwen3.5-4B 的 738 个张量与索引一致。两个分片逐字节计算 SHA-256，均与本地缓存的固定提交 `851bf6e8` 的元数据相符。记录了 Reader/Effect 和 Receipt 权重摘要。重算 178 条发布轨迹，结果等于 `relay_audit.json`；原 `Relay-14.zip` 的 SHA-256 为 `742470feea77a48c21a58052c43672729f4015b680ad336af3779ad6b91b99ff`。
- 首次全仓复测 420 通过、1 失败：隔离副本少了 `artifacts/motor/icons.npz`，Motor 读入文件失败。补入已有测试产物后，启用 CUDA 全部 421 项通过。未修改模型或测试预期。
- **CPU 模拟**：[交换顺序复测](./paired/cpu-priority.json)在同一段 58 帧输入中，常规调度各检出 5/10，优先调度各 10/10，编码总数分别为 22 和 34。刷新测试与[历史 JSON](./duplex_vision.json)完全一致，等待和编码期间各 100 次注入均无旧读取。4 ms 模拟编码不代表设备速度。
- **改动前的真模型浏览器复测**：[原始 8 条](./paired/pre-change.json)。RTX 5090，冻结 Qwen 和 CUDA Reader；Effect 和 Receipt 在 CPU。命令行编号 8、14、22、25 各跑一次，原并行和串行均最终 4/4、严格 2/4、改口 2/2、失效后新增旧动作 0；端到端 P50/P95 为 810.334/1261.589、716.293/1442.074 ms。8 注入错窗和拒绝，22 注入保存截断，均先错后改。小样本只证明对照组可运行。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B tools/check_env.py
& $py -B -m openskydive.paired.evidence
& $py -B tools/duplex_stream_priority_probe.py --balanced
& $py -B tools/duplex_vision_ablation.py
```

按[安装说明](../docs/REPRODUCE.md)准备环境。完整测试还依赖早期训练产物。原评测器的局部运行会覆盖 `artifacts/relay/relay_results.json`，本次仅在空的新工作区运行并单独存档。
