# 离线复算中文许可头

[主判据](SPEECH_ACTION_DESIGN.md) · [抽取与校准](SPEECH_PROBE_PROTOCOL.zh-CN.md) · [次要诊断](SPEECH_PROBE_DIAGNOSTICS.zh-CN.md) · [低余量回退](SPEECH_PROBE_FALLBACK.zh-CN.md)

本页记录运行顺序。性能结论需根据实际记录另行判断。命令从仓库根目录执行，使用项目的 Python 环境和本地原版 Qwen3.5-4B。GPU 试验使用单卡，不下载模型。独立字符对照还读取 [Tempo 的已锁字符模型](../openskydive/tempo/intent.py)。实际调用不访问麦克风、鼠标或桌面。

## 在 CPU 上核对语料

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:USE_HUB_KERNELS = "0"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$model = "path/to/Qwen3.5-4B"
$out = "artifacts/voice/probe"
python -m pytest -q tests/test_speech_graph.py tests/test_speech_probe.py tests/test_speech_probe_edits.py tests/test_speech_probe_fallback.py tests/test_speech_train.py
python -m openskydive.speech_intent.train_data
python -m openskydive.speech_intent.backbone_audit --model $model --out "$out/cpu_token_comparison.json"
```

训练、校准、开发语料分别为 29,000 / 3,600 / 3,600 句。`corpus/manifest.json` 的 SHA-256 应为 `ecde6667e319b6e7e1395a7bf1cf6f60d72a80707a7c3480006531af9040e6f0`。构建器不覆盖已有语料。若语料已经生成，可从分词检查继续。核查脚本逐文件检查模型权重、词表及聊天模板，逐句比较末字定位用的分词结果与原生 T1 输入是否完全相同。

## 抽取和训练

以下各步是独立进程。沿用 [原生加载器](../openskydive/revision_memory/language_worker.py) 的 12 GiB 分配器上限，启动时检查设备空闲显存及利用率，每个抽取分片前再检查设备余量。

```powershell
python -m openskydive.speech_intent.train_extract preflight --model $model
python -m openskydive.speech_intent.train_extract extract --model $model
python -m openskydive.speech_intent.train
```

1. [预检](../openskydive/speech_intent/train_extract.py)只取前 24 条训练输入。先测量全部原生前向并复查第一条与旧 T1 相同，再分别核对全图及前缀图。检查点、逐路差值、预热首条和设备分配峰值留在 `preflight.json`。路径选择依据可运行性与重复输入能否复现，不根据正确率或一致率筛选。
2. [特征存储](../openskydive/speech_intent/train_store.py)每 256 条封存一个分片，末片可更短。每条保留选定位置的三层 BF16 表示、原始词表首选编号、六个原始分数和 token 数。完整表示约 1.04 GiB，另有清单和分数。拟合期间还需在 CPU 内存中存放 FP32 工作数组。
3. 若抽取中断，重新运行相同的 `extract` 命令。每批在磁盘上写完临时文件后再发布。重启时以完整模型和输入摘要、实现版本、分区、范围、文本摘要、形状、类型和有限值检查已有分片。缺少尾部索引但数据已经写完时，检查通过后补写索引。任何已经有索引却不匹配的分片都会报错。只有全部完成才写 `features/complete.json`。训练不会读取半成品。
4. [CPU 拟合](../openskydive/speech_intent/train.py)逐种子、逐读出保存参数及校准结果。中断后相同命令重新校验已完成单元并跳过拟合。全部冻结后才加载开发集特征。合并权重在 `trained/probes.pt`，原生特征或图特征上的分区诊断在 `trained/summary.json`，具体路径以抽取清单为准。

## 开发复核

```powershell
python -m openskydive.speech_intent.probe_run --model $model --development --out "$out/development.jsonl" --summary "$out/development_summary.json"
python -m openskydive.speech_intent.probe_fallback --model $model --out "$out/fallback_dev.json"
```

开发复核使用事先登记的 60 句。每种图路径及原生路径先用旧 T1 预热语句启动，记录首次及后续耗时。决策结果中的 `paths[路径].elapsed_ns` 从该路径收到文字开始，包含分词、准备、网络、读回和两种许可头。顶层 `elapsed_ns` 还包括串行调用独立字符模型与改提示对照的时间。顶层 `head_elapsed_ns` 给出各答复从同一次原生收件开始的累积可用时间。`head_service_ns` 单列独立对照所用的时间。补充种子和另两条图路径复核在主答与对照收齐后执行。回退诊断另起进程使用真实墙钟，不复用这些计时估计总延迟。

匿名留出由独立裁判在锁定后调用同一响应程序，把 `--development` 换成只含 `id` 和 `text` 的行式 JSON 文件参数 `--inputs`。标识只作对齐，声线留在语音侧，空白和缺失保留。程序不接受标签字段，也不输出原始请求文字。

## 常驻单条服务

```python
from openskydive.speech_intent.probe_runtime import online

model = online("path/to/Qwen3.5-4B", path="native")
reply = model.run("刚才那句只是例子。")
print(reply["raw"], reply["multi"], reply["elapsed_ns"])
```

独立进程内构造一个服务实例，依次调用，支持 `native`、`graph` 和 `prefix`。要使用标准输入输出，请启动 `python -m openskydive.speech_intent.probe_worker --model $model --path native`，等待 `ready` 后每行发送一个含 `id` 和 `text` 的 UTF-8 JSON 对象。另可分别发送只含 `kind` 的 `guard`、`reset` 和 `close` 控制请求。实测前台接入仍要记录进程通信、语音时间与控制格等待。头部计时不能代替这些开销。
