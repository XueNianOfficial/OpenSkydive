# Refer C · 如何检查一次澄清的证据

[预登记](REFER_DIALOG_PLAN.md) · [验收条件](REFER_DESIGN.md) · [语义服务](../openskydive/refer/dialog_worker.py) · [封存入口](../openskydive/refer/dialog_collect.py) · [会话重放](../openskydive/refer/dialog.py)

这里检查两件事。第一，模型能否理解首句和补充回答。第二，一条曾经合法的回答能否在会话已经改变后进入控制器。视觉定位和命令队列是独立的后续环节。一次语言分类通过不会直接触发桌面动作。

## 独立运行

来自出题者的文件只含匿名编号、首句和可能的补充回答。禁止附加标签、标记方向、场景状态或时间。正式采集要求 96 对。CPU 模拟允许 1–96 对。首句经规范化后不可重复，输入不得与三对预热句重合。

```json
{"items":[{"id":"sample-1","first":"仅用于甲号测试的首句","reply":"甲号模拟答复"}]}
```

不依赖正式输入、训练权重或 CUDA 的测试使用假服务和内存中的候选分数。

```powershell
python -m pytest -q tests/test_refer_dialog.py tests/test_refer_dialog_collect.py tests/test_refer_dialog_journal.py
```

端到端采集入口额外读取 [B 的三个检查点](TEMPO_INTENT.md)。模拟时使用固定首答 `unsure` 和末答 `square`，只检验协议、计时边界和文件。这里的毫秒参数是主动注入的延迟。默认读档器拒绝将模拟数据当作正式评测。

```powershell
python -m openskydive.refer.dialog_collect --input sample.json --out artifacts/refer/dialog/example --mock-ms 1
```

正式运行将 `--mock-ms 1` 换成 `--model models/Qwen3.5-4B`，需先按独立验收流程锁定题目和模型。离线服务沿用 T1 的设备容量检查和 12 GiB 分配上限。入口拒绝覆盖既有目录，输出没有输入文字或本地绝对路径。原文与题目编号的映射仍需由出题者单独保管。

## 读取和校验

输出目录中 `records.jsonl` 每行保留一对语言记录，`manifest.json` 在所有记录完成后写出。正式计算必须匹配预登记的轻模型清单，若不一致则不会启动语言进程。单独的 `requests.log` 是本机逐次收据，不含题面原文。缺少清单的目录不可作为完整评测。命令行输出的清单 SHA-256 可放入独立验收记录，用于再次读取时核对。摘要只说明保存的字节是否匹配，无法代替独立保管和权限隔离。

```python
from openskydive.refer.dialog_collect import read_records
from openskydive.refer.dialog import replay

rows = read_records("artifacts/refer/dialog/example", input_path="sample.json", allow_mock=True)
row = rows[0]
for condition in ("fresh", "expired_before", "expired_during", "wrong_query", "no_reply"):
    result = replay(row["first"], row["reply"], "raw_ask", condition, 600)
    print(result["status"], result["intent"], result["adopted_tick"])
```

正式读档省去 `allow_mock=True`，传入独立保存的 `expected_manifest_sha256` 并检查清单 `registered_guard` 是否为真。模型目录的权重和分词器逐文件计算 SHA-256，预热耗时、预热请求数和正式请求数分别列出。首句调用 T1 原方法。第二次前向只取 A–E 候选，允许全词表首选与候选内最高分不同。

| 字段 | 单位与含义 |
|---|---|
| `received_ns`、`submitted_ns` | 评测主机收到文字、向服务提交完请求的单调时钟读数 |
| `worker_start_ns`、`worker_done_ns` | 后台进程实际开始和完成此轮文本推理 |
| `host_ready_ns` | 后台答复抵达主机 |
| `probe_done_ns` | 仅首轮，独立中文模型读完输入的时刻 |
| `ready_ns`、`elapsed_ns` | 可采用判断的主机读数，以及从收件至该读数的完整差值 |
| `raw_token_id`、`raw_token` | 原始全词表最高分标识与解码字符 |
| `logits`、`prediction`、`input_tokens` | 按清单类别顺序的候选分数、候选最高类别和输入长度 |
| `probe`、`decisions`、`reasons` | 仅首轮，三个轻模型读数与词法提示、全部策略分类、否决原因 |

两次实际测量背靠背进行。脚本回答间隔只在配对重放时加入，不能直接把第二次推理的主机时间戳解释为用户的回答时间。轻模型与后台推理可以重叠，应使用 `elapsed_ns`，不能将各个局部时长相加。

## 重放的可用格

各段推理耗时独立向上取整，每格 50 ms。首答耗时 150 ms，答复耗时 200 ms，脚本延迟 600 ms 时，首个可用格为 3，提问后第 15 格收到回答，第 19 格才可采用有效语义。后续视觉和控制耗时仍要另算。

| `status` | 发生了什么 |
|---|---|
| `direct` | 首句给出适用的明确要求，不需要下一个输入 |
| `not_asked` | 未问，也没有可执行的首答 |
| `resolved` | 追问得到有效明确要求 |
| `unresolved` | 追问得到有效回答，但仍无法判明要求 |
| `expired` | 换代阻止了收件或采用 |
| `wrong_query` | 收到不同问题的回答，原问题待决至截止 |
| `no_reply` | 没有任何答复 |
| `pending` | 首答、脚本送达或末答错过最后可采用格 |

`reply_received` 仅表示到达，`reply_submitted` 表示通过收件检查，`reply_adopted` 表示通过采用检查。即便三者皆真，仍可能得到 `unresolved`。只有 `direct` 与 `resolved` 有明确的 `adopted_tick`，且 `hold` 仍然必须保持按住。每次交互有独立的会话通道，内部使用代次和问题编号核验。事件列表保留实际检查顺序。未发出问题、没有答复、收件已失效或问题编号错误时，重放不读取潜在答复的预测和时长。

## 如何处理中断

早先的单轮试验 B 在完成各条保存后缺少进程退出汇总。为避免 C 也出现同类问题，在 C 正式测量前增加[独立的收据文件](../openskydive/refer/dialog_journal.py)。每一轮发送请求前写入顺序编号，拿到结果后写入该轮读数，两次均刷新到磁盘。两次写盘都在该轮 `elapsed_ns` 之外。初始清单、预热、原始答复、退出状态和最终报告各有记录。正常测量应为 `recovered=false`、一个进程、`sessions[0].exitcode=0`。

* 输出已齐但汇总缺失时，使用同一份输入、同一源码，在新目录从逐次收据离线恢复。无需加载模型或调用语言服务。若缺失进程退出状态，保留 `exitcode=null`，相应的 `backend` 只代表该进程开始时的读数。不能把它解释为运行完成后的显存峰值。
* 只有提交与答复完全配对的前缀可以续跑。续跑须使用原设备配置、模型、提示、输入和源码，新进程重新预热并只处理尚未提交的尾部。先前的请求不会重发。若有提交标记却没有对应答复，或记录缺损、重复、顺序变化，程序停止。来源目录原样保留。
* 续跑单列 `sessions`、`previous_requests`、原始日志摘要和额外预热次数。`split_pairs` 从零开始，指出一对语言记录跨进程的情形。此时不跨进程相减机器时钟。只在各自的测量段内计算首句及补答的耗时。此类结果必须单独披露，不能当作一次连续测量。

以下两种恢复方式按中断位置二选一。命令中的原始目录只有逐次收据，没有最终清单。

```powershell
python -m openskydive.refer.dialog_collect --input sample.json --out artifacts/refer/dialog/recovered --recover artifacts/refer/dialog/incomplete
python -m openskydive.refer.dialog_collect --input sample.json --out artifacts/refer/dialog/continued --resume-from artifacts/refer/dialog/incomplete --mock-ms 1
```

2027-01-01 在 CPU 假服务上验证了 22 项单测，以及三次 96 对试运行。另启的两个测试进程分别在第 192 个和第 17 个答复写盘后以退出码 47 中断。前者仅由本机日志恢复，日志原件与恢复副本逐字节相同。后者保留全部 17 个答复，续跑剩余 175 个，新增 6 次预热，第 9 对跨进程。另一批无中断，恰好完成 192 个请求与 6 次预热。这些验证不涉及真实 Qwen 性能。
