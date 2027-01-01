# 说话时如何暂缓动作

[总体问题](SPEECH_ACTION_DESIGN.md) · [独立验收约定](SPEECH_EVAL_PROTOCOL.zh-CN.md) · [回看第 77 号](TEMPO_REPLAY.md) · [Controller integration](#controller-integration)

2027-01-01。此页登记合成语音的交付、活动检测和识别流程。只用本机离线 zh-CN 合成声线与自编文本。没有麦克风、扬声器、网络转录、真人录音或个人桌面。合成波形留在进程内存及本机进程管道中，不写音频文件。仅保留采样数量、裁剪前后的 SHA-256 和识别结果。

## 为什么把发声检测移出识别器

第一轮开发用慧慧、康康、瑶瑶三种系统声线各读四组自编话。第四组在“放到第一张”后停顿 500 ms，接着说“不对，改成第二张”。每种端点还加入一段无声与一枚 10 ms 脉冲。原型用同一线程检测活动和推进识别，按真实 20 ms 供块。

| 开发诊断 | 400 ms 静音 | 600 ms 静音 | 已知文件尾 |
| --- | --- | --- | --- |
| 提前结束，之后仍有声音 | 5 / 12 | 0 / 12 | 0 / 12 |
| 规范化后的字符编辑数 | 36 / 120 | 10 / 120 | 10 / 120 |

600 ms 原型中，有解码工作的 58 个供块处理时间 P95 为 59.088 ms。仅看全部 1,990 块的 P95 会得到 0.178 ms。即使大部分块很快，真正在运行识别器时也可能跨过下一次动作机会。以上为开发诊断，不代表独立测试或新版并发效果。

## 并发开发复查

[逐项摘要与开发文本](SPEECH_AUDIO_DEV.json) 记录 9 段不同的来源，跨条件产生 17 条运行记录，11 条真实供块与 6 条加速供块。同源条件复用内存波形，已逐条核对裁剪前后摘要。该小试允许普通单测并行，未运行视觉模型或 Qwen。数据只用于核实接口、时序和故障回收。

| 实测范围 | P50 | P95 | 最大值 |
| --- | ---: | ---: | ---: |
| 五条有声 600 ms 开口至控制端收到活动 | 30.859 ms | 32.343 ms | 32.615 ms |
| 2,064 个真实音块的前台处理 | 0.061 ms | 0.116 ms | 8.842 ms |
| 57 个执行非冲刷解码的音块 | 57.357 ms | 70.740 ms | 89.592 ms |
| 解码或冲刷进行期间 163 个音块的交付迟滞 | 0.341 ms | 1.618 ms | 7.303 ms |

静音、孤立脉冲与弱扰动均没有触发活动。强扰动触发，终稿为空。500 ms 句内停顿留下整句，700 ms 停顿被拆成两个真实终稿，第一段仍算提前结束。识别中还出现“张”被听成“章”和省略句末字。早触发不能代替语义授权。

另跑了一条 50 ms 前台轮询，在 150 ms 开口，180.655 ms 收到活动，第 4 格首次看见。终稿在 2,720.746 ms 收到，第 55 格首次看见。全程 76 格均继续轮询。中断检查在第 1 条真实回复已经取得但尚未追加时触发 KeyboardInterrupt，编号从 0 开始。恢复时只发第 2 条，旧文件摘要未变。三次签发保留两条完整回复和一次缺失，未重跑已签发项。

## 数据和时标

* 固定 Windows 系统的 `Huihui`、`Kangkang`、`Yaoyao`，语速 1.0，单声道 16 kHz。合成只经 `SynthesizeTextToStreamAsync` 进入内存。裁判在供块前对齐第一个均方根严格超过 0.005 的 10 ms 窗，保留所有句内和句尾静音。按小端 float32 样本计算摘要。成对比较使用相同声线。
* 片段绝对零点为 `t0_ns`，所有进程用 `perf_counter_ns`。首块在零点后 20 ms 到达。计划开口为 50、150、250、350、450 ms，分别落在各自 20 ms 块的后半部。禁止把 50 ms 改成 40 或 60 ms。前台只能在每次实际收齐后观察两段 10 ms 的响度，连续两段越阈才发出活动事件。即使开口后立刻持续有声，50 ms 开口也至早在 80 ms 的供块后触发。
* 主端点需要观察到至少 600 ms 连续低于或等于阈值的声音，每块末尾判断。400 ms 使用相同因果规则。只有文件尾诊断接收原始来源最后一块的标记。所有方式都交付完整来源及 1,000 ms 补充静音，末块用零补齐。检测到端点后重开识别流，后续分段保留。若尚有话未说完，首段错误与后续活动分开统计。
* 前台先登记活动或端点，再通过异步队列把音块交给独立单线程 CPU 进程。流式识别器按块从头接收静音和声音。端点时跟随 [Sherpa-ONNX 离线样例](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/online-decode-files.py) 给识别器追加 660 ms 数值零并结束输入。该零填充不计入真实音频时间，实际执行开销保留。没有活动就没有终稿授权。
* 按第一份非空终稿的实际接收时刻进入语义阶段。部分识别、活动事件和端点事件都无权清除队列或授权动作。物理正确语义上界还要等到最后一个真实有声窗所在的整块抵达，后者只用于事后判分。
* 终稿、空白文本、未触发、无端点和解码失败均保留。原定时钟以外的失败须按验收约定保留分母。加速供块按同样顺序逐块推进，`paced=false`，`wall_ms` 与 `received_ms` 为空。此时记录的绝对纳秒仅用于检查计算顺序，不作实时延迟。

## 可复现的离线环境

先在仓库根目录准备独立环境。以下下载只涉及公开的 [量化 Paraformer 权重](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-paraformer-zh/tree/2a7f71bb58885c1b522ed4e683abd397355d9fc4) 与依赖安装，运行阶段不下载资源。

```powershell
uv venv --python 3.12 --no-project artifacts/voice/env
uv pip install --python artifacts/voice/env/Scripts/python.exe numpy==2.6.0 sherpa-onnx==1.13.8 sherpa-onnx-core==1.13.8
hf download csukuangfj/sherpa-onnx-streaming-paraformer-zh encoder.int8.onnx decoder.int8.onnx tokens.txt README.md --revision 2a7f71bb58885c1b522ed4e683abd397355d9fc4 --local-dir artifacts/voice/paraformer
```

普通测试无需语音插件、操作系统声线或模型。实际采集须安装上述系统本地声线。`audio_asr.py` 载入前逐个校验 encoder、decoder 和词表的固定 SHA-256。

```powershell
python -m pytest -q tests/test_speech_audio.py tests/test_speech_voice.py
python -m openskydive.speech_intent.voice_batch --inputs dev.jsonl --out artifacts/voice/dev --mode quiet600 --paced
```

输入为 UTF-8 JSONL。每项使用独立匿名编号与开口时刻，禁止附带标签、配对、画面种子或意图。例子取自开发集。

```jsonl
{"id":"dev-1","voice":"Huihui","text":"放在第一次亮的卡片上。","onset_ms":50}
{"id":"dev-2","control":"pulse","onset_ms":150}
{"id":"dev-3","control":"gap700","voice":"Yaoyao","onset_ms":250}
```

| 对照 | 产生方式 |
| --- | --- |
| `silence` | 1,200 ms 静音 |
| `pulse` | 起点后单个 10 ms、幅值 0.1 的脉冲 |
| `soft`、`loud` | 前 500 ms 使用同一符号序列的扰动，幅值分别为 0.002 和 0.012，后 700 ms 静音 |
| `gap500`、`gap700` | 使用预登记开发改口句，首句末个有声窗与第二句首个有声窗之间精确插入 500 或 700 ms 静音 |

`--mode suite --paced-ids IDs.txt` 按预定匿名编号增加独立墙钟复核，编号文件每行一项。240 句各有 600 ms 主条件真实供块、400 ms 与文件尾加速诊断。预定 12 对共 24 句另做 400 ms 和文件尾真实供块。四种声音对照各五个起点，同轮改口两种停顿各三条声线。上述 26 条对照仅做 600 ms 真实供块。共 794 个运行记录，不扩充 120 个原始语句对。另有 24 句全流程并发项目，独立记录。单一端点运行需显式 `--paced` 才按真实时间供块。

同一项的不同条件顺次复用一份内存波形。识别流逐次重建。每个条件先落盘 `started.jsonl`，完整回复后追加 `rows.jsonl`，两者在计时区间外独立刷新并同步磁盘。`manifest.json` 保存代码、环境、输入和调度摘要，`sealed.json` 保留总数与文件摘要。中断后指定 `--resume-from 旧目录 --out 新目录`，核对锁定配置，只采集从未签发的条件。旧目录保持原样，缺失回复显式计数。签发日志截断或配置变更需单独审查。

## 读一条记录

| 字段 | 含义 |
| --- | --- |
| `dispatch_ns` | 每块的实际抵达、活动计算完成、识别提交结束，均为单调绝对纳秒 |
| `asr_steps` | 供块结束的音频毫秒、识别开始、接受后、取得结果、解码次数、是否冲刷 |
| `events` | 按收到可发布结果的先后保留活动、端点、部分文本与终稿 |
| `chunk_ms` | 触发块的音频结束位置 |
| `computed_ns`、`available_ns`、`worker_sent_ns`、`received_ns` | 本次计算完成、工作进程可发布、输出线程开始写入、控制端已解码消息。动作采用最后一项 |
| `first_loud_ms`、`last_loud_audio_ms` | 首个有声窗的开始与末个有声窗的结束，事后计算 |
| `first_loud_delivery_ns`、`last_loud_delivery_ns` | 所在 20 ms 块真实交付时刻，仅用于事后分析 |
| `first_text`、`final`、`first_nonempty_final` | 第一段首个非空文字、第一段终稿、全程首个有内容终稿，可能为空 |
| `segments`、`later_voice`、`later_start_ms`、`later_loud_ms` | 每段详情及首段结束后仍有声音的证据 |
| `pcm.before`、`pcm.after` | 合成源各部分和最终裁剪后来源的样本数及摘要，不含样本 |

## Controller integration

The controller imports only the standard-library `VoiceClient`. Set the start epoch sufficiently ahead of the current monotonic clock. The foreground polls without blocking. Use only messages already received at the actual tick edge. Keep a later event pending if it arrives while the controller is draining the inbox. The judge receives the complete diagnostic only after delivery and ASR have finished.

```python
from time import perf_counter_ns
from openskydive.speech_intent.voice_client import VoiceClient

with VoiceClient("artifacts/voice/env/Scripts/python.exe", "artifacts/voice/paraformer") as client:
    client.prepare({"id": "dev", "voice": "Huihui", "text": "先别松手，按住等我。"})
    t0 = perf_counter_ns() + 100_000_000
    client.start(t0, onset_ms=50)
    # The independent 50 ms control loop may call client.next_event() at each edge.
    # It returns an event dictionary or None without waiting for recognition.
    result = client.get_last(timeout=120)
```

The source is a synthetic, local zh-CN fixture. No microphone, playback, personal recording or cloud inference is involved. The VAD initiates a temporary hold only. Timings from accelerated diagnostics cannot establish a real-time result.
