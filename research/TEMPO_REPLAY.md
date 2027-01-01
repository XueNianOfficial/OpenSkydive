# Tempo 逐格回看

[English guide](#offline-guide) · [研究结果](TEMPO.md) · [下一步语音与操作](SPEECH_ACTION_DESIGN.md)

## 打开离线回放

在仓库根目录运行以下命令。构建只需要 Python 标准库和仓库内的回放数据包。

```powershell
python -m openskydive.tempo_viewer
python -m openskydive.tempo_viewer --verify-only
```

用支持 `DecompressionStream` 的现代浏览器直接打开 `artifacts/tempo/viewer/index.html`。整个文件可以单独复制。无网络、服务器、模型、桌面输入或摄像设备依赖。两条命令都接受 `--output PATH`。构建时拒绝覆盖已有文件，校验时逐字节比较。

## 先看第 77 号

默认左侧为学习节奏与原答，右侧为 P3 与原答。初始位置首亮在左，时钟 0，发生换位。每格标称 50 ms，本例的动作队列延迟 100 ms。

| 格 | 左侧 | 右侧 |
| --- | --- | --- |
| t6 | 已发松手 | 继续右移 |
| t7 | 收到取消，暂缓新命令 | 收到取消，暂缓新命令 |
| t8 | 松手生效，落在卡上 | 早已发出的右移生效 |
| t9 | 正确采用取消意图，已经无法撤回 | 正确采用，发出取消 |
| t11 | 操作失败 | 取消生效，操作成功 |

点击时间轴下方的事件，或用 ← →、Home、End 逐格查看。空格播放或暂停。界面默认 0.1 倍格速。轨迹上方与下方的结果标签汇总整段，中央四列只显示当前格。没有发出动作的排空格显示短横线。切换语言保留中文原句。

可直接在文件名后附加链接片段。

| 片段 | 要观察的现象 |
| --- | --- |
| `#77` | 同样正确的分类，队列造成不同结果 |
| `#126` | 引用同事的话被当成当前指令，双门也未能阻止误取消 |
| `#4` | 双门将含糊语句退回澄清，避免错误放置 |
| `#23` | 双门将明确的时间指令也拦住了 |
| `#A-1` 至 `#A-10` | A 的十组对照，按案例库排列。场景编号可在不同条件下重复 |

## 证据边界

* A 从 404,352 条动作账本中各取较快、较慢、提前发出、延迟受限及相对 P3、查表、无历史节奏的三组正反例。按场景编号和时间、历史、换位条件依次取首个未使用的匹配场景。每组九种节奏。选择有意覆盖差异，不能用这十组估计总体成功率。没有真实语言调用、运动分数或逐格墙钟。
* B 覆盖全部 144 条中文消息。每条语言调用共享给八种物理条件与四种处理，共 4,608 条分支。细步耗时来自 32 分支整批的前台实测。独立判别器与 Qwen 路径并发。会话中断后从逐次封存记录恢复。原进程的加载时长、预热和退出状态未知。
* 整句输出含 Qwen 词元、六类候选分数和独立判别器概率。运动输出显示该格实际使用的头、五个分数、传感与可用的节奏估计。拒答与等待期间仍可能有原提议，只有实际发出的动作进入队列。
* 图像取自同一仿真环境按封存动作重建的 80 × 48 RGB。第 0 至 15 格允许签发，第 16 格仍可按时生效，之后仅排空旧队列。两次高亮时间以 t0 为基准。时间指令的目标按裁判记录的卡片身份显示，不依赖任一策略是否选择澄清。
* 本页展示封存事实与事后诊断，无法用页面上的即时切换推断新的策略收益。模型不能提前看到这些诊断。这里只模拟拖动，没有操控真实桌面。

`research/tempo_evidence/replay/tempo.json.gz` 包含无损 PNG 图块和去重的原精度数值。`openskydive/tempo_viewer/records.py` 供持有原始前台和完整 A 账本的维护者重建数据包。它校验源摘要，重算计分与队列效果，检查每个运动头的最大分数和实际提议。公开构建直接读取已核验的数据包。

```powershell
python -m pytest -q tests/test_tempo_viewer.py
```

## Offline guide

Run `python -m openskydive.tempo_viewer` from the source checkout and open `artifacts/tempo/viewer/index.html` directly in a browser with `DecompressionStream`. The builder uses only Python's standard library. Add `--verify-only` to compare the saved file with a fresh build. Use `--output PATH` on both commands for an alternate destination.

The standalone HTML has no external dependencies. It replays simulated RGB images reconstructed from recorded sends. It never operates the desktop. The inspector exposes retrospective timing, language, motor and history records. Chinese inputs stay in their original form.

At `#77`, the left policy releases at t6. A cancellation arrives at t7, and the queued release takes effect at t8. Both policies correctly classify the message by t9. The right policy can still cancel, effective at t11. Inspect `#126` for reported speech mistaken for an instruction, `#4` for a useful abstention and `#23` for a false abstention. Steps are nominally 50 ms. The final badges summarize the entire trial.

A presents ten deliberately selected contrasts, each with nine policies and no measured language or wall-clock data. B includes 144 language calls, each shared across 32 parallel branches. Timings are measured per batch. The 4,608 branches are dependent. After the interrupted session, all per-message foreground records were available. Loading, warmup and the original process exit status remain unknown. The viewer illustrates individual outcomes. See the study report for aggregate estimates.
