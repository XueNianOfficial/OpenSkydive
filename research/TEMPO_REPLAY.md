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

## 加入 Refer 的单次追问

```powershell
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html
python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html --verify-only
python -m pytest -q tests/test_tempo_viewer.py tests/test_tempo_viewer_refer.py
```

此构建保留 A、B，并增加 C。已有的 A/B 单页和默认构建保持不变。打开 `compare.html#C-5`，对比同一个问题的三种处理。

1. 原答直接取消了拖动，在第 3 格发出、第 4 格生效，未获授权。
2. 双门触发追问。第 3 格提问，第 15 格收到“方框”的答复，第 18 格采用。学习定位拒绝了当前目标。
3. 换成归一化互相关（NCC）定位后，同一回答得到可用坐标。移动 14 步，第 33 格发出松手，第 34 格落在正确对象上。

再看 `#C-22`。没有问清楚时，位置匹配得更好也会把错误理解转成未经授权的放置。`#C-4` 显示原本明确的任务多问一次仍可能放对，但不满足本次最少提问的严格要求。`#C-0` 把对象移走。`#C-19` 让问题在处理答复期间失效。

点击任一路旧快照，可在同一窗口放大比较当时的标记和当前底图。只有发出追问的路径才会在旧图出现圈框。清晰的当前底图没有这些标记。指针与路线来自封存观测重建的仿真队列，属于回看辅助图形。直接路径不读取答复。两次语言计算与视觉定位分别实测，用户答复等待由脚本指定，队列延后 1 或 3 格。截止格为 t40。不可把上述独立记录当作一次真实桌面会话。

C 在 96 组中选取 8 组挑战画风，含六种画面、两种队列延迟和全部登记的对话条件，共 5,232 条关联分支。NCC 只在 600 ms 常规组和给定语义组可用。`python -m openskydive.tempo_viewer.refer_records --output NEW_FILE` 使用仓库公开的评测包逐个验证原图摘要，重建对话和动作，核对每组公开计数，再无损打包画面。公开构建直接读取 `research/refer_evidence/replay/refer.json.gz`。这些精选例子只用来解释机制，整体结论需查看完整评测。

## Offline guide

Run `python -m openskydive.tempo_viewer` from the source checkout and open `artifacts/tempo/viewer/index.html` directly in a browser with `DecompressionStream`. The builder uses only Python's standard library. Add `--verify-only` to compare the saved file with a fresh build. Use `--output PATH` on both commands for an alternate destination.

The standalone HTML has no external dependencies. It replays simulated RGB images reconstructed from recorded sends. It never operates the desktop. The inspector exposes retrospective timing, language, motor and history records. Chinese inputs stay in their original form.

At `#77`, the left policy releases at t6. A cancellation arrives at t7, and the queued release takes effect at t8. Both policies correctly classify the message by t9. The right policy can still cancel, effective at t11. Inspect `#126` for reported speech mistaken for an instruction, `#4` for a useful abstention and `#23` for a false abstention. Steps are nominally 50 ms. The final badges summarize the entire trial.

A presents ten deliberately selected contrasts, each with nine policies and no measured language or wall-clock data. B includes 144 language calls, each shared across 32 parallel branches. Timings are measured per batch. The 4,608 branches are dependent. After the interrupted session, all per-message foreground records were available. Loading, warmup and the original process exit status remain unknown. The viewer illustrates individual outcomes. See the study report for aggregate estimates.

For the combined page, run `python -m openskydive.tempo_viewer --with-refer --output artifacts/tempo/viewer/compare.html`. Open `compare.html#C-5` to compare premature cancellation, a valid clarification followed by abstention, and successful object matching. In `#C-22`, matching more accurately can execute an unauthorized placement. Select a historical thumbnail to magnify it alongside the clean current image. Only prompted paths show annotations. C includes 8 selected examples from 96, with 5,232 dependent branches checked against the public evaluation. User reply intervals and pointer movement are simulated, while language and localization timings were measured separately.
