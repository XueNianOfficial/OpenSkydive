# 一句改口，两条路径 · Replaying a written correction

[生成器](../openskydive/revision_memory/language_replay.py) · [可移植记录](revision_evidence/language_replay/public.json.gz) · [独立计分](revision_evidence/language_fast/results.json)

## 离线打开

已有成品时双击 `artifacts/demo/language.html`。从仓库重建只需项目 Python 和 NumPy，使用下方第一条命令。第二条命令再次重建后核对现成页面。已有同名文件时可加 `--output` 指定新路径。

```shell
python -m openskydive.revision_memory.language_replay --public
python -m openskydive.revision_memory.language_replay --public --verify-only
```

1. 默认第 05 句展示抢回时间的例子。原计划是把正在按住的素材副本放到首次亮起的卡片。新文字一次送达。等待慢答的左路暂停新动作。右路平均三个字符模型的概率，方向把握足够时可先移动，松手和取消仍要等 Qwen 判断。
2. 点「提前移动失利」到第 70 句。从「到来信」开始逐格看，错的移动进入队列后，即使慢答修正目标，动作仍可能赶不上截止。可在右侧切到「规则预移」。青色与粉色小块标识卡片，白色光标内的橙块表示握持，蓝圈是保留的 AI 标注，上方绿灯表示此时允许松手。
3. 前两项快捷例按实测顺序，找第 4 格来信时一种策略四个分支全成、另一种未全成的第一句。取首个分歧，先左后右和不换位优先。「句内改口」取首个两次改变主意的完整句子。「歧义风险」取首个慢答未拒答的歧义句。示例之外可逐句选 96 条合成输入、两种收信时刻、两种高亮顺序及是否换位。80 句有唯一答案，另 16 句只报风险。
4. 用左右键或拖动进度条逐格回看，空格播放和暂停，Home 回开头，End 到队列结清。对话框中按 Esc 关闭。文字收到为 0 ms，控制格号从 0 起，相邻格 50 ms。画面、命令效果和终态按已签发命令重演。时间表中的采样、处理和签发记录了实际主机计时，每个收信时刻的 24 个分支合批。屏幕作用时刻由模拟器决定。

本地页面内置合成画面和实测摘要。不会调用模型、软硬件输入或网络。没有麦克风、语音识别或真实桌面。另见 [M2 视觉回放](REVISION_REPLAY.md)。

## 核验边界

可移植 gzip 共 850,341 字节。SHA-256 为 `27f9df94f52660ea2c3c4cfb4dce3501120c451f79f94ae5b17a7828eede839e`。读取前先核摘要。归档只保留页面使用的相对时刻、分数、控制序列和判分等字段，剔除像素、文本、题目标识、主机标识及绝对时钟。文字和条件来自已封存的独立合成题包。生成器按 96 × 8 × 3 组签发序列恢复原仿真器画面，逐条重新结算，再对照独立表。等待、快速预测和规则预移分别有 54、68、59 句八支全成，共 80 句。各自单分支为 576、604、586，共 640 条。定向失败例不能当成总体损失率。

发布前在同一环境将按原始轨迹生成的页面和从精简归档生成的页面逐字节比对。记录的页面 SHA-256 为 `71918ab07e407d9c246824af0446ef33e16881415cc0408c648e0072469dc1fd`。网页重建检验保留的实测输出与动作后果。重新推理、实测调度或核查全部六种策略仍需原实验。不同平台的压缩库可能影响 PNG 的字节表示。

## English

Open `artifacts/demo/language.html` directly or use the two commands above to build and verify the file from the repository with Python and NumPy. No weights, GPU, network, microphone or real desktop are used.

The job starts with a held copy headed toward the first highlighted card. Each new input arrives as one complete written sentence. The left path waits for Qwen. The right path averages three character models and may move before the semantic result. Release and cancellation remain gated. Switch to the rule-based preview in the right card. Cyan and pink identify cards, the orange chip in the cursor represents the held copy, the blue annotation remains intact and the green lamp permits release.

The first two shortcuts select the earliest measured examples where one policy passes all four conditions at receipt tick 4 and the other fails at least one. The first differing branch is shown, left-first and no swap preferred. Item 05 illustrates recovery and item 70 illustrates a loss. The next two shortcuts select the first double correction within one sentence and the first ambiguous sentence receiving a definite slow answer. All 96 prompts, two arrival times, two highlight orders and both swap conditions remain available. The 16 ambiguous prompts carry risk counts only.

Use arrow keys, Space, Home and End to replay. Time zero is message receipt. Control ticks start at zero and are 50 ms apart. Per-step host timestamps measure processing of a 24-branch batch. The editor renders 80×48 RGB and settles queued effects from actual signed actions. These are simulated effects. The portable archive contains no images, prompt text, identifiers or absolute timestamps. The builder verifies its digest before decompression, joins the sealed synthetic prompts, rebuilds all 2,304 visible trajectories and checks independent outcomes. In the original environment this produced the same bytes as a build from the full measured trace. The page can verify recorded action effects without re-running model inference.

## 双时钟 · Two clocks, identical pixels

[T1 生成器](../openskydive/revision_memory/clock_replay.py) · [公开小表](revision_evidence/clock/results.json)

```shell
python -m openskydive.revision_memory.clock_replay --public
python -m openskydive.revision_memory.clock_replay --public --verify-only
```

直接打开 `artifacts/demo/clock.html`。两栏的历史画面完全相同，唯独屏幕更新时刻不同。先对比「提问前一秒」与两个亮起起点，再切换「直接最近」或「误用回复」。亮起起点由裁判事后标注。保留帧有可能已经是亮起后的第二帧。这里把文字收到当作开口时刻，未测试听写延迟。

页面只列 48 道时间指代题，交叉两种顺序、两种收信时刻和有无换位。每个方法的 384 对都要求两钟同时做对。学习选择、直接最近、均匀帧钟和误用回复分别成功 211、155、0、76 对。四个跳转按记录顺序挑出首个符合条件的例子。时间带上的图像时标来自合成环境。四方法共 3,072 条分支由公开签发序列重演，保留慢答的实测可用格。该组两种收信时刻在同一时钟下的标准答案相同，单凭本页无法证明模型会随收信时刻改变选择。

Open `artifacts/demo/clock.html` or rebuild it using the two commands above. Both timelines contain identical history pixels with different display times. Compare the point one second before receipt against the two onsets. The evaluator marks onsets after the fact. A stored frame may come later in a flash. Try the nearest-frame or reply-time alternatives. Written input stands in for speech onset and there is no transcription step.

Only the 48 temporal prompts are shown. Both clocks must pass for each pair. The learned selector, nearest frame, uniform timestamps and reply-time reference pass 211, 155, 0 and 76 of 384 pairs. The four shortcuts select the first match in record order. All 3,072 branches replay issued commands using public records and the measured answer availability tick. Each clock in this set has the same target at both receipt times. These examples alone cannot establish sensitivity to receipt time.
