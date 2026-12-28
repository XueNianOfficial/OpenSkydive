# Relay · 同帧前向的实现和复核

简体中文 · [English](CHECK_FORWARD_IMPLEMENTATION.en.md) · [设计](CHECK_FORWARD_PROTOCOL.md) · [交接边界](CHECK_FORWARD_BOUNDARIES.md) · [预排表](CHECK_FORWARD_PLAN.json) · [判分](CHECK_FORWARD_SCORE.md) · [证据规范](CHECK_FORWARD_LEDGER.md)

**静态实现，待独立评审。** `force01` 要回答：保存核验得到 `wait` 后，若新图本会复用过旧的视觉结果，当场对这张图做一次前向，能否提高全部外部指令的限时正确完成率？两臂持续取图。能否减少拒读、是否增加无用前向、是否耽搁改口后的操作，分别核对。

本版提供源码和待运行的人工反例。合成检查、模型与浏览器验证、正式采集、数值复演和回放均没有本版运行成绩。[历史结果](https://github.com/XueNianOfficial/OpenSkydive/blob/d203aae7edc54728bf6aef8b2f9108b3ced0c634/research/CHECK_ROUTING.md)用于提出假设。六个布局都已使用，不能据此报告新题能力。基线、客户端与默认调度保持原样。

## 版本和范围

|项目|冻结依据|
|---|---|
|研究基点|`8a70d50d4884f90086b73c5a363ce2406c263186`|
|原设计与预排|`8da844747c86b5e33d3a4291549b504cb67d159c`，七份原文件|
|两臂交接与权限补充|`6ada9eac0e61c7acac5e79145f182db64fe5c96f`，两份原文件，记录格式 `openskydive.check_forward.boundaries.v1`|
|实现|独立分支 `research/relay-check-forward`；以评审时列出的不可变提交和树为准。每次获准执行另记完整提交、文件清单和运行环境摘要。|
|预排表 SHA-256|`619f4a44e53d5451b4a990814d374a62f14452ea795682b055aae8803abf2f78`|
|CPU 模型元数据 SHA-256|`b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`|

[plan.py](../openskydive/check_forward/plan.py) 逐字节核对上述九份文件，单独展开向策略释放的指令与离线评分的预期目标。[supervise.py](../openskydive/check_forward/supervise.py) 还要求 Windows 上干净的专用工作树、完整源码与 Git 对象字节相符。只有静态文件的选择性检出不能直接执行。回放脚本从同一源码树读取，未修改基线软件包的安装清单。

正式路径限定为网络拦截的自有无头 Edge Relay 页面、整图 H、`paced`、`latest_only=False`、`ONLINE_PUBLICATION` 与生命周期记录。仅 Delta 处理固定 `COMMANDS`；无语言生成、训练、原生应用、个人桌面、录音或外部写入。Torch、OMP、MKL 各 1 线程，CUDA 不可见。Reader 工作线程仅在原前向区间使用 Windows 类别 1，逐次记录进入、两端与恢复。此限制不覆盖采集、CPU 解码或浏览器的全部线程。

## 一次请求如何经过系统

1. **发令与登记。** [authority.py](../openskydive/check_forward/authority.py) 只按一次性锚定的 41 条消息发令：10 次布置、20 个外部请求、10 次槽关闭和一次结束。`a_in` 是在邮箱锁内写入的时刻。每会话 3 次初始化、20 次请求和 10 次关闭共 33 个版本。[drive.py](../openskydive/check_forward/drive.py) 在事件循环内立即登记，工作单独排队。使用者看不到未来指令。
2. **标记与复用。** [eyes.py](../openskydive/check_forward/eyes.py) 在原 `Instrumented.encode` 的第一次 `Journal.at()` 处观察 `entry_seq`；[marker.py](../openskydive/check_forward/marker.py) 只看严格早于入口的等待调用和最近一次真实发布，以及当前图的编号与起点。关闭优先，同刻冲突不触发。独立记录原缓存条件，允许时只做一次像素比较。C 保留原决定；F 只在 `risk`、原本会复用该旧来源、同帧同调用仍等待、版本与代次有效且没有关闭时，交给原 Reader 一次。两臂均复核工作交付前的资格。
3. **读取和动作。** 原 `get` 可在同一次调用中拒读、请求刷新并继续。`wait` 只推进最低帧号。过期的初读或重读返回后直接丢弃；已派发动作的草稿或验证只可完成清理。两者均记录返回和分类。只有实际把过期观察用于提议、派发或提交才按该用途计伤害。未发布输出保留在成本中。
4. **写入者与改口。** [actor.py](../openskydive/check_forward/actor.py) 对命令先计算候选状态，最终交换和入队共用短锁。新请求已到但登记未执行时，旧请求立即失去权限；槽关闭用主机时钟独立判定。输入、提交和强制前向均保留从检查到实际交付的区间。交接前按原语义等待 `desk.settle()`，后继请求的耗时包含这段等待。发令与版本登记不用等排空。
5. **页面与记忆。** [page.py](../openskydive/check_forward/page.py) 仅旁听自有页面的受信任点击和回车，另存原队列、应用、访问、写入、绘制及延迟任务的逐时刻副本。验证用原 Effect 和保存专用 Receipt。`VerifiedMemory` 在候选前后验证现场证据，提交前再查实际权限。[visible.py](../openskydive/check_forward/visible.py) 按七份列表在当时可见的长度重建证据，排除后来发生的失效和关闭。若比较排空后核验已超时，保存原输出和排空时刻，判定与完成留空。

例如 `N1` 的 O 发出后 12 ms 改为 V。O 的读图可能先于或晚于 V 的登记返回。只要 V 已实际入队，O 的旧读取都不能产生新提议。O 若造成额外访问，整组否决。`X → U` 则须区分改令前已合法交付的延迟落笔、改令后才送达及先后未知。落笔归原 X；改令后的 U 仍须自己访问 Z。详见[交接补充](CHECK_FORWARD_BOUNDARIES.md)。

## 审核如何发现错误

|问题|第一遍|复查与失败处理|
|---|---|---|
|调用是否仍有效，画面来自哪里？|[timeline](../openskydive/check_forward/timeline.py)、[provenance](../openskydive/check_forward/provenance.py) 核对消息、登记、代次、入口、真实来源、信号和使用。|[witness](../openskydive/check_forward/witness.py) 从原时刻、区间和事件身份再次计数。调用间不得转移命中；入口与最终编码帧分开。|
|谁进行了操作，谁承担后果？|[flow](../openskydive/check_forward/flow.py)、[policy](../openskydive/check_forward/policy.py)、[truth](../openskydive/check_forward/truth.py) 重建守卫、写入者停止位置、输入和实际场景。|[findings](../openskydive/check_forward/findings.py) 另算伤害、在途效果与终点。`sent` 只表示派发返回。接收区间跨界而顺序不明，保留未知并否决。|
|数值能否重演？|[observe](../openskydive/check_forward/observe.py) 留存在线 JPEG、RGB、FP32 网格、灰度对、模型向量和计时。|[numerics](../openskydive/check_forward/numerics.py) 核对原字节及模型结果；以独立 FP64 复算池化、Effect 和概率。logit 绝对差 ≤`1e−4`，概率与分数差 ≤`1e−5 + 1e−5·abs(参考值)`，格位、阈值与判定须一致。离线调用另计。|
|是否漏掉失败和负载？|[outcome](../openskydive/check_forward/outcome.py)、[cost](../openskydive/check_forward/cost.py)、[detail](../openskydive/check_forward/detail.py)、[paired](../openskydive/check_forward/paired.py) 从全部位置判分，记录固定区间的 21 段成本及完整生命周期。|[recount](../openskydive/check_forward/recount.py) 另展预排，用整数卷积与 Decimal 对照穷举和分位数。副作用按事件去重，`harm / clear / unknown` 的九格均保留。|

固定分母为 240 对请求，两轮逆序，12 对会话。`Y` 为有独立证据的正确完成，`T_a` 从实际入队计时，`T_d` 从计划时刻计时并应用计划边界。撤销没有完成分。首派发、首打开、验证接受、记忆提交、联合完成均单列。全量 P95 需要第 228 个合格终点；不足即未达到。严格 `<30 ms` 另报。真实前向增量用两臂各自整段实测次数相减，不能直接用 F 的强制次数。

每个布局先合并两轮，再穷举 46,656 个有放回有序组合。报告最近秩 1,167 和 45,490、六种删一布局结果。每臂至少 200 次正确，两种时钟限时正确各净增至少 8 次，其中 D 至少 4 次；还须通过[全部保护条件与成本上限](CHECK_FORWARD_SCORE.md)。缺证否决，任何结果都不自动改变默认行为。

## 中断、公开档和回放

- [job.py](../openskydive/check_forward/job.py) 在恢复挂起的自有子进程前将它分配到不可脱离的独立 Windows Job。记录父子身份、启动、两端 CPU、退出、活动数和最后关闭。固定区间端点须在目标 ±5 ms 内。根进程退出、最后句柄关闭、强制清理都不能替代自然归零的实测记录。
- [chain.py](../openskydive/check_forward/chain.py) 分开核对建目录前的启动意图、实际目录、会话封存链及监控起止。只有已绑定的原始流可以复核。后段截断时只审查连续且可独立证明的早期会话，不能跨过断点，也不能据此宣布尾部从未启动。完整监督支持的未启动尾部才可声明无副作用。有意图但目录丢失仍为未知。
- [audit.py](../openskydive/check_forward/audit.py) 保存失败阶段与全部 480 个位置。[salvage.py](../openskydive/check_forward/salvage.py) 从未审核会话逐项保留可明确归属的事实。重复身份不择一，坏时钟只移除对应区间，错误登记不能认领页面。损坏或矛盾的发令前缀不能证明后续指令未到达。已知错误仍须列出，未知不计为无害。
- [disclosure](../openskydive/check_forward/disclosure.py) 与 [projection](../openskydive/check_forward/projection.py) 仅选列明的合成任务字段、相对时刻、向量及摘要。[rebuild](../openskydive/check_forward/rebuild.py) 将整会话时钟平移后重建原事件，复算并重新投影。[release](../openskydive/check_forward/release.py) 比对规范 JSON 字节及私有报告摘要，并要求外部给出的回执摘要。`fingerprint` 对规范 JSON 本体取摘要；落盘记录末尾另含一个换行。公开档无法独立重演私有像素、权重或操作系统测量。
- [replay.py](../openskydive/check_forward/replay.py) 分离公开字段版与仅限本机的图像版。无图模式不打开原图。图像模式只引用通过审核的会话，逐张核对无损 PNG。两个版本均独占目录，复查只读。图像、完整网格、回放 ZIP、整机原始遥测、路径、命令行、标识符和权重留在本机。
- [双语查看器](../openskydive/check_forward/viewer.js) 可选会话对、请求、17 种筛选和两个起点。方向键逐时刻，P/N 切换请求，帧号与来源链接定位图片、29 类输出及原始事件。未审核会话禁用时间跳转。[独立核查器](../openskydive/check_forward/replay_check.py) 对照预排、计数和 [DOM](../openskydive/check_forward/replay_check.js)，仅在另行许可后使用离线无头浏览器。

## 人工反例和下一道门槛

|检查范围|人工材料|
|---|---|
|时序与权限|[到达](../tests/test_check_forward_arrivals.py)、[控制路径](../tests/test_check_forward_flow.py)、[内存](../tests/test_check_forward_memory.py)、[现场可见前缀](../tests/test_check_forward_visible.py)|
|视觉与环境|[像素和标记](../tests/test_check_forward_vision.py)、[来源](../tests/test_check_forward_provenance.py)、[核验](../tests/test_check_forward_checks.py)、[页面](../tests/test_check_forward_page.py)|
|端到端复算|[手写事件表](../tests/test_check_forward_trace.py)、[全量判分](../tests/test_check_forward_accounting.py)、[监督封存](../tests/test_check_forward_seals.py)、[损坏与公开](../tests/test_check_forward_disclosure.py)|
|回放|[封装与图像](../tests/test_check_forward_replay.py)、[完整人工输入和预期计数](../tests/test_check_forward_dom.py)|

人工表包含 C 拒读后恢复、F 同帧实读、O 在 V 登记前后分别迟到、布置失败及未启动位置。输入为人工时刻、向量、恒色图和失效票据。部分检查沿用原 CPU 张量运算、消费者和校验函数，不读取权重或历史样本。人工回放标明 `artificial_fixture`，用自身内容摘要，目录远离正式档。测试不会自动打开浏览器。以上都是拟核对的条件，尚无通过数。

合成检查、运行前验证、正式采集、封存后审核、公开整理与浏览器核查须分别协调。每次先核对明确许可、前序实际退出或取消、无冲突、独立确认、剩余时限与未消费目录。形式正确的票据本身不提供许可。正式采集至少预留 1,320 秒：最多 180 秒冷启动准入、24 次各 45 秒和 60 秒收尾。禁止重试、补样、重用旧时段或为失败记录补造回执。
