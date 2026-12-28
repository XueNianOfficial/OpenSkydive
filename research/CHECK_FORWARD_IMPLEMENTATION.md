# Relay · 同帧前向的实现和复核

简体中文 · [English](CHECK_FORWARD_IMPLEMENTATION.en.md) · [设计](CHECK_FORWARD_PROTOCOL.md) · [交接边界](CHECK_FORWARD_BOUNDARIES.md) · [预排表](CHECK_FORWARD_PLAN.json) · [判分](CHECK_FORWARD_SCORE.md) · [证据规范](CHECK_FORWARD_LEDGER.md)

**修订版 1,413/1,413 项人工检查、进程监督和独立复核均通过。首轮监督失败仍保留。** `force01` 要回答：保存核验得到 `wait` 后，若新图本会复用过旧的视觉结果，当场对这张图做一次前向，能否提高全部外部指令的限时正确完成率？两臂持续取图。能否减少拒读、是否增加无用前向、是否耽搁改口后的操作，分别核对。

**已用真实 CPU 模型处理一张人工图。** 五项前向各完成一次，原独立复核因解释器路径检查失败。另批的只读诊断核对了路径差异和封存输出，结果通过。两份人工回放也已通过离线 Edge 核查。尚无正式 C/F 会话，无法估计提速或推荐 F。[历史结果](https://github.com/XueNianOfficial/OpenSkydive/blob/d203aae7edc54728bf6aef8b2f9108b3ced0c634/research/CHECK_ROUTING.md)用于提出假设。六个布局都已使用，不能据此报告新题能力。基线、客户端与默认调度保持原样。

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

## 首轮人工检查与监督失败

2026-12-28 UTC，[首轮实现](https://github.com/XueNianOfficial/OpenSkydive/tree/8eee5b214f25729b2385b7e13a6b937f5764ebee)按[单次许可](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8135982641)运行 `synthetic01`。01:56:29.293997 恢复工作器，01:57:04.223705 工作器退出 0，01:57:04.237776 封存。JUnit 与源码逐函数核对：14 份文件、118 个函数、989 个唯一用例，失败、错误、跳过和未运行各 0。预估的 977 漏算了两处 `*VISIBLE`，每处少 6 项；更正后无缺项或额外项。首次监督在核对 JUnit 前失败，计数由事后只读复查得到。

基础解释器使用 `CREATE_NO_WINDOW`，创建时即归入独立 Job，同时活动上限 1。挂起时累计、活动、限额终止为 `1/1/0`，根退出后两次取样及清理时均为 `2/0/0`。原监督因 `ValueError: unverified natural exit` 退出 1，未强制终止，句柄已关闭，`natural=false`、`passed=false`。[原始结论](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136124574)保持失败。按[统计定义](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_accounting_information)，受限且未成功加入的尝试也可能增加累计数。第二项身份及是否执行了业务代码均未知。[独立空启动对照](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8137202941)只支持修改下次监督方式，无法补证首轮。

|首轮本机材料|SHA-256|
|---|---|
|533 件源码清单|`6c0a07715ea6ed0d4e1f91339775e9ea25122a0f33f90ef7d65affffa56bfdc0`|
|启动记录|`737f269f327db8626fdab022e82ff94da1eae79001ce853f2d0ca8e9d9f3b14d`|
|控制台|`a20bbf7cc4d8f87af52009f165699e2b136e0cd40120da0b458fc11a8d2276e5`|
|JUnit|`79e8391657fa38231f996a34e26aab6dd8d5f25544ad984df508c880aa01eb9a`|
|退出记录|`1aee40dd034f8a04ff2739482806b61708359f93f1a44ecafa97dc5272830b6f`|

## 修订版的检查范围

- [改口](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136071872)：两遍分别按后继实际入队和首个撤权守卫核对。只有明确由该后继阻止且仍在槽内，才记拦截。`before_input` 表示零次输入；X 选中旧文或写入草稿后未送回车，记 `partial_input`，也可算交付前阻止。O 只认首次输入前阻止。主动 `wait`、布置失败、其他停止、已交付、过期交付和交付未知分列。视觉复用或交接拒绝不能证明拦截，后一个同刻守卫不能替换首个原因。`Y`、时限和分母不变。
- [中断归属和截止](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136163651)：用登记版本、发令序号、槽、写入者、获准派发和实际派发编号归属。删去 `journal.actions` 首项或中间项不能转移回车、访问或写入。重复或逆序的输入与增量取消冲突双方的认领，安全字段保留在会话 `unclaimed`。其他伤害逐项匹配获准用途及标签。锁内检查通过后跨截止的交换保留真实状态，另在事后否决；人工时钟覆盖交换前后 `h−2`、`h−1`、`h`、`h+1` ns 及下一请求所见状态。
- [缺失和负载](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136216721)：只有无冲突的连续发令前缀才能证明未到达；核对 `journal.requests`、守卫 `latest`、接收、登记及关闭。缺主机 T0 仅保留发令相对间隔，禁止补请求和页面时刻。附表逐臂分列预排、观测、缺失，另列发起调用、实际读到及初读有效的请求数。每臂仍有 240 个位置、120 个后继、U 24 个、U180、U220 和 V 各 12 个。39 个阶段间隔、等待、排空和配对差均保留缺测。连续 Job 样本的累计减活动数不得倒退。
- [回放](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8136281653)：人工 D 在 481 ms 返回，按入队和计划分别为 320、321 ms，均未严格达标。R 的读取在 2,624 ms 中止，2,631 ms 才发布的结果不能补作实读。下表为 Python 和浏览器分别核对的人工筛选集合，每项合计 240 对；17 种有匹配，16 种有排除。`late`、`timeout`、`difference`、`gap`、`uncovered` 的五组额外空集仅在 Python 中核对。

|筛选（每一种）|匹配|排除|
|---|---:|---:|
|`all`|240|0|
|`failed`、`missing`|239|1|
|`partial`|220|20|
|`revisions`|72|168|
|`unknown`|20|220|
|`difference`|2|238|
|`late`、`timeout`、`harm`、`eligible`、`forced`、`reject`、`gap`、`uncovered`、`wait`、`cleanup`|1|239|

## 第二轮人工检查及独立复核

`synthetic02` 使用[受测提交 3146010](https://github.com/XueNianOfficial/OpenSkydive/tree/31460104f37c903163f7278ee197e947d8a115aa)，树 `60174acb82fa1a1f456bc0172349af78c89a5d1e`。[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139735601) · [批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139782287) · [执行确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139807999) · [退出报告](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8139835976)。2026-12-28 UTC，单次离线 CPU pytest，05:05:44.413135 恢复工作器，05:06:12.061354 根退出 0，05:06:12.064773 关闭 Job，05:06:12.426803 封存。监督和单独只读复核均退出 0。允许其他非性能工作并行，以上时刻只用于核对出入账。

14 份文件、167 个函数，预排、收集、JUnit 唯一记录、执行和通过均为 **1,413**；失败、错误、跳过、未证实执行、缺项和额外项均为 0。独立核对控制台、JUnit、逐函数展开、533 件输入和 5 份本机脚本一致。两版有重叠用例，不能将两轮通过数相加。下面每项计数对应右列同一顺序的文件。

|检查范围|通过数|人工材料|
|---|---|---|
|时序与权限|74、62、49、75|[到达](../tests/test_check_forward_arrivals.py)、[控制路径](../tests/test_check_forward_flow.py)、[内存](../tests/test_check_forward_memory.py)、[现场可见前缀](../tests/test_check_forward_visible.py)|
|视觉与环境|71、47、94、71|[像素和标记](../tests/test_check_forward_vision.py)、[来源](../tests/test_check_forward_provenance.py)、[核验](../tests/test_check_forward_checks.py)、[页面](../tests/test_check_forward_page.py)|
|端到端复算|121、109、98、448|[手写事件表](../tests/test_check_forward_trace.py)、[全量判分](../tests/test_check_forward_accounting.py)、[监督封存](../tests/test_check_forward_seals.py)、[损坏与公开](../tests/test_check_forward_disclosure.py)|
|回放|41、53|[封装与图像](../tests/test_check_forward_replay.py)、[完整人工输入和预期计数](../tests/test_check_forward_dom.py)|

人工表还包含 C 拒读后恢复、F 同帧实读、O 在 V 登记前后分别迟到或主动 WAIT、X 的 0/1/2 次输入与完整回车、布置失败及未启动位置。输入为人工时刻、向量、恒色图和失效票据。部分检查沿用原 CPU 张量运算、消费者和校验函数，不读取权重或历史样本。人工回放标明 `artificial_fixture`，用自身内容摘要，目录远离正式档。测试不会自动打开浏览器。

例如，人工 X 于 6,385 ms 被阻止，晚于 U 的实际入队 6,381 ms。输入调用为 0 次时归为输入前阻止，1 或 2 次时归为部分输入，U 的排空等待交集均为 2 ms。另一组回车已合法交付，6,551 ms 才落笔，归 X 在途写入，U 的排空交集为 159 ms。区间跨改令或交付不可信则保留未知。O 在 V 前已自行 WAIT，不得计为拦截。以上均为手写时钟。

本轮用基础解释器、`DETACHED_PROCESS`、显式标准句柄、创建时原子归属和同时活动上限 1。只用创建时持有的根进程句柄核对映像和创建时刻。挂起 1 次、恢复 1 次、工作期 105 次、排空 1 次，共 108 次，信号、成员清单与前后记账一致，累计恒 1，末端 `1/0/0`，无强制终止。此单工作器约束只适用于人工 pytest。原始本机材料独立留存。

|第二轮材料|SHA-256|
|---|---|
|受测提交 533 件源码清单|`2bca9c12087635d8da7eb81b07e7b541273d2adf8bbb75e5aee3643fa076aa30`|
|静态逐函数展开|`98f2bb443c453ae38fcdbd9fe4ee16fc3eb8141550d7ab92497638838caa3b9d`|
|启动记录|`8d0d2a0834dab15cc71d9b997051dcd399abad2e0132425e50034df692dc8715`|
|控制台|`d1d45435a562e9d4b7bcb66eb79f8303f0d0d81ae3504dc7388ab95cec7b1823`|
|JUnit XML|`d9087290433f180f8cf37ce6a03830f7db7ca7591fdb8ab97cacc7eaf401bf2f`|
|JUnit 对账|`d7187878ddc24402f717e3d9794cfefcdaaf155ca899da738e55774a071373b1`|
|逐样本日志|`709191fc59395a700d020357feb381538bad307e64f44af4c45c777abf031529`|
|Job 回执|`235c0f6c0539486e269e90ad5f46f9b5759876cc3565656a6fa12442707b3bc8`|
|退出记录|`0c9a47b7f2dadbccd2aafcb9c05762c32ef266f65702f228beab56c3201d99ab`|

## 人工回放实测：`dom01`

2026-12-28 UTC，[受测提交 e02a2fe](https://github.com/XueNianOfficial/OpenSkydive/tree/e02a2feb254bcabccf3fef4f7c129d66a2a69a32)，树 `6ed801113312c78768ae340daf7310887cfa53d3`。相对 `3146010` 仅两份实施说明改变。各次运行使用各自的清单。[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140202000) · [批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140252521) · [窗内确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140298751) · [实退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140322642)。[首次确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140289634)在 GitHub 记为 05:28:57，早于窗口 3 秒。工作器在 05:29:25 的窗内确认后才启动。

一次工作器依次生成[无图和恒色图两份人工输入](../tests/test_check_forward_dom.py#L141-L185)，各以自身内容摘要调用一次 [exercise](../openskydive/check_forward/replay_check.py#L312-L455)。Playwright `1.66.1`、无头 Edge `159.0.4402.78`，禁 GPU、离线上下文，仅允许当前 HTML 和列明的 PNG。两种语言、两份回放的计数逐项相同。**下表每行均为一份回放的一种语言，两起点合计**；同一请求在不同视图重复显示。

|核查内容|实测|
|---|---|
|12 对会话 × 20 对请求 × 两臂 × 两起点|960 面板，其中 880 个未审核；每面板 57 格，共 54,720 格|
|时间轴与链接|1,942 步、3,884 次光标检查、3,425 次时刻跳转、472 次帧跳转|
|逐帧与原字段|30 帧、870 个类别值、1,527 次原字段展开、800 条事件|
|调用与动作展示|46 次读取调用、12 个动作、14 次 Effect、34 次 Delta、4 次 gate|
|部分证据|2 次未认领事件展示、2 次发令前缀展示、8 条消息|
|筛选|17 种逐项核对完整位置集合、前进和后退；`all` 是唯一没有排除项的筛选|

例如 `P02F` 只剩四条相对发令消息，缺少主机 T0。首个请求展示发令前缀和未认领的点击，其余请求保留会话链接；没有补时钟或启用未审核的跳转。每份最终页面另核 390、820、1440 三种宽度。有图版还主动触发一次图片错误，确认停播并在切换语言后保留警告。

|本机人工材料|无图|恒色图|
|---|---|---|
|ZIP 成员 / 观测到的不同本地 URL / 外部请求|1 / 1 / 0|34 / 11 / 0|
|内容 SHA-256|`064026f99e491645c965464cbc78714845c412cb92e89b0f604da2552828eb98`|`76795b44d9cf7b89167b98388d7f84f07cb38b555729b1e62198c79449e9147f`|
|ZIP SHA-256|`c146c510a9a6c7806a3901b26b7651e76447558b5db1c66d74429be599012255`|`41165210832a62c3fbdbbf367430dafb6b3d9e5df5e02019f317a65630899bcc`|
|DOM 结果 SHA-256|`99a1d9a693afe3a5d7be33ce3c0a56063367ed82b93abe7e8a5216895bbb84af`|`2fcf8cc4c8459ca9e2fc3dc3efd6f03dd28f6ccc80e664ab84c5745435310459`|

观测到的 URL 不能证明浏览器解码了全部图片。另一次标准库只读复核逐项比对 HTML、ZIP、33 张 PNG 的像素与 65 个源文件。还原人工资产标识后，两份非图像证据的规范字节相同。独立复核从事件和控件规则重算跳转次数，全程没有再启动浏览器或生成夹具。

05:29:46.963699 恢复，05:29:57.097116 根进程实退，05:29:57.126537 关闭 Job，05:29:57.517942 封存，05:30:06.492455 只读复核通过。工作器、监督和复核均退出 0。浏览器需要多个进程，本次私有 Job 未设同时活动上限。挂起、恢复、工作、排空各 1、1、74、2 次，取样峰值 12 个成员，末两次名单空，累计、活动、限额终止均 `24/0/0`，未强制清理。只能确认本 Job 实测自然归零，采样之间的进程身份未逐一核实。以上时刻只用于监督。

|本机记录|SHA-256|
|---|---|
|受测提交 533 件输入清单|`e0e825ac2f35d77f2efa4ad0cd9d648aee61d189e433e5cbf8eaf71472679019`|
|九份私有脚本清单|`b4f601234b67458236f19a36d22d96912248f64832b1590f4cf8f7876085d296`|
|DOM 检查脚本|`ae2802b9e44cb9804963103b626726d0a145b5288ca3795afad0c30a6e06020b`|
|逐样本日志|`6e85a00577fed337b519d35d15d414d81b29803ea8a5e0cf12405a9ee421c01f`|
|Job 回执|`8e9c6b36f06e1414a74254b5be31fdfd7c2a60bae22e75d8d6e5b174fe0c355a`|
|退出记录|`01bf8ef74a6d1809713943683b3e730bd58daa81444f134be1f7469393c14ea0`|

## CPU 模型预检：`preflight01`

**原工作器与监督通过，同窗独立复核失败。** 2026-12-28 UTC，[受测提交 45612c5](https://github.com/XueNianOfficial/OpenSkydive/tree/45612c5a610cb66c491657af24bcd675a2ebc99f)，树 `da9aead802ecfa5489303fb2c076c94705d6737a`。[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140650510) · [批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140669857) · [窗内确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140702390) · [实退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140725215)。相对前两次受测版本，仅两份实施说明改变，三份输入清单分别按 Git 字节核对。

一次工作器读取九份权重和四份训练元数据，核对原指纹后建立独立副本。[原加载入口](../openskydive/check_forward/collect.py#L31-L73)加载 10 个 CPU 模块，Reader、Effect、Receipt、gate、Delta 各执行一次。输入为固定的 240×144 字节阵列，每字节展开为 4×4 同色像素，RGB 三通道相等。Effect 对同一观察使用目标 A 和 `save`，Receipt 比较同一图，Delta 从空状态接收空事件，输出状态丢弃。未运行 Relay 场景、发令、采集、训练或任务判分。

工作器记录 CPython 3.12.13、Torch 2.12.1+cu132、OpenCV 4.14.0、NumPy 2.5.5、Pillow 13.0.0、Playwright 1.66.1。Edge 159.0.4402.78 取自安装文件版本，未启动浏览器。CUDA 未初始化，Torch、OMP、MKL 各 1 线程，OpenCV 32。Reader 工作线程在[前向期间](../openskydive/check_forward/observe.py#L90-L119)从两类各 16 个逻辑处理器限至类别 1 的 16 个，两个端点均为类别 1，随后恢复。

05:49:28.923233 恢复，05:49:35.175410 根进程退出 0，05:49:35.205674 Job 关闭，05:49:35.509042 封存，监督退出 0。取样 50 次，成员峰值 4；末两次名单空，累计、活动、限额终止为 `22/0/0`，无强清。根身份和本 Job 的自然归零有记录。7 条本地 Git 调用不能逐一解释所有历史成员。

05:49:42.056899 原标准库复核退出 1。输入、封存及 Job 核对通过后报 `ValueError: incorrect worker program or venv`。该条件合并了启动参数、解释器与依赖检查，没有保存原复核进程每一项的当时值。后续的副本、像素及模型输出检查在本次复核中均未完成。保留原判和所有原始文件。

|本机记录|SHA-256|
|---|---|
|受测提交 533 件输入清单|`7b5532ff51cbc8ee0901b9b8891329789183774c5f258a743ee710f63095cc75`|
|12 份私有脚本清单|`b2ff256ae08cdce1e98d87608f6ee05784855015c4a607819f9a250f07d2f5eb`|
|模型元数据|`b51315d97766278793f100eb742c8c0926a220cc36115b80ee1b1b8a750dc7c3`|
|13 份独立副本清单|`0ef130852840f3d2ddee9faf244d5451a724217b0c8f64a1c3514deb459a42b9`|
|原图 960×576|`0a451c7202d3790ef11fa5152eb081d4073f7d9cb54f17a8734a92b9a0cff615`|
|Reader 输入 480×288|`19cb9484a5f9f4deb3afcf6a8d7cc7c0b95d3bb715dca5d7ff73438c89b9f3b0`|
|Reader 完整 FP32 网格|`75368315c0757c12d05dcd6a5965a3e67e692aebed2fc43d4ef94c4cae5871f6`|
|Receipt 两个灰度平面|`c5c15885f2a2e4a3c38d17879436ef37f5f5ed439eac1c21f4a3368862884ca5`|
|工作器记录，含五项输入输出或其引用|`fda6cb4bf4294850685e49bacdfc4f8ec22e6f57dea9f082cbbe69c043b0b357`|
|Job 回执|`1ce27e71fcf2f21b0509fc8ec8df766f08d5adfcce788a7699399cf24a1e41d9`|
|监督退出记录，不含稍后的独立复核|`fa508e52c587dae8231dc61f3bcd58673ad11f36c571528ddd9122d3bcbe73a3`|

## 解释器路径和原始输出：`path01`

**另批的一次只读诊断通过，原复核仍为失败。** 沿用 `45612c5`、原 533 件清单、原 12 份脚本和所有数值判据，仅增加诊断入口。[申请](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140784321) · [批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140930043) · [确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140952348) · [实退](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8140971101)。

工作器使用严格解析后的基础解释器。原复核从配置中的 `home` 启动；这个目录是指向带补丁版本目录的 Windows 联接。复核前段比较解析后的路径，后段直接比较路径对象。新诊断逐一比对封存的虚拟环境入口、虚拟环境目录、基础目录、基础解释器。当前按配置别名比较为 `真/真/假/假`，按物理路径比较为 `真/真/真/真`。`samefile`、严格解析、二进制摘要、版本、六个依赖名和启动参数均符合。该差异足以触发原错误，无法追溯原复核每个子条件的现场真值。

从同一物理解释器启动后，原 `extra()` 严格检查通过。标准库逐行展开人工字节，原 RGB、半分辨率输入和两个灰度平面逐字节一致。13 份隔离副本及训练条件、六个软件入口、字体、调用次序和线程恢复均相符。网格 30×540 共 16,200 个 FP32 值均有限。逐格重算 softmax 后，29 类的最大值格位及阈值判断一致。

|由封存数据复算|最大绝对差|
|---|---:|
|Reader 逐格归一化与最大值汇聚|`1.927144814171597e-10`|
|Effect 三项 logits 的 softmax|`5.228187471839618e-08`|
|Receipt 单项 logit 的 sigmoid|`8.65652341475176e-12`|

各分数和概率均符合 `1e−5 + 1e−5 × abs(参考值)`；Effect 输入与原判定一致。另核 gate 与 Delta 的输入和原始 logits 对应关系、隐藏向量 32 项和矩阵 8×12 的格式与有限性。只读诊断没有加载权重或重做前向，未独立重建从像素到网格的映射，也没有验证真实场景正确率。上述 UTC 间隔仅供监督。

06:02:02.418519 恢复，06:02:02.694963 根实退，06:02:02.722277 Job 关闭，06:02:02.871906 封存，根与监督均退出 0。挂起、恢复、工作、排空各 1、1、2、2 次，累计始终 1，末两次 `1/0/0`、名单空、无强清。

|本机记录|SHA-256|
|---|---|
|13 份私有脚本清单|`0f790739ea3a6dbbc82f0441b229a84ca72ed4508a1bbac082020402dcca74ab`|
|诊断记录|`3623f6ca40546a5aa4591057eea3a84d16d418ba4c9cac0cede0e25487472328`|
|Job 回执|`ab958ca82a4ab009e05cdc98faf519d1a65142a5a5e41563549bf35245149224`|
|退出记录|`dbcc35aac4372be763d7f4d1ba0c470fca2de8fc4f9f076bbeddb653f9cf9460`|

## 后续门槛

合成检查、运行前验证、正式采集、封存后审核、公开整理与浏览器核查须分别协调。每次先核对明确许可、前序实际退出或取消、无冲突、独立确认、剩余时限与未消费目录。形式正确的票据本身不提供许可。正式采集至少预留 1,320 秒：最多 180 秒冷启动准入、24 次各 45 秒和 60 秒收尾。禁止重试、补样、重用旧时段或为失败记录补造回执。
