# 冻结 Qwen 的 CUDA Graph 解码与浏览器实测

简体中文 | [English](./FASTDECODE.en.md) · [视觉与语言协议对照](./PAIRED.md) · [解码器](../openskydive/fastdecode/graph.py) · [动作审计](../openskydive/fastdecode/decisions.py)

**2026-12-26，复用固定前缀可以更早派发，也造成了 7 次额外访问。** 第二批配对中，固定前缀流式在固定题和较长的新布局题上首动作中位数为 32.666 和 26.245 ms，最终通过 109/112、44/48；同批双图流式全部通过。首动作可能只是翻页。固定前缀流式在 30 ms 内实际派发打开且整题严格通过的只有 10/112、19/48。保留原入口，两种加速路线均供独立实验。

## 从提交到验证

隔离的无头 Edge 自有页面，真实 BF16 Qwen、CUDA Reader、CPU Effect 与 Receipt。每题四轮，四条件次序平衡；输入、页面种子、故障、常规视觉限频、单写入者和 [Relay 判分](../openskydive/relay/evaluate.py) 一致。`eager` 用原始动态缓存，`graph` 复用预填充和单步两张图；`stream` 发布已解析的完整前缀，`buffer` 等完整输出。动作只发生在虚构页面内。下表为毫秒 P50 / P95，计时从任务提交开始；改口列从新请求提交开始，排除停止。

| 题集 · 条件 | 首动作 | 首次派发打开 | 改口至新动作 | 停止至结束 | 整题 |
|---|---:|---:|---:|---:|---:|
| 固定 · 原始流式 | 142.5 / 222.4 | 179.6 / 275.1 | 186.6 / 247.7 | 24.8 / 52.2 | 483.2 / 669.5 |
| 固定 · 原始整段 | 297.5 / 463.5 | 333.2 / 489.1 | 166.2 / 302.6 | 16.6 / 18.2 | 596.3 / 851.4 |
| 固定 · 双图流式 | 36.4 / 69.8 | 73.2 / 133.2 | 47.0 / 54.3 | 17.6 / 19.9 | 303.0 / 490.2 |
| 固定 · 双图整段 | 69.5 / 102.4 | 101.7 / 148.5 | 49.8 / 68.9 | 16.3 / 17.5 | 339.3 / 517.1 |
| 新题 · 原始流式 | 138.7 / 215.1 | 180.1 / 264.9 | 181.3 / 224.3 | 57.9 / 58.8 | 860.0 / 1218.3 |
| 新题 · 原始整段 | 590.2 / 953.1 | 623.5 / 975.9 | 372.8 / 535.8 | 18.3 / 18.9 | 1075.0 / 1577.5 |
| 新题 · 双图流式 | 36.6 / 71.5 | 73.3 / 102.5 | 45.1 / 57.1 | 18.2 / 19.9 | 480.8 / 667.8 |
| 新题 · 双图整段 | 135.5 / 219.6 | 175.4 / 263.3 | 80.8 / 107.5 | 17.1 / 18.7 | 584.0 / 812.0 |

- 每个条件固定最终 112/112、严格 92/112、改口 32/32、停止 8/8；新题最终 48/48、严格 40/48、改口 8/8、停止 4/4。严格失败来自误切窗口或截断后补救，固定为 5、8、22、23、24，新题为 103、108；重试各 52、20 次。没有失效后新增旧派发或陈旧观察通过。双图流式另拦截 106、40 次复用旧编码的验证读取。
- 在同一题同一轮内先相减，再按题重采样 2,000 次。双图流式减原始流式，固定首动作中位差 −106.041 ms，95% 区间 [−123.536, −100.748]；整题 −159.337 [−183.776, −140.320]。新题分别 −101.982 [−120.508, −97.988]、−378.421 [−456.138, −265.572]。双图整段减双图流式的整题中位差 +39.105、+111.022 ms。题型、布局和机器有限，重复轮次共用题目。
- 双图流式首个有效目标从**解码入口**算为 35.417 / 46.597 和 35.765 / 47.198 ms；从对应请求提交算为 36.229 / 47.013 和 36.354 / 48.418 ms。发布至同版本首次派发中位数只有 0.300、0.321 ms。直接打开且无先行翻页的首动作中位数 36.455（48 条）、36.609（24 条）。固定 99 条在语言结束前派发，其中 55 条已经派发打开；新题均为 48 条。首次**验证接受**打开为 155.970 / 283.644（104 条）、137.725 / 289.718（44 条），停止题中断了打开验证。
- 工作线程在约 30 ms 提交早期改口。双图流式实际中位数 30.761、30.653 ms，全部 8、4 次早期改口前都没有旧输入。新题 `r02-c109-eager_buffer` 实际 56.842 ms，保留。剩余改口或停止由首次打开触发，允许已派发操作完成。双图流式分别有 29、12 次在解码中取消；其中 24、12 个在途非 EOS 结果被丢弃，另 5、0 个未发布结果为 EOS。失效至原解码返回 7.821 / 10.259 和 5.894 / 10.444 ms。取消检查发生在主机，已提交的 CUDA 工作会跑完。
- 双图流式 Reader 1,863、1,160 次；CUDA 事件 0.994 / 1.962、0.970 / 2.002 ms，从采集开始到预测就绪 17.485 / 22.360、18.669 / 23.239 ms。两批所有缓存复用对应的采集 RGB 与源帧一致。整卡采样最低剩余显存 15,668、16,009 MiB，没有触发试验内压力剔除。主机提交区间或单流 CUDA 事件不足以证明不同流的内核同时执行。

## 纯语言消融与差异

`graph02` 对比 82 个去重输入：固定及新题的原指令与改口去除便签、硬停止后得到 50 条，另有固定种子生成的 32 条重复、改口或多目标指令。每条在四条件各推理一次。原始、静态和仅单步图的预填充都走逐算子提交。双图对预填充也做回放。主机计时包括分词、生成、前缀解码和 EOS，排除聊天模板拼接、加载、预热和离线解析。

| 条件 | 首 token | 后续单步 CUDA（含 EOS） | 完整生成 | 与原始 ID 相同 | 相同 ID 的配对中位加速 |
|---|---:|---:|---:|---:|---:|
| 原始 | 74.633 / 114.673 | 45.006 / 67.474 | 329.084 / 755.323 | 82/82 | 1.000× |
| 静态缓存 | 69.178 / 93.578 | 43.227 / 64.327 | 319.987 / 740.179 | 79/82 | 1.054× |
| 仅单步图 | 70.690 / 128.317 | 10.225 / 10.922 | 135.387 / 239.324 | 79/82 | 2.497× |
| 双图 | 23.631 / 25.473 | 10.237 / 10.965 | 80.234 / 182.121 | 79/82 | 3.987× |

双图 82/82 首 token、506/506 后续 CUDA 区间低于 30 ms，完整生成 0/82。解析后四组 82/82 一致。输入 1、59、75 的原始 `邮件|收藏`、`主页|主页|邮件`、`搜索|搜索|相机`，静态三组均改用 ` | `。分隔符 ID 91 改为 735、220，共多 5 步。静态缓存单独运行时已有差异，尚不能归因于某个浮点算子。静态三组彼此逐 token 一致。计划一致只衡量相对原模型的保真度；[协议对照](./PAIRED.md)保留了重复、改口和作废失败。

浏览器中只比较两侧都完整返回的同提示同版本解码。固定流式 100/104、整段 132/136 逐 ID 相同，差异均为第 1 题的空格，解析分别 104/104、136/136 相同。新题流式 44/44、整段 52/52 逐 ID 相同。任一侧取消的固定 40、8 对和新题 12、4 对单列。使用本地分词器复核两批含预热共 808 条解码的原文及已记录前缀。

**原版本已发布的目标有差别。** 所有改口与停止都按请求版本重算，包含解码先于失效结束的情况。[固定题流式](./paired/speedfixed01-revisions.json)原始与双图的旧文本有 27/40 对不同，已发布序列 20/40 对不同，其中 11 对只有原始组解码在途时被打断。[新题流式](./paired/speedheldout01-revisions.json)分别为 8/12、2/12。两批整段发布差异均为 0。所有配对的旧目标实际消费和派发均相同，改口提交后无旧发布、旧消费或新发出的旧动作。[冒烟复核](./paired/speed01-revisions.json)另计。

## 去掉填充与复用固定提示

[第二批纯语言实验](./paired/header02.json)在同一批 82 条指令上重新配对。除原始和双图外，加入按实际长度捕获的 `aligned` 和从固定系统提示的前 128 token 恢复的 `header`。二者都不填充。完整固定头长 150 token，每次先在 CPU 核对头和已捕获长度；遇到不匹配就拒绝。初始化时只输入固定提示，复制 KV、卷积、循环状态及长度。每次预填充从只读副本还原，用户内容从未写入该副本。[代码](../openskydive/fastdecode/header.py) · [可解析时间](./paired/header02-availability.json)

| 路线 | 首 token | 首个可解析目标 | 目标 <30 ms | 完整生成 | 与原始 ID 相同 |
|---|---:|---:|---:|---:|---:|
| 原始 | 139.621 / 151.723 | 228.961 / 320.460 | 0/82 | 566.370 / 1411.241 | 82/82 |
| 双图 | 23.756 / 24.817 | 34.224 / 45.259 | 0/82 | 76.513 / 177.794 | 79/82 |
| 等长无填充 | 23.398 / 24.447 | 34.040 / 45.135 | 0/82 | 75.486 / 178.618 | 81/82 |
| 固定前缀 | 14.652 / 15.624 | 25.316 / 36.165 | 69/82 | 66.884 / 166.400 | 80/82 |

「可解析」取首段末尾分隔符到达的时间，无分隔符则取完整有效生成结束。由真实前缀时间戳事后重算，尚无该路线的视觉或派发开销。固定前缀对应完整生成 15/82 低于 30 ms。与双图 ID 相同的 79 对，首 token 和整段中位差 −8.972、−8.780 ms。原始路线比第一批慢，只在同批内比较。19 种输入长度共新增 38 张图，额外准备 9.482 s；固定前缀建种 125.980 ms，整卡采样最低剩余 16,364 MiB。仅支持已捕获形状。

所有解析计划与原始一致。无填充后仅输入 1 的 ID 仍不同。固定前缀条件除 1 外，输入 47 的 `喜欢 | 邮件 | 下载` 变为 `喜欢|邮件|下载`。说明去掉填充和复用前缀都可能改变分隔符选择。只有单台机器和一个模板，尚不能保证任意输入逐 ID 等价。

## 固定前缀闭环：提前派发的代价

[冒烟](./paired/prefix01.json)共 16 次，比较同一模型的原双图与复用固定前缀，两种实现分别按流式与整段发布。预先捕获 160–184 共 25 种输入长度。逐次记录实际选中的路径，实验前后对全部种子张量做摘要比对。保留相同视觉限频、页面、判分和工作线程 30 ms 改口。

`r01-c025-header_stream` 在 28.4425 ms 发布邮件 D，28.8143 ms 发出打开操作，30.7722 ms 收到改口，64.5351 ms 派发函数返回。页面实际访问 `DF`，原判分只接受 `F`。这次到达正确的最终窗口，仍然判失败。失效后新增旧派发为 0。派发返回时刻只说明主机完成了调用，日志没有给出浏览器接收点击的精确时刻。固定前缀流式首动作低于 30 ms 的 2/4 中包含这次失败。其余三组均最终 4/4，冒烟不能用来推断总体效果。[原始](./paired/prefix01.jsonl.gz) · [改口](./paired/prefix01-replacement.json) · [发布与消费](./paired/prefix01-revisions.json) · [决策](./paired/prefix01-decisions.json) · [打开](./paired/prefix01-opens.json)

### 正式批：四条件、四轮，保留所有失败

仍用原来两套题，每题每条件四次。第二套在此前实验已使用，不能视作全新盲测。`header` 核对 150 个系统 token，仅复用前 128 个的状态。各批四组共用驻留权重和图；固定题和新题的 25 种长度额外准备分别为 5.995、3.307 s，建种 125.100、86.992 ms。种子前后摘要相同。压力筛查保留 448/448 和 192/192。下表每项时间为 P50 / P95（ms），统一从最初提交起算。首次验证接受取最早获 `accept` 的打开；因停止等缺少此事件，两套题各组分母分别为 104、44。

| 题集 · 条件 | 最终 / 严格 / 改口含停止 | 首动作 | 首次派发打开 | 首次验证接受打开 | 整题 |
|---|---:|---:|---:|---:|---:|
| 固定 · 双图流式 | 112 / 92 / 40 | 39.778 / 75.400 | 94.255 / 140.962 | 194.214 / 332.226 | 377.810 / 622.803 |
| 固定 · 双图整段 | 112 / 92 / 40 | 74.430 / 110.363 | 118.518 / 178.389 | 219.557 / 393.985 | 412.781 / 650.702 |
| 固定 · 前缀流式 | 109 / 89 / 37 | 32.666 / 64.491 | 79.925 / 130.921 | 188.657 / 332.376 | 371.330 / 598.409 |
| 固定 · 前缀整段 | 112 / 92 / 40 | 64.154 / 99.948 | 112.194 / 165.741 | 214.449 / 364.336 | 407.445 / 604.929 |
| 新题 · 双图流式 | 48 / 40 / 12 | 34.050 / 69.441 | 72.893 / 102.079 | 149.887 / 318.269 | 558.419 / 773.324 |
| 新题 · 双图整段 | 48 / 40 / 12 | 126.998 / 197.630 | 176.371 / 248.615 | 242.767 / 400.250 | 643.014 / 927.132 |
| 新题 · 前缀流式 | 44 / 36 / 8 | 26.245 / 38.812 | 56.155 / 101.221 | 148.139 / 297.724 | 533.132 / 787.858 |
| 新题 · 前缀整段 | 48 / 40 / 12 | 114.334 / 187.278 | 165.810 / 240.425 | 234.644 / 392.052 | 647.731 / 936.639 |

- 固定题分母 112 / 112 / 40，新题 48 / 48 / 12。各组分别有 52、20 次重试，失效后新增旧派发和陈旧观察通过均为 0。固定前缀流式 51、38 次首动作低于 30 ms，分别有 32、15 次翻页，19、23 次打开；其中最终通过 48、34 次，严格通过 39、27 次。前缀整段为 5、0 次首动作低于 30 ms，双图两组均为 0。所有组的首次验证接受均超过 30 ms。
- 双图流式换成前缀流式：预填充 CUDA 区间中位数固定 24.800→15.123，新题 21.549→13.477 ms。前缀流式从解码入口计首 token 中位数 16.261、14.631，首次发布 28.036、24.550；从各版本提交计首次发布 29.221、25.314，发布到派发 0.444、0.412 ms。这几项按有对应事件的解码或请求统计，不能相加作为整题中位数。
- 按同题同轮计算前缀流式减双图流式，按题重采样给出 95% 区间。首动作配对中位差固定 −9.229 [−9.641, −8.003]，新题 −7.993 [−8.743, −7.628] ms；整题 −8.284 [−12.807, −5.591]、−3.391 [−12.511, 7.096] ms。整段对应整题 −11.034、−10.292 ms。仅比较双方完成的流式试次，整题中位差 −9.331（109 对）、−4.450（44 对）ms。排除所有定时改口题后为 −8.284（104 对）、−4.450（44 对）ms。后两种都是敏感性分析。
- 对所有改口（排除停止），前缀流式至新动作 P50/P95 为 55.689/73.923 和 58.138/74.437 ms。相对双图流式的配对中位差 −0.331、+13.765 ms；新题只有两道改口题。首动作提速不能推断改口响应也提速。

**访问顺序失败。** 固定题第 25 题第 2–4 轮在 27.1452–29.7034 ms 打开邮件，30.5042–32.4446 ms 才提交改口，访问 `DF`，期望 `F`。新题第 109 题四轮在 24.7661–28.3932 ms 派发打开搜索，30.7358–31.4241 ms 改口，实际 `AKDH`，期望 `KDH`。这 7 次旧派发均在改口后才返回；最后窗口全部正确，均按原规则失败。双图流式和前缀流式的改口前发布序列分别在 12/40、5/12 对不同，实际消费和派发仅在这 3、4 对不同。各组新请求提交后旧发布、旧消费和旧派发均为 0。未来改口无法从相同的历史输入确定；后续要分开衡量模型建议和允许改变页面的时间。

**解码与发布分开审计。** 本机分词器复核含预热 580 + 228 次解码。双方都完整生成时，固定流式 115/115、整段 136/136 逐 ID 一致；新题 40/44、48/52 一致，差别均为第 109 题新版本 `喜欢 | 邮件 | 下载` 与 `喜欢|邮件|下载`，解析计划相同。任一侧解码取消的配对分别 29、8、12、4，单列。`r02-c107-header_buffer` 和 `r03-c107-graph_buffer` 已生成 `邮件|相机|日历|搜索|收藏`（`DFEAC`），实际只发布 `DFEA`，消费和打开 D 后停止。解码返回、停止提交、语言线程返回依次为 100.7185/101.3998/101.656 和 108.8227/109.9439/110.073 ms。旧日志无法证明尾项未发的原因。审计将这两行完整原始内容的摘要锁定为 `gate_unobserved`，仍验证发布前缀、时序、动作和判分。新 `speed-*` 运行在清单中标记 `final_checks`，记录生成返回后每次取消检查的起止和布尔值，缺失即拒绝。新增检查已用 CPU 注入测试，以上两批采集时尚未启用。

| 证据 | 逐次记录 | 分析 |
|---|---|---|
| [固定 448](./paired/prefixfixed01.json) | [原始](./paired/prefixfixed01.jsonl.gz) · [改口前派发](./paired/prefixfixed01-replacement.json) · [版本](./paired/prefixfixed01-revisions.json) | [决策](./paired/prefixfixed01-decisions.json) · [打开](./paired/prefixfixed01-opens.json) · [帧龄](./paired/prefixfixed01-profile.json) · [压力](./paired/prefixfixed01-pressure.json) |
| [新题 192](./paired/prefixheldout01.json) | [原始](./paired/prefixheldout01.jsonl.gz) · [改口前派发](./paired/prefixheldout01-replacement.json) · [版本](./paired/prefixheldout01-revisions.json) | [决策](./paired/prefixheldout01-decisions.json) · [打开](./paired/prefixheldout01-opens.json) · [帧龄](./paired/prefixheldout01-profile.json) · [压力](./paired/prefixheldout01-pressure.json) |
| [检查插桩冒烟 16](./paired/prefix02.json) | [原始](./paired/prefix02.jsonl.gz) · [改口前派发](./paired/prefix02-replacement.json) · [版本](./paired/prefix02-revisions.json) | [决策](./paired/prefix02-decisions.json) · [打开](./paired/prefix02-opens.json) · [帧龄](./paired/prefix02-profile.json) · [压力](./paired/prefix02-pressure.json) |

**新检查实测 `prefix02`。** 合入 `75c6ea2` 后重跑四道代表题。四臂各最终 4/4、严格 2/4；8、22 题的故障仍保留。含 4 条预热，共 28 次真实解码、60 次生成后检查。第 25 题各臂初版在解码中取消，4 次返回后检查均拦截，实际只打开 F。其余 56 次检查放行，未出现完整生成后只发布部分尾项。分词器、原始输出和检查时序全部复算通过。这轮验证插桩，无法解释旧档的两次尾项缺失，也未消除正式批的提前访问风险。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m openskydive.paired.archive --verify prefix01 prefix02 prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.archive --browser prefix01 prefix02 prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.decisions prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.decisions --revisions prefixfixed01 prefixheldout01
& $py -B -m openskydive.fastdecode.replacement prefixfixed01 prefixheldout01
& $py -B -m openskydive.paired.opens prefixfixed01 prefixheldout01
# 以下需要空闲 GPU；正式题组改用 speed-header-fixed 或 speed-header-heldout
& $py -B -m openskydive.paired.run myprefix --suite speed-header-pilot
& $py -B -m openskydive.paired.archive myprefix
& $py -B -m openskydive.fastdecode.archive --browser myprefix
& $py -B -m openskydive.fastdecode.replacement myprefix
& $py -B -m openskydive.paired.replay myprefix
```

## 实现边界与证据

RTX 5090，驱动 621.47，Torch 2.12.1+cu132、Transformers 5.27.1，卷积与门控增量注意力走 PyTorch 回退。静态宽度 192，最多 32 个新 token，批量 1，左填充，位置去除填充，因果掩码排除填充和未来 KV；每次预填充清空私有缓存。同一实例拒绝并发，取消、解析、动作和回执均留在图外。原始组的事件从语言子网到输出头，图路线包含取最大值和缓存管理。时间可包含主机提交空隙。`graph02` 模型加载 10.459 s，首次生成 1.970 s，图前预热 511.515 ms，预填充与单步捕获及首次回放 92.753、43.126 ms。浏览器四组共用一个进程及冻结权重，图和缓冲区常驻，显存不是独占进程对比。

| 实验 | 汇总 · 原始轨迹 | 额外复核 |
|---|---|---|
| 语言冒烟 / 全量 | [20](./paired/graph01.json) · [原始](./paired/graph01.jsonl.gz) / [328](./paired/graph02.json) · [原始](./paired/graph02.jsonl.gz) | 每批另含 4 次预热、5 次定点取消和 1 次恢复 |
| 固定提示冒烟 / 全量 | [20](./paired/header01.json) · [原始](./paired/header01.jsonl.gz) / [328](./paired/header02.json) · [原始](./paired/header02.jsonl.gz) | 相同中断与恢复检查，额外记录每种形状的准备开销 |
| 浏览器冒烟 | [16](./paired/speed01.json) · [原始](./paired/speed01.jsonl.gz) | [派发](./paired/speed01-opens.json) · [版本](./paired/speed01-decisions.json) |
| 固定题 | [448](./paired/speedfixed01.json) · [原始](./paired/speedfixed01.jsonl.gz) | [打开](./paired/speedfixed01-opens.json) · [版本](./paired/speedfixed01-decisions.json) · [帧龄](./paired/speedfixed01-profile.json) · [压力](./paired/speedfixed01-pressure.json) |
| 新题 | [192](./paired/speedheldout01.json) · [原始](./paired/speedheldout01.jsonl.gz) | [打开](./paired/speedheldout01-opens.json) · [版本](./paired/speedheldout01-decisions.json) · [帧龄](./paired/speedheldout01-profile.json) · [压力](./paired/speedheldout01-pressure.json) |

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m openskydive.fastdecode.archive --verify graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.replay graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.availability graph01 graph02 header01 header02
& $py -B -m openskydive.paired.archive --verify speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.fastdecode.decisions speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.fastdecode.decisions --revisions speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.paired.opens speed01 speedfixed01 speedheldout01
& $py -B -m openskydive.paired.profile speedfixed01 speedheldout01
& $py -B -m openskydive.paired.sensitivity speedfixed01 speedheldout01
# 需要本机分词器，无需 GPU
& $py -B -m openskydive.fastdecode.archive --verify --tokens graph01 graph02 header01 header02
& $py -B -m openskydive.fastdecode.archive --browser speed01 speedfixed01 speedheldout01
# 需要本地权重、空闲单卡、Edge 和新的运行 ID
& $py -B -m openskydive.fastdecode.probe mygraph --suite full
& $py -B -m openskydive.fastdecode.probe myheader --suite full --headers
& $py -B -m openskydive.fastdecode.archive mygraph myheader --tokens
& $py -B -m openskydive.paired.run myfixed --suite speed-fixed
& $py -B -m openskydive.paired.run myheld --suite speed-heldout
& $py -B -m openskydive.paired.archive myfixed myheld
& $py -B -m openskydive.paired.replay myfixed myheld --zip
```

语言回放 `artifacts/paired/<id>/tokens.html` 可直接从可移植档案重建，默认定位 ID 差异。浏览器 `index.html` 和 ZIP 依赖本地自有页面 PNG。归档排除权重、原生采集、私人路径和浏览器图像。实验前连续 30 秒 GPU 负载 ≤15%、空闲 ≥20 GiB；驻留后在试验间检查 12 GiB 和 85°C。
