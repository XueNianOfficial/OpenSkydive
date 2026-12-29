# V-Mem　周期保留胜过这次学习策略

[English](REVISION_MEMORY_TRAIN_VMEM.en.md) · [预登记与详细口径](REVISION_MEMORY_TRAIN_VMEM_PLAN.md) · [匿名结果](revision_evidence/vmem/results.json) · [锁](revision_evidence/vmem/lock.json) · [耗时](revision_evidence/vmem/timing.json)

**在期限未知的连续画面里，为更早的历史留出固定位置很有用。** 748 道主项中，最近四帧只命中 115 道。回归打分命中 402 道，比预先指定的去重规则多 18 道，但比同存量的固定桶首少 49 道。差额中 44 道出现在距今 16–23 帧的题。建议保留固定周期参照，尚无理由用这次学习器替代它。

## 证据边界

来源为 [Markov AI computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标示。对本机已处理训练图像转灰度、分块和产生轻变查询，仅附匿名统计。114 段录屏各属于已有 78 个视觉相似连通分量之一，其中一个分量含 37 段。按完整分量分成两个 57 段的折，分别在一折学、另一折测。本批训练录屏曾供前期探索使用，这里属于交叉拟合。不能据此声称独立用户外测或语义理解。

只打开通过固定训练清单授权的缓存行，每次取图都核对行哈希。跳过每段开始、中间、结尾的旧 24 帧窗口。其余两个空隙从空状态独立运行，合计 48,611 帧。策略不知道停止时刻、终点或查询。456 次到达各抽六个候选局部图，2,736 次机会中因纹理不足空缺 273 次，早中近分别为 90、89、94。剩下的 2,463 个基础查询各有原样和轻变版本。

主项是末屏明显不可见且附近之外无空间歧义的 748 张轻变小图。32×32 原图缩至 28×28 后放回，灰度乘 0.94 加 7。要求定位横纵各误差不超过 4，并在返回的历史位置与原图 RMSE≤6。覆盖允许同一位置的等价旧图。禁源在选择后移除来源时刻的全部块，不补位。

## 对照结果

每幅灰度屏分为八块。限额策略每块四个位置，始终保最新图，总存量 344,320 字节。除最近四帧外，各策略每八帧一桶，每块最多有三个历史代表。count 取桶首。change 看入场差，depart 看有纹理的小块消失，dedup 再奖励较少重复，learned 用另一折的 45 项岭回归，full 允许整整 24 帧，存量为六倍。表中前四项计数均以 748 为分母。后两项命中率分别按录屏和分量等权。搜索量是每题实际检索块数均值。时间为本机单线程每幅整屏写入墙钟均值，不计检索。

| 策略 | 来源保留 | 等价覆盖 | 命中 | 禁源命中 | 录屏等权 | 分量等权 | 搜索块 | 写入 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| recent | 57 | 118 | 115 | 80 | 15.62% | 16.55% | 32.00 | 0.030 |
| count | 94 | 454 | **451** | **381** | 63.52% | 65.07% | 31.01 | 0.236 |
| change | 73 | 337 | 333 | 270 | 49.09% | 50.28% | 31.85 | 0.220 |
| dedup | 117 | 391 | 384 | 294 | 56.40% | 56.96% | 31.94 | 1.037 |
| depart | 120 | 394 | 388 | 294 | 57.65% | 57.64% | 31.93 | 0.559 |
| learned | 102 | 405 | 402 | 325 | 59.16% | 60.65% | 31.79 | 1.142 |
| full | 748 | 748 | 732 | 532 | 97.27% | 97.74% | 192.00 | 0.030 |

- 主比较 learned 对 dedup，查询等权 +2.41、录屏等权 +2.76、分量等权 +3.69 个百分点。6 段录屏和 3 个分量没有主项，分别对剩余 108 和 75 个单位求均值。录屏胜平负 35/47/26，分量为 26/33/16。A 折分量等权 63.67% 对 65.25%，B 折为 59.56% 对 53.95%，方向并非处处一致。
- 按 count、learned、dedup 顺序，大分量命中 157、141、136 道，共 271 道。去掉它后是 294、261、248 道，共 477 道。最早 322 道依次为 201、157、153，中间 263 道为 163、154、140，最近 163 道为 87、91、91。更近时桶首并无领先。三个应用 Excel、VS Code、Blender 的桶首与学习器分别为 135/121、144/127、172/154，道数为 202、270、276。
- 在所有 2,463 道轻变题中，count、learned、dedup 依次命中 1,852、1,799、1,768 道。主项换成原样查询，依次命中 453、405、390 道。full 原样主项 748/748 包含来源自匹配优势。
- 每个限额策略在 456 个时刻最多搜索 14,592 个槽。count、learned、dedup 空额依次为 416、119、24，实际占用中完全相同的额外副本为 369、475、973。仅按来源原帧是否留下会漏掉周期策略的大量等价证据。

## 复核

单线程两折共 508.50 秒。A 训练含 21 个分量，B 含 57 个分量，每折 342 桶、21,888 个候选。A 和 B 所得 45 维系数的二范数分别为 0.575564、0.478829。按列序 little-endian float64 的 SHA-256 依次为 `c10add9a5f53e7f0ed191c65a1356e5fc9b57383ceafd86f4ad03bd1cbb0eca3` 和 `1c43d8732bb3700af8bddab0a64f45ccbea6e01e06ffe49a354f5aa06ed0f92f`。未保存系数本体或图像。结果文件 SHA-256 为 `5e2ee7a6ed37658298eb87f03fde48285673f4a2a525dcd7c4be82c3b5510bd4`。

仅复核公开匿名小表和分母可用标准库，不需要原始录屏。

```shell
python -m openskydive.revision_memory.memory_video_check research/revision_evidence/vmem
```

完整离线重算需已有获准缓存、可用的 desktop 依赖和空输出目录。没有下载步骤。若缓存位于仓库外，先把 `PUBLIC_RGB_CACHE` 设为这份已获准数据的目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$cache = $env:PUBLIC_RGB_CACHE
if (-not $cache) { $cache = Join-Path $PWD 'artifacts/stream-public-20261228' }
$out = 'artifacts/memory/vmem-retrain'
python -m pytest -q tests/test_revision_memory_video.py
python -m openskydive.revision_memory.memory_video_run --root $cache --output $out --lock-only
python -m openskydive.revision_memory.memory_video_run --root $cache --output $out --run
python -m openskydive.revision_memory.memory_video_check $out
```
