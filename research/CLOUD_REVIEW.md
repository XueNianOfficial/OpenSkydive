# 云端研究复核 · 哪些结果可以用于主线

简体中文 | [English](CLOUD_REVIEW.en.md) · [后续派发实验](FLOW_DISPATCH.md)

> 2026-12-29 整理注。本报告描述初次评审时的取舍。本次另将实验代码与反例归入[研究目录](README.md)，默认读图和派发路径不变。

本树保留 [c952f50](https://github.com/XueNianOfficial/OpenSkydive/commit/c952f50ba998a4b8595890e89004af91f62c0124) 的研究历史、交叉检查和反例。仅[两种离线读图方法](FLOW_TILES.md)提取到主线。原有模型、派发权限、默认策略和用户输入路径都不变。

## 读图何时可以复用

[分带读取](FLOW_BANDS.md)重新检查边界依赖，[形状与状态条读取](FLOW_MASK.md)保留所有可能恢复的候选。只缓存已启用目标的对照改变了 784 条提议流。即使轮廓相同，目标也可能已经从禁用恢复。

[逐帧复核](../openskydive/flow/tile_parity.py)对两种移植实现使用同一批 240 × 144 合成 RGB 序列。先核对输入摘要与投递记录，再比较有序命中、逐条提议及原记录中可对照的重算范围。

|归档|序列|已接收帧|参考提议|
|---|---:|---:|---:|
|分带|3,456|172,584|151,536|
|形状与状态条|4,608|232,344|202,200|
|合计|8,064|404,928|353,736|

两种实现均与原记录一致。这不能排除参考读取器本身的错误。计时归档只复算原样本，未对本次移植作新的速度承诺。大范围跨阈值变化、目标同名、画面过时均须单独处理。

## 为什么保持原决策路径

|实验|关键结果|适用范围|
|---|---|---|
|[来源配对](PULSE_SOURCE_PAIRS.md)和[位置变化](PULSE_CHANGE.md)|双来源确认仍有 188 个错误首条。变化筛选把首错从 227 降到 40，删除部分来源后却丢掉了 44–62 个原本及时的结果|同一批 Pulse05/06 的 960 个公开窗口|
|[跨指令记忆](FLOW_SOURCE.md)和[状态条](FLOW_STATUS.md)|旧指令证据会放大误派。同帧状态条减少误派，仍不能保证排队期间目标保持可用|嵌套恢复的合成时钟，各自有独立对照|
|[派发前否决](FLOW_INSTANT_VETO.md)|密集采集、无丢帧时拦下 121 个错误，也误拦 72 个及时正确动作。其中 69 个在截止前与永久变化具有相同可见输入|128 个新布局与时钟，4,608 个相关窗口，四组均未达标|
|[局部光照](https://github.com/XueNianOfficial/OpenSkydive/blob/e5aa30fb2c2e17b5c5dd0a9f26d3ee68c2b991a8/research/FLOW_GAIN_CONTROLS.md)|同图异标签对无法靠局部差分消歧。两组更严格的支持条件均未保住正确数|独立的光照分支，3,200 条观测|
|[隔离页面](https://github.com/XueNianOfficial/OpenSkydive/blob/7f50eb9832deb067872645bfc5d7372cb3ab0be2/research/READER_PAGE.md)|528 对中，242 对 P4 首次派发更慢。172 对新增等待已抵消读图收益，另 65 对还须计入采集。首派发 <30 ms 从 135 增至 156|重算已有记录，保留 H。时段分解不能证明干预效果|

修复了旧来源改写时间后被重复采用、一次性迭代器漏掉删除对照和计时汇总未严格绑定投递计划等问题。未扩充原始实验的独立样本数。

## 本树复算

在独立工作树根目录使用 Python 3.12 和项目依赖。以下入口读取归档或重建合成输入。公开页和光照复算在表中所链提交运行。

```sh
python -B -m openskydive.flow.tile_parity
python -B -m openskydive.flow.band_time --verify research/flow/band_time.json.gz
python -B -m openskydive.flow.mask_time --verify research/flow/mask_time.json.gz
python -B -m openskydive.reencode.source_pairs
python -B -m openskydive.reencode.change_study
python -B -m openskydive.flow.instant_veto --verify research/flow/instant_veto.json.gz
```
