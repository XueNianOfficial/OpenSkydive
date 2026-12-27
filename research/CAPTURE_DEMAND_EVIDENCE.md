# Relay · 核对截图等待的证据

简体中文 · [English](CAPTURE_DEMAND_EVIDENCE.en.md) · [结论](CAPTURE_DEMAND.md) · [共享附表](CAPTURE_DEMAND_TABLES.md) · [方案](CAPTURE_DEMAND_PROTOCOL.md) · [原公开档](online/reader-page.jsonl.gz) · [分析档](online/capture-demand.jsonl.gz)

## 从一对查询开始

回放默认显示第 1 对：第 1 轮、布局 416332、`s034`、任务 1 的首次恢复。两臂目标均为 H，条件均为 `delay`。以下时间单位为 ms，各自以原查询开始为零。两次运行的时钟彼此独立。

|事件|H · `rpage01`|P4 · `rpage02`|
|---|---:|---:|
|前序来源 → 跨界图 → 首读来源|30 → 31 → 32|31 → 32 → 33|
|前序来源返回|−15.4466|−9.4631|
|区间结束|−3.4466|+0.0011|
|查询首读入口|+0.0006|+0.0011|
|跨界图返回|+2.3660|+4.6079|
|首读来源截图开始|+2.3816|+4.6295|
|首次实际派发|+25.9145|+27.3943|
|打开验证接受|+79.4456|+69.7388|

H 的区间到 12 ms 上限即结束，首读入口更晚；P4 的区间由这次首读单独提前结束。两张跨界图都从区间内开始，也都没有成为查询首读的来源。只有 P4 匹配，原首派发却都及时。展开时钟可查看原会话的整数纳秒。

## 逐帧查看两类检查

切换至 `V12` 的 `rpage01/s035`。下文使用会话内纳秒，调用号从 0 开始，帧号从 1 开始。这是事后选出的两个核对例。

- **同一调用。** 调用 6 要求来源晚于帧 22。帧 23 在 544852800 返回，所用缓存来源仍为 22。帧 24 已于 544872600 开始，缓存拒读在 545839300 才发生。帧 24 在 563622100 返回，RGB 与前图相同，真实前向和发布后由调用 6 在 574510200 读到。只等到拒读再启动截图会改变这段重叠。
- **下一调用。** 调用 9 等待时帧 30 在 659594900 返回。帧 31 在 659613000 开始，早于调用 9 返回的 671022600。调用 10 在 671247600 进入，帧 31 在 675087800 返回，RGB 已改变。调用 10 在 686541700 读到该图。只保留上一次实读的图会漏掉这里的变化。

选择帧号可以在标记及被覆盖帧间跳转。左栏保留打标所需条件，右栏列出后来发生的编码、缓存来源、发布、读取及原模型结果。查看器中的截图条表示时间和帧号。原图、权重、系统标识和个人路径不在分析档里。

## 复查方法

[标记](../openskydive/demand/timeline.py#L94-L117)先于[检查来源](../openskydive/demand/evidence.py#L167-L199)及[查询关联](../openskydive/demand/queries.py#L258-L373)计算。`calls` 只含最终成功的外层调用；`rejects` 给出拒读时刻、外层调用号和被拒帧号。[原读取](../openskydive/paired/bridge.py#L92-L127)拒绝旧来源后，仍在同一次调用内继续等待。[动作检查](../openskydive/online/actor.py#L340-L380)在原判定等待时推进最小帧号。标记不会放宽这些要求。

补充归属表可只读分析档重建。每会话独立把实读来源帧号映射到调用号，使用标记后的紧邻帧查表。下列代码输出每臂的调用号差、是否变图及计数。它只解释已经存在的记录。

对于当前调用，先按调用号和标记帧号在 `rejects` 中查找唯一记录，再核对其索引、区间终点和紧邻帧的截图开始时间。请从仓库根目录运行并保留 Python 断言。

```python
import gzip, json
from collections import Counter
from hashlib import sha256
from pathlib import Path

raw = Path("research/online/capture-demand.jsonl.gz").read_bytes()
assert sha256(raw).hexdigest() == "c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a"
totals = Counter()
for line in gzip.decompress(raw).splitlines()[1:]:
    s = json.loads(line)
    owner = {c["source"]: k for k, c in enumerate(s["calls"])}
    assert len(owner) == len(s["calls"])
    for key, m in s["windows"]["V12"]["marks"].items():
        i = int(key)
        j = i + 1
        if j in m["covered"] and j in owner:
            frame = s["frames"][j - 1]
            flags = frame["flags"]
            assert frame["seq"] == j and "check_source" in flags
            delta = owner[j] - m["call"]
            if delta == 0:
                matches = [
                    (k, at)
                    for k, (at, call, seq) in enumerate(s["rejects"])
                    if call == owner[j] and seq == i
                ]
                assert len(matches) == 1
                k, at = matches[0]
                assert m["causes"] == [["reject", k]]
                assert frame["start"] < at == m["u"]
            totals[s["arm"], delta, "changed" in flags] += 1
print(sorted(totals.items()))
```

差为 0 表示当前调用，1 表示下一调用。所有当前调用的例子里，`causes` 都只有一个 `reject`；它指向同一调用、被拒帧号与标记帧号相同，且拒读发生在紧邻图开始之后。这项归因属于补充描述。标记时不能预知哪一张会被拒绝或使用。

## 复核与回放记录

方案 `aad0b73ce327b54d72e277f3b7f1c125292061b3`，分析实现 `254c4db97ac463ba51cb67eba381670ed657e088`。[批准](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114610711)及[确认](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114630041)后，2026-12-27 07:16:06.933163–07:17:22.268077 UTC 六项顺序监督全部退出 0，[实际退出](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8114673507)已记录。以下摘要均为 SHA-256。

|文件|字节|摘要|
|---|---:|---|
|原始 `reader-page.jsonl.gz`|10418894|`8ab7abd53565174033b478ae4c2422c1576959c2ffe452b0ffc9788ae4dd9cd7`|
|分析 `capture-demand.jsonl.gz`|1793038|`c4e84e32489c4279901f507d13cfbcbd2f1276eb1d96c318d7b173080e0f445a`|
|分析明文，49 行|12559889|`4ba89531c0ab07560c96b109b71c5e53b9eb8817867422b2a66ddbff30c5ab5a`|
|本地 `capture-demand.html`|13701175|`b16dfed326d7a1cf631fd6819742b0bfc87947eb766514b9e6cf576b0a844d2e`|

1. 合成测试 119/119 通过，分项为时间线 12、来源 39、查询 23、独立核对 19、回放 26。合成用例不计入原实验结果。
2. [投影](../openskydive/demand/archive.py)读取原公开档，核对原有数量、配对、首派发和 14 类时钟。分析档第 1 行是摘要，其余 48 行各为一个会话。检查 932 种不同的字符串和字段名。
3. [独立核对](../openskydive/demand/reference.py)直接连接区间，按端点扫描计算并集，用 `Decimal` 对照各层分位数，核对 48 会话、528 对、6 个条件和逐帧关联。
4. 从原档只读复算，解压后的结果逐字节一致。
5. 核对上述 4 项后仅填入回放器的 `SHA`。[回放器](../openskydive/demand/replay.py)从两档对齐 328 组 Reader 分数与格位、11647 次真实前向记录、1384 个导航动作、48 次改口、Delta 原始 logits、坐标和 Effect 概率，排他创建本机 HTML。
6. 最后一项用离线无头 Edge 159.0.4402.78 核对 528 对、152148 个时钟位置（含边界前 1 ns）、13875 帧、672 项帧筛选和 90 项配对筛选。检查中英文、6 种宽度、减少动态效果及 4 张截图。无网页外部请求或页面错误。HTML 和截图只留本机。

在单独的查阅目录，可用 Python 3.12 标准库从两份公开档生成一个新文件，输出路径必须不存在。已有文件可用 `--verify` 原地只读比对。无需浏览器控制、模型或原采集目录。

```console
python -m openskydive.demand.replay --output review.html
python -m openskydive.demand.replay --verify review.html
```
