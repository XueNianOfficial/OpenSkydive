# Flow · 何时可以复用上一帧的定位

简体中文 | [English](FLOW_TILES.en.md) · [代码](../openskydive/flow/tile_reader.py) · [边界测试](../tests/test_flow_tile_reader.py)

[云端研究](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_MASK.md)中，目标从禁用变为可用时，图标轮廓可能一像素也没变。只缓存上次可用的图标会漏掉这次变化。主线提取了两种保留完整证据的读图方法，适用范围限于 240 × 144 的合成 RGB 方块和 A–D 四个字形。它们不控制鼠标，也未改变 Relay 默认配置。

| 读取方式 | 复用条件 |
|---|---|
| `read_full` | 每帧完整读图，作为参考 |
| `BandReader` | 比对每组 24 个起始行和边界。往上多看 1 行排除假起点，往下多看 18 行覆盖跨界方块。返回顺序按起点逐行排列 |
| `StripeReader` | 逐像素核对红通道大于 220 的形状。即使形状不变，也保留重复和禁用目标，并逐个核对 22 个状态像素。只有同一位置的状态也没变才复用结果 |

同一视频流复用一个实例。调用者每次仍须送入当前帧。命中顺序、重复目标和状态判定与参考读取器一致并不保证识别本身正确。帧过期、请求失效、同名歧义和实际动作都由调用方另行处理。

```python
from openskydive.flow.tile_reader import StripeReader, read_full

reader = StripeReader()
for rgb in frames:  # H×W×3 uint8，来自同一条合成序列
    assert reader.read(rgb) == read_full(rgb)
```

## 复核

主线运行 `python -m pytest -q tests/test_flow_tile_reader.py`。测试包含每条分界线上的单像素变化、重复目标、禁用后恢复、缓冲区复用及读取异常。读图失败时保留上次完整快照。

[完整离线复核树](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/openskydive/flow/tile_parity.py)保留两种负面对照。可在该提交的独立工作树运行 `python -B -m openskydive.flow.tile_parity`，对照 3,456 条分带轨迹和 4,608 条掩码轨迹。检查输入摘要、到达顺序、逐轨迹有序命中、动作提议以及原实验记录的重算分区。两种方法共用同一份输入，不能把复算次数当作独立试验。

[分带实验](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_BANDS.md)在局部变化时更快，[状态条实验](https://github.com/XueNianOfficial/OpenSkydive/blob/5bba254408b33879c3f7c98caa59f66366604afa/research/FLOW_MASK.md)在大面积换色、轮廓不变时更快。轮廓阈值频繁变化会抵消收益。原计时从内存中的合成图开始，包含读取和记忆决策，未计采集、真实模型推理、派发或操作完成。主线移植版只复核输出等价性。
