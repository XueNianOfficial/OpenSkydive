# M5　把外观增强传到在线写入

[English](REVISION_MEMORY_TRAIN_ROBUST.en.md) · [预登记](REVISION_MEMORY_TRAIN_ROBUST_PLAN.md)

开发结论为**常规任务无法区分三种训练法**。32 场普通开发题、每场四种历史、三组初始化。十种组合都得到 384/384 双事件覆盖、384/384 双方向正确、96/96 场景四种历史全对。这里实际只有 32 个基础场景。初始权重重复不增加场景数。新外观下写入是否真的改善，及是否改善实际动作，需看独立验收。

## 方案

用 M2 的训练场 0–239，每场四段 24 帧历史。新种子 79501、79502、79503。每种子复制同一初始卷积网络，三臂都用同一批次、600 步取末次、同一保守事件代理标签。两个增强臂共享相同像素。每次抽场后，四种历史和共同当前屏的空间变换与色调变换一致。训练只在 960 条原始历史上采样。没有加入 M4 的控制回报。

- `clean` 和 `full_aug` 各 59,613 个参数均参与优化。两者差异是是否增强。
- `writer_aug` 同样实例化 59,613 个参数，其中 50,251 个有梯度。训练写入时去掉方向损失，保留事件潜力和互补标签。部署须另载同序号 M3 `flat_aug` 读出，增加 59,579 个参数。方向头在训练前后逐张量相等。
- 两个完整臂同时用各自读出和相同的固定读出。后者隔离了写入改变。只写入组同时改变训练主干所受监督，不能把其差异全部归因于替换读出。其余参照为原 M2、颜色规则接固定读出、真实索引接三种可用读出。真实索引只供诊断。

每条历史只写一次。存量为两张 RGB 图、时间和索引，共 23,088 张量字节，另加一个 Python 步数。候选重算临时使用第三张输入图和特征。三个训练种子总耗时 114.44 秒，包含生成训练样本与预检。RTX 5090 的 PyTorch 峰值保留 910 MiB，峰值分配 672.08 MiB。这些数据只记录本机训练成本。

## 重跑

已生成的检查点在 `artifacts/memory/robust/{79501,79502,79503}.pt`。训练清单的 SHA-256 为 `61b9d147b722f9d27e8d52bb6f47cc986f1f8691a7629cbe7c269ba095b4012d`，开发摘要为 `8b330fd3316f0cfe19e85e5241bfb2c2e1fef829b579b127de7afadd9dfa0c7d`。使用已有 M2 与 M3 清单，在空的 M5 输出目录训练。CUDA 路径要求通过本机 5090 预检。CPU 路径可移植，时间和权重无需与 CUDA 逐字节相同。

```shell
python -m pytest -q tests/test_revision_memory_robust.py
python -m openskydive.revision_memory.memory_fit_robust --device cpu
python -m openskydive.revision_memory.memory_dev_robust
python -m openskydive.revision_memory.memory_dev_robust --verify-only
```

已有全部输出时仅运行最后一条即可。单独接入控制器时，按初始化序号将 79501–79503 映射到 731229–731231。以下替换写入和读出，不更改控制器或时钟。

```python
from openskydive.revision_memory.memory_robust import load_robust
memory = load_robust("artifacts/memory/robust/79501.pt", "full_aug")
writer = memory.new_writer(batch=1)
# 对每幅到达的图调用 writer.push(rgb[None], elapsed_ms[None])
# 用 writer.snapshot() 保留的原图和时戳，以及分叉屏调用 memory.batch_read
```
