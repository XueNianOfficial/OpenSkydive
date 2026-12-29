# M5 · Extending augmentation to online visual memory

[中文](REVISION_MEMORY_TRAIN_ROBUST.md) · [Preregistration in Chinese](REVISION_MEMORY_TRAIN_ROBUST_PLAN.md)

**The ordinary development set saturated.** All ten combinations retained both events in 384/384 histories, read both directions correctly in 384/384, and succeeded on all four variants of 96/96 scene and initialization pairs. There were 32 distinct base scenes. Robustness under new transformations and gains in executed actions require an independent assessment.

## Controlled comparison

Each of seeds 79501–79503 initializes one network copied into three arms. Each arm trains for 600 steps on the same minibatches from M2 training scenes 0–239, containing 960 histories with 24 frames each. Augmented arms receive the same bytes, with one spatial and color transform shared by all four histories in a scene and their common fork image. The loss uses the M2 conservative event proxy. M4 action rewards do not enter this comparison.

- `clean` and `full_aug` optimize all 59,613 parameters. Only augmentation differs.
- `writer_aug` omits the direction loss while retaining membership and complement supervision. It optimizes 50,251 of the same 59,613 parameters. The untrained direction weights remain identical to their initialization. Deployment requires the matching M3 `flat_aug` reader with 59,579 additional parameters.
- Both complete arms also use the same fixed reader for a controlled writer comparison. The writer-only arm changes supervision of the shared trunk as well. Additional references include M2, the renderer-specific color rule plus fixed reader, and first true indices paired with each available reader. True indices are diagnostic only.

Each writer processes each history once. Persistent tensor storage per stream is 23,088 bytes for two RGB frames, timestamps and indices, plus a Python counter. Ranking temporarily uses the incoming third image and features. The three training runs, sample generation and preflight took 114.44 seconds together. Peak PyTorch reservation on the RTX 5090 was 910 MiB with 672.08 MiB allocated. These are local training costs.

## Reproduction

Local checkpoints live at `artifacts/memory/robust/{79501,79502,79503}.pt`. The SHA-256 of `trained.json` is `61b9d147b722f9d27e8d52bb6f47cc986f1f8691a7629cbe7c269ba095b4012d`. The dev digest is `8b330fd3316f0cfe19e85e5241bfb2c2e1fef829b579b127de7afadd9dfa0c7d`.

Start with M2 and M3 artifacts and a fresh M5 output folder. Use the last command alone for existing outputs. The local CUDA run requires the 5090 preflight. CPU retraining can produce different weights and timing.

```shell
python -m pytest -q tests/test_revision_memory_robust.py
python -m openskydive.revision_memory.memory_fit_robust --device cpu
python -m openskydive.revision_memory.memory_dev_robust
python -m openskydive.revision_memory.memory_dev_robust --verify-only
```

The loader in `memory_robust` accepts a path, an arm, and an optional `fixed_reader` path. Pair 79501–79503 with controllers 731229–731231 in order. The `new_writer`, `batch_select` and `batch_read` interfaces are unchanged from M2.
