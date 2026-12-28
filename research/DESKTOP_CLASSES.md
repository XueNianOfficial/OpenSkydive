# AgentNet 动作分类明细 · Action classification by seed

[中文结果](DESKTOP_RESULTS.md) · [English results](DESKTOP_RESULTS.en.md) · [复现与审计 / Reproduction and audits](DESKTOP_REPRODUCTION.md)

仅列主分析（`full` 输入，`all` 步骤）。12 个模型都对同一批 **5,961 步**分类，其中 **4,923 步**有真值坐标。每个模型的真值数和预测数各合计 5,961。两次训练共用测试集，主表取同组两个种子未舍入指标的等权平均。百分数保留两位小数，正好居中时取偶数。

All 12 models classified the **same 5,961 steps** with full input (`full/all`). True and predicted counts each sum to 5,961 per model. Only **4,923 steps** had reference points. The main report averages the two unrounded seed metrics equally within each configuration. Percentages round to two decimal places, with ties to even.

**大型混合组误报单击。** 在 5,961 − 4,047 = 1,914 个非单击步骤中，种子 51271 误报单击 5,377 − 3,815 = **1,562 次（81.61%）**，种子 51272 误报 5,304 − 3,781 = **1,523 次（79.57%）**。合计 3,085 / 3,828 次输出（80.59%），来自对同一批步骤的两次预测，不能视为 3,828 个独立样本。

**False clicks in large mixed.** Of 5,961 − 4,047 = 1,914 non-click steps, seed 51271 predicted click on 5,377 − 3,815 = **1,562 (81.61%)** and seed 51272 on 5,304 − 3,781 = **1,523 (79.57%)**. The combined 3,085 / 3,828 outputs (80.59%) cover the same steps twice. These observations are paired.

## 复核方法 · How to check the tables

在 `summary.json` 中按 `label_order` 读取 `agentnet.by_run.<run>.full.confusion`，其中 `<run>` 为 `desktop-v1-{seed}-{size}-{mode}`。行和为真值数 T，列和为预测数 D，对角线为真阳性 TP。精确率 P = TP/D，召回率 R = TP/T，分母为零用 **—** 表示不可定义。准确率为 ΣTP/5,961，平衡准确率（BA）为九类召回率均值，宏 F1 为九类 `2 × TP / (T + D)` 的均值。九类都有真值，无预测的类别 F1 为零。

In `summary.json`, read `agentnet.by_run.<run>.full.confusion` in `label_order`, using `desktop-v1-{seed}-{size}-{mode}` as the run key. Row sums give true counts T, column sums give predicted counts D, and the diagonal gives true positives TP. Precision P = TP/D and recall R = TP/T. **—** means the denominator is zero. Accuracy is ΣTP/5,961. Balanced accuracy (BA) averages recall across the nine classes. Macro F1 averages `2 × TP / (T + D)` across them. All classes have support, so a class with no predictions contributes zero F1.

本表只使用原评分和复算的现有汇总，两套文件逐字节相同。按运行键核对 `full.all` 与 `agentnet.csv` 的 `full/all` 行。总计表末四列是位置与联合命中次数，由对应比例乘以 4,923 还原。联合命中还要求类别正确。以大型混合组为例，联合 .05 为 `(918 + 901) / (2 × 4,923) ≈ 18.47%`。

The original score and recount files match byte for byte. We used only existing aggregates, matching each run’s `full.all` to its `full/all` CSV row. The last four columns of the run totals recover hit counts by multiplying each rate by 4,923. Joint hits also require the correct class. For large mixed, Joint .05 is `(918 + 901) / (2 × 4,923) ≈ 18.47%`.

| 文件 / File in both `scores/` and `recount/` | SHA-256 |
|---|---|
| `summary.json` | `33219ffa9ae1c25f3703a3fc2d6b8b6c8a60f2880e8d8a3ffa1cfdf75856a98b` |
| `agentnet.csv` | `db96b1f5657d0d33c0cba029dfd3589981dd83a301a6bec48c4c6f181ac5087a` |

表中动作按原标签顺序依次为单击、双击、右击、拖动、滚动、输入文字、按键、移动指针和停止。

## 每次训练的总计 · Run totals

| 模型 Model | 种子 Seed | 正确 ΣTP | 准确率 Acc % | 平衡准确率 BA % | 宏 Macro F1 % | 命中 Hit .05 | Hit .10 | 联合 Joint .05 | Joint .10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small plain | 51271 | 4064 | 68.18 | 18.24 | 19.64 | 926 | 1436 | 736 | 1157 |
| small plain | 51272 | 4068 | 68.24 | 17.92 | 19.17 | 930 | 1440 | 767 | 1195 |
| small mixed | 51271 | 4079 | 68.43 | 18.54 | 19.99 | 916 | 1410 | 736 | 1150 |
| small mixed | 51272 | 4067 | 68.23 | 18.16 | 19.56 | 908 | 1421 | 732 | 1162 |
| medium plain | 51271 | 4057 | 68.06 | 18.55 | 19.99 | 989 | 1523 | 802 | 1257 |
| medium plain | 51272 | 4041 | 67.79 | 18.55 | 20.25 | 1002 | 1536 | 800 | 1232 |
| medium mixed | 51271 | 4058 | 68.08 | 18.15 | 19.53 | 979 | 1511 | 793 | 1236 |
| medium mixed | 51272 | 4054 | 68.01 | 18.42 | 20.27 | 1006 | 1536 | 805 | 1242 |
| large plain | 51271 | 4068 | 68.24 | 19.44 | 21.59 | 1113 | 1632 | 906 | 1352 |
| large plain | 51272 | 4036 | 67.71 | 19.29 | 21.31 | 1107 | 1618 | 885 | 1310 |
| large mixed | 51271 | 4058 | 68.08 | 18.70 | 20.45 | 1118 | 1617 | 918 | 1339 |
| large mixed | 51272 | 4036 | 67.71 | 19.06 | 20.96 | 1132 | 1658 | 901 | 1334 |

## 小型基础 · Small plain

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5427 | 3837 | 70.70 | 94.81 |
| 51271 | double_click | 154 | 25 | 6 | 24.00 | 3.90 |
| 51271 | right_click | 89 | 1 | 0 | 0.00 | 0.00 |
| 51271 | drag | 264 | 72 | 25 | 34.72 | 9.47 |
| 51271 | scroll | 362 | 289 | 130 | 44.98 | 35.91 |
| 51271 | type | 523 | 69 | 32 | 46.38 | 6.12 |
| 51271 | key | 203 | 58 | 18 | 31.03 | 8.87 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 20 | 16 | 80.00 | 5.13 |
| 51272 | click | 4047 | 5459 | 3850 | 70.53 | 95.13 |
| 51272 | double_click | 154 | 17 | 6 | 35.29 | 3.90 |
| 51272 | right_click | 89 | 0 | 0 | — | 0.00 |
| 51272 | drag | 264 | 111 | 33 | 29.73 | 12.50 |
| 51272 | scroll | 362 | 264 | 128 | 48.48 | 35.36 |
| 51272 | type | 523 | 60 | 27 | 45.00 | 5.16 |
| 51272 | key | 203 | 33 | 9 | 27.27 | 4.43 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 17 | 15 | 88.24 | 4.81 |

## 小型混合 · Small mixed

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5425 | 3842 | 70.82 | 94.93 |
| 51271 | double_click | 154 | 18 | 5 | 27.78 | 3.25 |
| 51271 | right_click | 89 | 0 | 0 | — | 0.00 |
| 51271 | drag | 264 | 74 | 26 | 35.14 | 9.85 |
| 51271 | scroll | 362 | 293 | 135 | 46.08 | 37.29 |
| 51271 | type | 523 | 69 | 35 | 50.72 | 6.69 |
| 51271 | key | 203 | 63 | 19 | 30.16 | 9.36 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 19 | 17 | 89.47 | 5.45 |
| 51272 | click | 4047 | 5448 | 3845 | 70.58 | 95.01 |
| 51272 | double_click | 154 | 21 | 7 | 33.33 | 4.55 |
| 51272 | right_click | 89 | 3 | 1 | 33.33 | 1.12 |
| 51272 | drag | 264 | 111 | 33 | 29.73 | 12.50 |
| 51272 | scroll | 362 | 266 | 129 | 48.50 | 35.64 |
| 51272 | type | 523 | 56 | 29 | 51.79 | 5.54 |
| 51272 | key | 203 | 41 | 10 | 24.39 | 4.93 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 15 | 13 | 86.67 | 4.17 |

## 中型基础 · Medium plain

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5413 | 3826 | 70.68 | 94.54 |
| 51271 | double_click | 154 | 32 | 9 | 28.12 | 5.84 |
| 51271 | right_click | 89 | 4 | 0 | 0.00 | 0.00 |
| 51271 | drag | 264 | 82 | 27 | 32.93 | 10.23 |
| 51271 | scroll | 362 | 296 | 135 | 45.61 | 37.29 |
| 51271 | type | 523 | 54 | 24 | 44.44 | 4.59 |
| 51271 | key | 203 | 58 | 17 | 29.31 | 8.37 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 22 | 19 | 86.36 | 6.09 |
| 51272 | click | 4047 | 5361 | 3802 | 70.92 | 93.95 |
| 51272 | double_click | 154 | 21 | 5 | 23.81 | 3.25 |
| 51272 | right_click | 89 | 9 | 0 | 0.00 | 0.00 |
| 51272 | drag | 264 | 114 | 36 | 31.58 | 13.64 |
| 51272 | scroll | 362 | 247 | 118 | 47.77 | 32.60 |
| 51272 | type | 523 | 105 | 43 | 40.95 | 8.22 |
| 51272 | key | 203 | 81 | 20 | 24.69 | 9.85 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 23 | 17 | 73.91 | 5.45 |

## 中型混合 · Medium mixed

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5435 | 3840 | 70.65 | 94.89 |
| 51271 | double_click | 154 | 27 | 8 | 29.63 | 5.19 |
| 51271 | right_click | 89 | 10 | 0 | 0.00 | 0.00 |
| 51271 | drag | 264 | 72 | 24 | 33.33 | 9.09 |
| 51271 | scroll | 362 | 274 | 127 | 46.35 | 35.08 |
| 51271 | type | 523 | 55 | 25 | 45.45 | 4.78 |
| 51271 | key | 203 | 73 | 20 | 27.40 | 9.85 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 15 | 14 | 93.33 | 4.49 |
| 51272 | click | 4047 | 5396 | 3822 | 70.83 | 94.44 |
| 51272 | double_click | 154 | 19 | 4 | 21.05 | 2.60 |
| 51272 | right_click | 89 | 14 | 2 | 14.29 | 2.25 |
| 51272 | drag | 264 | 113 | 36 | 31.86 | 13.64 |
| 51272 | scroll | 362 | 233 | 113 | 48.50 | 31.22 |
| 51272 | type | 523 | 94 | 45 | 47.87 | 8.60 |
| 51272 | key | 203 | 71 | 16 | 22.54 | 7.88 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 21 | 16 | 76.19 | 5.13 |

## 大型基础 · Large plain

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5368 | 3816 | 71.09 | 94.29 |
| 51271 | double_click | 154 | 41 | 10 | 24.39 | 6.49 |
| 51271 | right_click | 89 | 17 | 3 | 17.65 | 3.37 |
| 51271 | drag | 264 | 83 | 31 | 37.35 | 11.74 |
| 51271 | scroll | 362 | 277 | 130 | 46.93 | 35.91 |
| 51271 | type | 523 | 68 | 37 | 54.41 | 7.07 |
| 51271 | key | 203 | 66 | 17 | 25.76 | 8.37 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 41 | 24 | 58.54 | 7.69 |
| 51272 | click | 4047 | 5291 | 3778 | 71.40 | 93.35 |
| 51272 | double_click | 154 | 34 | 8 | 23.53 | 5.19 |
| 51272 | right_click | 89 | 8 | 0 | 0.00 | 0.00 |
| 51272 | drag | 264 | 109 | 37 | 33.94 | 14.02 |
| 51272 | scroll | 362 | 254 | 113 | 44.49 | 31.22 |
| 51272 | type | 523 | 121 | 52 | 42.98 | 9.94 |
| 51272 | key | 203 | 94 | 26 | 27.66 | 12.81 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 50 | 22 | 44.00 | 7.05 |

## 大型混合 · Large mixed

| 种子 Seed | 类别 Class | 真值 True | 预测 Pred. | 真阳性 TP | 精确率 P (%) | 召回率 R (%) |
|---:|---|---:|---:|---:|---:|---:|
| 51271 | click | 4047 | 5377 | 3815 | 70.95 | 94.27 |
| 51271 | double_click | 154 | 32 | 7 | 21.88 | 4.55 |
| 51271 | right_click | 89 | 6 | 0 | 0.00 | 0.00 |
| 51271 | drag | 264 | 87 | 30 | 34.48 | 11.36 |
| 51271 | scroll | 362 | 270 | 124 | 45.93 | 34.25 |
| 51271 | type | 523 | 83 | 44 | 53.01 | 8.41 |
| 51271 | key | 203 | 76 | 19 | 25.00 | 9.36 |
| 51271 | move | 7 | 0 | 0 | — | 0.00 |
| 51271 | stop | 312 | 30 | 19 | 63.33 | 6.09 |
| 51272 | click | 4047 | 5304 | 3781 | 71.29 | 93.43 |
| 51272 | double_click | 154 | 18 | 4 | 22.22 | 2.60 |
| 51272 | right_click | 89 | 10 | 0 | 0.00 | 0.00 |
| 51272 | drag | 264 | 106 | 36 | 33.96 | 13.64 |
| 51272 | scroll | 362 | 250 | 115 | 46.00 | 31.77 |
| 51272 | type | 523 | 132 | 51 | 38.64 | 9.75 |
| 51272 | key | 203 | 93 | 27 | 29.03 | 13.30 |
| 51272 | move | 7 | 0 | 0 | — | 0.00 |
| 51272 | stop | 312 | 48 | 22 | 45.83 | 7.05 |
