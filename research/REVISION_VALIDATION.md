# 回归与离线验收 · Validation

[综合导读](REVISION_MEMORY.md) · [English guide](REVISION_MEMORY.en.md) · [复算说明](REVISION_EVAL_README.zh-CN.md) · [Recompute](REVISION_EVAL_README.en.md)

**默认收集的 6,082 项测试已逐项通过，另外两份工具脚本中的 10 项测试也通过。** 这是 2026-12-29 对代码快照 `0bcde58` 的分段回归记录。它整合了原有测试、本轮新增测试及有明确环境依赖的复测。模型能力仍须看各实验的独立样本和对照。

| 范围 / Scope | 通过 / Passed | 计数口径 / Counting |
| --- | ---: | --- |
| 原有默认测试 / Inherited | 5,827 | 基点 `d46818a` 的完整测试编号均保留 |
| 本轮净新增 / New | 255 | 新阶段共运行 263 项，其中 8 项已有 |
| 默认去重合计 / Default distinct | 6,082 | 最终集合缺失 0，未通过 0 |
| 默认目录外 / Additional | 10 | `tools/stream_policy_blind_test.py` 和 `tools/stream_clock_blind_test.py` 各 5 项 |

## 核对方式与边界

使用 Windows、CPython 3.12.13、pytest 9.2.0、PyTorch 2.12.1+cu132。关闭第三方 pytest 插件自动加载和缓存。逐项比对收集结果、运行事件与 JUnit 记录，保留参数化编号。重复执行同一编号只记最后一次结果，内嵌子断言不另计。相较勘误前 `1b9fc60` 的 6,078 项，仅新增四项勘误检查。最终测试编号按收集顺序逐行写出，UTF-8、LF、末行带换行，SHA-256 为 `9d8063c5ed375c0505bc71d9c0b27ce257a87c6ce75436fd41d7cc67186fabfd`。

- `tests/test_revision_*.py` 的 39 个文件共 263 项。普通组 249，T3 可达性反例 5，勘误检查 4，L3 同环境原始记录与公开重建检查 2，隔离浏览器检查 3。M2、L3、T1 回放都用单独的无头测试程序读取自包含页面副本，拒绝外部请求。
- [T3 原始导出](REVISION_EVAL_T3.zh-CN.md)把整数判决与 CSV 字符串直接比较，将辅助字段 `same_as_true_outcome` 误报为 0。保留 `12307ff` 的原件后，按逐条匹配复算为 768/768。没有改动动作序列、成功数或区间。勘误后 T3 的 19 项全部重跑通过，其中 15 项已覆盖。
- 首次有 17 项旧测试拒绝位于仓库内的临时私有根。将验证过的原代码和夹具放在隔离目录，临时根放在该代码树之外后 16 项通过。另 1 项需要在临时目录建立硬链接，经允许后单独复测通过。旧版网页的 11 项检查首次因无头进程启动时管道关闭而失败，换到获准的临时离线会话后全部通过。未修改旧断言，原失败与复测日志均留在本地。
- 两项已有 CUDA 测试分时执行，使用校验过的本地文件。其余测试关闭 GPU。部分旧测试依赖本地夹具，完整 L3 复核还依赖本机计时日志。公开仓库不包含这些私有文件、模型权重或原始录屏。普通检出环境可能跳过可选项。额外的 LF 副本检查覆盖 10 个原来使用 CRLF 的 JSON，五项标准库复算入口都能通过。

## English

**All 6,082 distinct default tests and 10 additional tool tests passed across the recorded runs.** The 2026-12-29 audit reconciled full parameterized pytest IDs with execution phases and JUnit reports. The final collection for `0bcde58` contained all 5,827 IDs from `d46818a` plus 255 new ones. Of 263 checks in 39 revision files, eight already existed. Separate phases covered 249 ordinary cases, five reachability counterexamples, four correction tests, two L3 reconstruction checks and three local headless replay tests. Repeated IDs count once after the last run. Nested subtests do not increase the total.

The [original T3 export](REVISION_EVAL_T3.en.md) compared integers to CSV strings and reported zero agreements for the auxiliary field `same_as_true_outcome`. The original was retained at `12307ff`. Independent matching corrected this count to 768/768 without changing commands, primary outcomes or intervals. All 19 T3 tests passed on rerun.

Seventeen inherited tests initially rejected a temporary private root inside the repository. Sixteen passed after isolating the verified source tree from its temporary root. The remaining hard-link test passed with permission to create a temporary test link. Eleven earlier viewer checks initially failed when a headless process closed its startup pipe. All passed in an approved offline test session. Original assertions were retained. The failure and retry logs remain local.

Two existing CUDA tests ran separately with verified local inputs. The rest ran with CUDA disabled. An LF-only copy also passed five standard-library checks. A public checkout can skip optional tests that require private fixtures, weights, measured logs or an isolated browser. These results cover software behavior in the tested environment. They do not establish accuracy on real desktop tasks.

## 公开材料复算 / Public checks

以下命令从源码树根目录执行，不加载模型或操控桌面。These commands run from the repository root without model weights or desktop access.

```powershell
python -S -m openskydive.revision_memory.training_report
python -S -m openskydive.revision_memory.clock_audit_report
python -S -m openskydive.revision_memory.permit_audit_report
python -S -m openskydive.revision_memory.clock_audit_action verify
python -S -m openskydive.revision_memory.clock_audit_action_erratum
```

详细依赖和其余实验请看[复算说明](REVISION_EVAL_README.zh-CN.md)。See the [verification guide](REVISION_EVAL_README.en.md) for other experiments and dependencies.
