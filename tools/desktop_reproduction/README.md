# 正式训练与独立评测 · Registered desktop reproduction

[数据准备 / Data preparation](../../research/DESKTOP_REPRODUCTION.md) · [训练方法 / Training method](../../research/DESKTOP_POLICY.md)

此入口用于**一次新的本地复现**。使用已通过审计的私有工作集和干净的 LF 检出，代码和数据目录分开。每次只执行一个明确指定的阶段。切勿将脚本指向原始实验工作区。命令不会下载数据、启动外部程序或操作桌面。训练、开发预测、计时和独立评测需要另备运行资源。

Use a fresh local study with audited data and a trusted LF checkout. Keep the work directory outside the repository, free of symlinks, junctions, hard links and concurrent writers. Each invocation runs one explicit stage. It does not fetch data, launch external commands or control a desktop. Keep all generated files private, including local paths and runtime details in newly produced training logs.

The public [training plan](formal-v1.json) and [source hashes](source-v1.json) preserve the exact method bytes from the original study. Recreating a plan does not recreate a historical execution, timestamp, checkpoint or independent receipt. The launcher checks the eight registered training files, package initializer, developer evaluator and benchmark in the checkout. The holdout stages additionally require the nine evaluation source files from `8809e21820c6f0ebb55407d979051965083d52b9` and its history appendix. The latter stages require a checkout containing that evaluation revision.

## 1. 初始化与登记 · Initialize and register

从仓库根目录运行。请先备好 Python 3.12、NumPy 2.5.5、OpenCV 4.14.0 和兼容的 PyTorch 2.12.1+cu132。仅合成测试和训练记录审计使用标准库即可。初始化不会读取画面或训练模型。独立评测登记只使用冻结工作集的两份元数据报告。

Run from the repository root with the dependencies above installed locally. Only the standard library is needed for synthetic tests, initialization and training record verification. Registration reads the frozen working-set and audit metadata, without processing images or test rows.

```powershell
$Python = 'python'
$Root = '../desktop-study-v1'
$Suite = 'tools/desktop_reproduction/suite.py'
function Invoke-DesktopReproduction {
    & $Python -I -B $Suite @args
    if ($LASTEXITCODE -ne 0) { throw 'Reproduction stage failed' }
}
& $Python -I -B -S -m unittest discover -s tests -p test_desktop_reproduction.py
if ($LASTEXITCODE -ne 0) { throw 'Synthetic tests failed' }
Invoke-DesktopReproduction init $Root
Invoke-DesktopReproduction register $Root
Invoke-DesktopReproduction check $Root
```

`init` creates a new `$Root/policy` with the two method JSONs and a local runner fingerprint. It never runs scripts from that directory. `register` creates a new `$Root/eval` with the independently regenerated protocol, verified history appendix and local evaluator lock. Existing destinations are refused. Preserve incomplete outputs and investigate failures in a separate work area.

## 2. 训练与汇总 · Train and audit

原正式方案要求 CUDA BF16 和至少 24 GiB 空闲显存。选定独占的本机计算窗口，按 `formal-v1.json` 中的顺序逐个运行 12 组。下面的命令只运行第一组。指定有时区的结束时刻，启动前至少需剩余 180 秒。训练代码定期检查预算，不保证在该秒强制停止。

The registered comparison uses CUDA BF16 and requires at least 24 GiB free device memory. Reserve a quiet local compute window. Repeat the single-run command for each of the 12 keys in plan order. Supply a zoned deadline with at least 180 seconds remaining. The frozen trainer checks the budget periodically. CPU method demonstrations in the data guide are separate from this comparison.

```powershell
$Plan = Get-Content -LiteralPath 'tools/desktop_reproduction/formal-v1.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$Plan.runs.key
$RunKey = 'desktop-v1-51271-small-plain'
$Until = Read-Host 'Enter the authorized ISO 8601 deadline with time zone'
Invoke-DesktopReproduction train $Root --key $RunKey --device cuda:0 --until $Until
```

12 组完成后再创建汇总。核对独立记录的 SHA-256 后输入该值。不要自动信任待评分文件本身。训练汇总将重新检查四个保存点的摘要、样本预算、日志、配对顺序和梯度覆盖。只保留第 3,000 步用于计分。

After all 12 runs, create `policy/report-v1.json`. Preserve and independently review its digest before passing that value to later stages. Verification rebuilds the complete report from registered arguments, all 48 checkpoint hashes, logs, gradient coverage and paired schedules. Scoring uses the 12 distinct final checkpoints only.

```powershell
Invoke-DesktopReproduction report $Root
$ReportHash = Read-Host 'Enter the independently reviewed report SHA-256'
Invoke-DesktopReproduction verify $Root --report-sha256 $ReportHash
```

## 3. 开发诊断和计时 · Development and timing

对每个键使用同一设备运行一次 `dev`，全部完成后运行 `pairs`。计时单独运行，CPU 与 CUDA 分目录。开发分数与计时均不能用来替换封存评测。

Repeat `dev` for each key on the same device, then run `pairs` once. Use a separate quiet window for each benchmark. CPU and CUDA traces go to different directories. Development statistics are exploratory. Timings exclude screen capture and action execution.

```powershell
Invoke-DesktopReproduction dev $Root --key $RunKey --device cuda:0 --report-sha256 $ReportHash
```

```powershell
Invoke-DesktopReproduction pairs $Root --report-sha256 $ReportHash
Invoke-DesktopReproduction bench $Root --device cpu --report-sha256 $ReportHash
Invoke-DesktopReproduction bench $Root --device cuda:0 --report-sha256 $ReportHash
```

The fixed output locations are `policy/dev/<key>/scores.json`, `policy/dev-pairs.json`, `policy/bench-cpu/timings.json` and `policy/bench-cuda/timings.json`. The developer evaluator also saves private per-row predictions. The paired summary averages both seeds per row before 2,000 group resamples. The frozen benchmark reports each run and pooled conditions.

## 4. 独立评测 · Independent evaluation

取得独立评测授权并复核训练摘要后再逐条运行。下表每行是一次单独的调用。每步成功后再执行下一步。不要用封存结果修改本次实验。

Run these stages individually only after independent review of the report hash and approval for held-out evaluation. Pass the same verified hash each time. Stop on failure. Do not use holdout results to revise the run.

| 阶段 / Stage | PowerShell |
|---|---|
| 封存 / Seal | `Invoke-DesktopReproduction seal $Root --report-sha256 $ReportHash` |
| 数据审计 / Audit | `Invoke-DesktopReproduction audit $Root --report-sha256 $ReportHash` |
| 预测 / Capture · CUDA | `Invoke-DesktopReproduction capture $Root --report-sha256 $ReportHash` |
| 评分 / Score | `Invoke-DesktopReproduction score $Root --report-sha256 $ReportHash` |
| 独立复算 / Recount | `Invoke-DesktopReproduction recount $Root --report-sha256 $ReportHash` |
| 历史对照 / History capture · CUDA | `Invoke-DesktopReproduction history-capture $Root --report-sha256 $ReportHash` |
| 历史评分 / History score | `Invoke-DesktopReproduction history-score $Root --report-sha256 $ReportHash` |
| 独立计时 / Latency · CUDA | `Invoke-DesktopReproduction latency $Root --report-sha256 $ReportHash` |

## 5. 与原脚本的区别 · Differences from the local study

- 本入口在当前 Python 进程内调用冻结模块。成功的 `.exit.json` 记录 `origin=new-local-reproduction-v1` 和 `completion=module-return`。`code=0` 表示模块正常返回并通过末步完整性校验，不代表历史工作进程退出状态。不会补造缺失回执。
- The wrapper uses in-process module calls. It writes a **new** completion receipt only after a normal module return and final file verification. Wall time here spans the wrapper call and verification. There is no external worker check, process-name scan, GPU utilization probe, simulated device measurement or historical receipt import. The frozen CUDA memory checks still apply.
- Development calls the frozen `dev.py` for one key at a time. A separate local receipt binds the score digest to the training report. [Paired statistics](paired.py) retain the original comparisons, thresholds and bootstrap functions. The wrapper verifies report and archive provenance before aggregation. The optional post-hoc grounding slices and separate cross-device timing comparison are outside this entry point.
- All scoring calls accept only a known run key when needed and an independently checked report digest. Paths derive from fixed names in the verified plan. The runner does not accept caller-selected executables, replacement source trees or output paths. Use a trusted local Python environment. Hashes establish byte equality and do not establish the identity of the person who generated a report.

| 原方法文件 / Historical input | SHA-256 |
|---|---|
| `formal-v1.json` | `2dca5c0458177608c9cd210f45d936f8ce7abbee39c996a99afec9b885b719be` |
| `source-v1.json` | `54f11226968ac5d9a44a42e2b3a4b32695a82c9679301695c6871ec31383ea25` |
| `run_group.py` | `2041bcb9b49c73f7b88ae0751e6a20a2628b7a58e27a0a16aae38732f0f6f00a` |
| `audit_group.py` | `dfce0e231e2814a6fd181f26e67f7de7cd04ce22be8ee9bce7158020f76719d1` |
| `score_dev.py` | `9a423decc3536e30a9ae66361ce78bdd1bfb68c35c75002e5912dd0f8b201cd6` |
| `summarize_dev.py` | `b2466413aaa2f456fe643176ef23b88cf483222a8175cd996188594b47a89158` |
| `grounding_dev.py` | `5682ce1f3724c3eb45bc03dbb6f6e54c39bf1f1039fe9d16ed0a55aa8ef960a6` |
| `summarize_bench.py` | `3cb57629b1c2b9c64c63d521c3dad9bd3548637a2c0aba7fbd0515f549f6d1b7` |
