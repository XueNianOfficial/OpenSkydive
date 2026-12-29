# Desktop policy scaling methods

[中文](desktop-scale.zh-CN.md) · [Development results](../research/DESKTOP_SCALE_RESULTS.en.md) · [Reconstruct V1](../research/DESKTOP_REPRODUCTION.md) · [Complete V2 trajectories](../research/DESKTOP_CONTINUITY.en.md) · [Frozen protocol](../openskydive/desktop_scale/protocol.py)

The historical XU−LU development difference was **+0.4683 percentage points**, below the preregistered one-point threshold. See the [results and intervals](../research/DESKTOP_SCALE_RESULTS.en.md).

The study asks whether wider models, Ubuntu demonstrations or auxiliary recordings improve offline next-action predictions at a fixed action budget. The primary comparison is XU versus LU with identical data. Timing starts with inputs already in host memory and excludes screen capture, dispatch and application response. The policy does not operate a live desktop in this study. Single-step hits cannot establish complete task success.

## Five conditions

| Arm | Parameters | Action training pool | Video supervision |
| --- | ---: | --- | --- |
| LV | 24,655,647 | V1 | Yes |
| XV | 98,484,015 | V1 | Yes |
| LU | 24,655,647 | V1 + V2 | Yes |
| XU | 98,484,015 | V1 + V2 | Yes |
| X0 | 98,484,015 | V1 + V2 | No |

The [policy](../openskydive/desktop_scale/model.py) uses pyramid base width, fusion width and sequence dimension of 72 / 192 / 256 for L and 144 / 384 / 512 for X. Both use 2, 4 and 4 blocks. Totals include 256 or 512 fixed embedding padding entries. Training checks gradient connectivity and nonzero gradient coverage separately. No frozen language model participates.

- OpenCUA's [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) (MIT) contributes 47,685 Windows/macOS V1 and 34,439 Ubuntu V2 training rows after cleaning and regrouping. Use 384×224 pre-action RGB, a strictly adjacent previous image, eight prior actions and up to 256 whole UTF-8 bytes from the cleaned first sentence. Never substitute an older frame for a missing predecessor. Mask unknown events while keeping their positions. Physical time is unknown. V2 stores 32 prior steps, of which the policy reads the latest eight.
- Markov AI's [computer-use-large](https://huggingface.co/datasets/markov-ai/computer-use-large/tree/b50aeccec6d24a56ed4f8fbb9f5b2a16846b46a9) uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected recordings, sampled triples by presentation timestamp, resized and letterboxed frames. The previous interval is an input. Future frames and the following interval serve only supervision or scoring. Recordings supply no click labels.
- Seed 51271 runs LV, XU, X0, LU, XV. Seed 51272 reverses the order. Each run has 6,000 updates of 32 action rows, with 16 additional video triples where applicable. Match initialization by width and seed and action order by pool and seed. Offset recording seeds by 100,000. Shuffle rows uniformly and avoid duplicates within each batch. Equal action budgets allow different total compute.
- Fused AdamW uses β=(0.9,0.999), ε=1e−8, weight decay 0.02 and gradient norm limit 1. Train with FP32 weights and BF16 forwards. Warm up linearly from 10% of 4e−4 to the full rate in 180 steps, then use cosine decay to 10%. Per-pool class weights use the fourth root of the largest count divided by the class count, with denominator at least 1 and weight at most 4. Step 3,000 is diagnostic. Evaluate the primary contrast at step 6,000.

## Decision rules

1. [Development scoring](../openskydive/desktop_scale/evaluate.py) starts after sealing training. A joint hit requires the correct action and Euclidean distance ≤ 0.05 on the normalized canvas. Include every true point in the denominator, even without a prediction. Average paired XU−LU differences across seeds per row, average rows within each population, then weight V1 and V2 equally.
2. [Statistics](../openskydive/desktop_scale/metrics.py) resample entire components independently within each population 10,000 times using seed 771213. Report a 95% percentile interval conditional on the training seeds. An improvement requires at least one percentage point overall, a positive lower bound, positive equal-population deltas for both seeds and nonnegative seed-averaged deltas in both populations. XV−LV, XU−XV, LU−LV and XU−X0 are secondary.
3. Also report localization, confusion, macro F1, balanced accuracy, stop errors, removal of action history or the previous image, frame gaps and targets over 0.10 from the latest known point. Instruction swaps require distinct groups, nonempty instructions and different bytes after truncation. Report the swappable subset separately. Video scores cover change errors over a 16×16 grid and top-34 hits.
4. [Timing](../openskydive/desktop_scale/bench.py) uses V1 development only because V2 lacks comparable mid-trajectory gaps. Warm up 12 pairs at batch size one. Compare cached and fully recomputed predictions on 96 pairs each for steady instructions, changes, real gaps and resets. Report P50, P95, P99 and counts over 30 ms. Judge the P95 target independently of accuracy. Full recomputation batches adjacent frames together. An untimed check repeats the forward one frame at a time. The `cache_check` and `single_frame_check` fields compare timed paths and matched batch shapes respectively, tracking action disagreements, coordinate differences over 1e−5 and maximum output discrepancies.

## Start on CPU

Use the root of a trusted checkout with Python 3.12, project-pinned PyTorch, NumPy, pytest and the `desktop` dependencies. Preserve tests, original source bytes and LF endings. These commands hide CUDA, use one thread, generated arrays and small models, and require no corpus or existing weights.

```powershell
$Run = '../desktop-scale-01'
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
$Plan = '5faae38820d550a86440bc9e22954d411ebe9473bf2d5e80fb7922f4c56b08ed'
python -B -m openskydive.desktop_scale plan --out "$Run/lock.json"
if ($LASTEXITCODE) { throw 'plan failed' }
if ((Get-FileHash -LiteralPath "$Run/lock.json" -Algorithm SHA256).Hash.ToLowerInvariant() -cne $Plan) { throw 'unexpected plan' }
python -B -m openskydive.desktop_scale synthetic --lock "$Run/lock.json" --sha256 $Plan --out "$Run/synthetic"
```

The plan digest matches the historical fourth registration. It covers specified V1 dependencies, all immediate Python files in the scaling package and `tests/test_desktop_scale*.py`. The design document digests are identifiers only. The command cannot restore or verify their private originals. Adding matching files changes the plan. Investigate any mismatch before proceeding and register method changes separately. Successful synthetic tests establish code checks on this environment only. Training outcomes and GPU latency require separate evidence.

## Real data and dedicated GPU

Replace angle-bracket placeholders in the templates below. Use only an authorized private V1 root containing `processed/agentnet`, `processed/video`, `data-reports` and an audited `continuity/v2`. Readers verify reports, training and development manifests, fingerprint indexes and actual RGB copies. Missing proofs or mismatches block the registered workflow. Keep outputs, weights, examples and predictions outside version control. Allow 5,516,213,424 bytes for checkpoint tensors and at least another 2 GiB for logs and scoring.

Arrange exclusive time on one BF16-capable GPU with at least 22 GiB free and expose only that device. The `--exclusive` flag records the allocation and cannot evict other processes. Use ISO 8601 deadlines with time zones. The 1,800-second pilot runs 100 training steps per arm, excluding the first 20 from steady-state estimates. The full session allows up to four hours with a 22 GiB PyTorch reservation limit. Earlier deadlines take precedence. Use the second command only if the pilot admits the projected run within the remaining window.

```text
python -B -m openskydive.desktop_scale pilot --lock <lock> --sha256 <plan> --synthetic <synthetic-dir> --synthetic-sha256 <synthetic> --root <root> --out <pilot-dir> --until <pilot-deadline> --exclusive
python -B -m openskydive.desktop_scale all --lock <lock> --sha256 <plan> --pilot <pilot-dir> --pilot-sha256 <pilot> --root <root> --out <study> --until <deadline> --exclusive
```

For separate launches, retain the pilot and replace `all` with the four commands below. Keep the study output directory and deadline unchanged across the session. Each stage writes once. Independently record and check upstream digests before passing them on. The value `<plan>` identifies the plan SHA-256. Other digest arguments identify the corresponding stage's `result.json` SHA-256.

```text
python -B -m openskydive.desktop_scale train --lock <lock> --sha256 <plan> --pilot <pilot-dir> --pilot-sha256 <pilot> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale evaluate --lock <lock> --sha256 <plan> --train-sha256 <train> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale bench --lock <lock> --sha256 <plan> --train-sha256 <train> --root <root> --out <study> --until <deadline> --exclusive
python -B -m openskydive.desktop_scale report --lock <lock> --sha256 <plan> --train-sha256 <train> --evaluate-sha256 <evaluate> --bench-sha256 <bench> --out <study>
```

The `status --out <study>` command inventories stage markers only. The `report` command checks file inventories, model and checkpoint identities, timing records, execution order and budget, then summarizes them in `study.json`. Recomputing the original report requires the historical private receipts, weights and inputs. A new execution generates its own evidence.
