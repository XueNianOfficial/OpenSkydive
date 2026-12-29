# 让同一段拖动走向不同结局 · Replay a revision

[总设计](REVISION_DESIGN.md) · [Study design](REVISION_DESIGN.en.md) · [视觉训练](REVISION_MEMORY_TRAIN.md) · [Memory training](REVISION_MEMORY_TRAIN.en.md) · [生成器 / Generator](../openskydive/revision_memory/demo.py)

## 先看第一个片段

如果手上已有完整离线包，双击 `artifacts/demo/index.html`。页面自带图像和模型输出。打开后不会启动模型、访问网络或控制本机。

1. 保留默认的第一段和「放到首闪」。点「从头看」，卡片先左后右发亮。发出请求后两张卡片会换位。观察光标为什么从左移改为右移。
2. 点「逐帧对照」。在本次 M2 默认片段里，联合写入留下第 9、19 帧，逐帧打分留下第 19、20 帧。后两张都来自持续较久的第二次提示。切回「联合写入」看第一张图怎样改变。点任意缩略图可以回到原画面。
3. 将改口设为「取消拖动」，分别比较 100 ms 和 500 ms。旧移动在改口后仍可能生效。已经发送的松手也无法靠改口撤回。下方终局按队列排空后的结果判定。
4. 点「原始输出与耗时」。原始分数是未归一化的 logits。保护后派发表示这一格送出的命令，本帧生效表示先前送出且此时才到达的命令。逐步耗时来自生成回放时的 CPU 计算。进度条按环境时间推进，倍速仅改变观看速度。

默认使用 M2 的 49201 号联合读写模型和 731229 号完整快控，全部请求已预先转成类别。页面既不含 Qwen 的等待时间，也没有录入语音。样例只供观察机制，取开发编号 32、35、34 和区间 32–63 中第一个满足两次事件相邻的示例。默认 M2 最后一段选中 51。每段两种写入法各有 4 种初始请求、2 种换位及 7 种后续情况。四段共 448 条轨迹、7,168 个决策，另有动作结算尾帧。它们不计入留出分数。

## Watch the first scene

Open `artifacts/demo/index.html` from an extracted offline bundle. The page contains the images and model traces. It runs locally with no model service, network or desktop permissions. The controls are in Chinese.

1. Start with the first case and the first flash (放到首闪). Replay from the start (从头看). The left card lights up before the right. They swap after the request. Watch which way the pointer turns.
2. Switch between the per-frame score (逐帧对照) and the joint score (联合写入). The joint score keeps frames 9 and 19. The per-frame score keeps frames 19 and 20, both from the second flash. Click a retained image to find its exact time.
3. Ask to cancel (取消拖动) after 100 ms and again after 500 ms. Already issued movement or release can still take effect. The verdict includes effects after the last decision.
4. Expand the raw outputs (原始输出与耗时). The proposed action, guarded dispatch and current physical effect can differ. Scores are logits. CPU times were recorded at build time. The timeline follows the simulated clock.

The default build pairs M2 seed 49201 with controller 731229. Each request is already a category. The replay excludes language inference and speech. It uses development scenes 32, 35, 34 and the first adjacent pair in 32–63, which is 51 for M2. Each of four cases crosses two retention policies, four initial requests, two swap states and seven possible continuations. All 448 trajectories cover 7,168 decisions plus the input tail. They do not contribute to any held-out score.

## 从代码重建 · Rebuild

从源码开始时，先按[训练说明](REVISION_MEMORY_TRAIN.md)及[快控说明](REVISION_CONTROL.md)生成权重。解压的实验包已有权重。第二条命令以 Node 标准库核对回放数据。最后一条只测试模型接口，使用小型 CPU 夹具。重建时详尽计时会变化，文件散列也会改变。

For a source checkout, create the [memory](REVISION_MEMORY_TRAIN.en.md) and [motor](REVISION_CONTROL.en.md) checkpoints first. The local experiment bundle already includes them. The second command checks the replay data with stock Node. The last one uses small CPU fixtures. Rebuilding records new timings and changes the file digest.

```powershell
python -m openskydive.revision_memory.demo --out artifacts/demo/rebuilt.html
node tests/test_revision_demo_offline.cjs artifacts/demo/rebuilt.html
python -m pytest -q tests/test_revision_demo.py
```

`--pair 0|1|2` 选择配对种子，`--variant mixed|single|repeat` 切换事件分布。可指定 `--seed 32` 查看同场四历史。历史下标以程序的零为起点，页面帧号从 1 起算。

Choose paired initialization with `--pair 0|1|2` and event family with `--variant mixed|single|repeat`. Use `--seed 32` to see all four histories of one scene. The program stores zero-based indices and displays one-based frame numbers.

## 核对画面与计时 · Rendering and timing

本机回放另用隔离的 Chrome Headless Shell 核对交互和窄屏布局。先以默认路径生成 `artifacts/demo/index.html`，将 `OPENSKYDIVE_DEMO_SHELL` 指向仅供测试的 `chrome-headless-shell` 可执行文件，再运行 `python -m pytest -q tests/test_revision_demo_browser.py`。缺少夹具时这项检查会跳过。测试使用 Playwright 的离线页面，截图保存在 `artifacts/demo/`。

每种策略只写一次，控制器中途收到新请求时沿用已累积的循环状态。上移和拾取等准备动作由环境脚本执行。单线程 CPU 按 `perf_counter_ns` 记录写入、读取与控制。回放对保留分数进行的额外离线复核不计入模型写入时间，控制分段包含 PyTorch 钩子与系统调度开销。

For an additional layout and interaction check, build the default `artifacts/demo/index.html`, point `OPENSKYDIVE_DEMO_SHELL` to a test-only Chrome Headless Shell and run `python -m pytest -q tests/test_revision_demo_browser.py`. This optional check requires Playwright and saves screenshots under `artifacts/demo/`.

The environment scripts pickup and initial motion. Each writer runs once per history. Revisions preserve the controller state. Single-threaded CPU timings exclude a second offline check of retention scores. Control timing includes PyTorch hooks and host scheduling.
