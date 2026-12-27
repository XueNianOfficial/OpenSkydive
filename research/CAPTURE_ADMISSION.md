# snap02 准入超时与 snap03 方案

简体中文 · [English](CAPTURE_ADMISSION.en.md) · [原始方案](CAPTURE_PROBE_PLAN.md) · [公共启动参数](CAPTURE_PROBE_RETRY.md) · [审计代码](../openskydive/capture_study/admission.py)

## 两次启动均不计分

两次分别在独立匿名 Windows Job 中启动一次，退出码均为 1。两者均为 **0 段、0 窗、0 张截图**，不补写、不重启、不进入后续时延分母。没有模型输出或输入派发。

|回执|UTC（2026-12-26）|冷准入样本|两项均达标|最长连续合格段|中止位置|
|---|---|---:|---:|---|---|
|[snap01](capture/snap01.failure.json)|14:27:03–14:29:34|719|661|571–719，30.0518094 s|已准入；Edge 未设置 `--enable-automation`，CDP 拒绝核验|
|[snap02](capture/snap02.failure.json)|14:39:21–14:42:24|886|374|233–320，17.7097866 s|未准入，未启动 Edge|

编号从 1 起，含两端。第一批另有 5 个准入后样本。第二批冻结在 `4fbc118e8bb3e8394249a8df418af4605b781794`；遥测开始至结束 180.026090 s，最大采样间隔 0.2160887 s。利用率 >15% 且空闲显存 <20480 MiB 共 315 次，另 10 次仅利用率越界、187 次仅显存越界。原始报错：

```text
TimeoutError: no cold admission within 180 seconds
```

`artifacts/paired/snap02/` 只有配置与遥测。现场已核对两批全部原件、外层回执与错误日志摘要。[可公开投影](capture/admission.jsonl.gz)每批一行，依次为 `snap01`、`snap02`，每个样本只留相对纳秒、利用率越界布尔值、空闲显存不足布尔值。投影可复算连续时间与门槛，无法单独证明 GPU 读数或轮询时刻。`--local` 在原机复查全字段。板卡指标不归因于某一进程。

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.admission --local
python -X utf8 -B -m pytest -q tests/test_capture_admission.py
```

## snap03 · 启动前冻结

先在预约外只读筛查，连续 ≥60 s 利用率 ≤15%、空闲 ≥24576 MiB、温度 <80°C 才提议时段。14:52:28 UTC 首次取得 119 个连续样本，跨度 60.423541 s，最低空闲 27248 MiB。协调无冲突、启动前仍满足上述负荷条件时，以独立 `snap03` 编号启动一次。若错过时段或负荷回升则暂缓。筛查不能代替进程内从零计时的准入。

保持 `snap02` 全部测量和判分：离线、隐藏 CUDA、单线程 Torch/OMP/MKL；从开启遥测起限 180 s，连续 30 s 利用率 ≤15%、空闲 ≥20480 MiB；驻留样本年龄 ≤3 s、空闲 ≥12288 MiB、温度 <85°C。主动阶段限 55 s，单计时段限 256 帧，匿名 Job 在预约截止前终止自有进程树。排他新建 `artifacts/paired/snap03/`，任何失败立即停止并保留部分记录。

自有无头 Edge、网络拦截，无模型、动作或桌面。四臂均加 `--enable-automation`，A 为组内对照，L、V、B 分别加解除帧率限制、关闭 GPU 垂直同步及二者；只检查并保留规定的参数和版本。`ALVBBVLA`，40 段，128 窗。7658 静态第 2–12 帧，7650/7654 动态 40/75 ms 交叉，全部动态帧含收尾。串行 JPEG 92，960×576，原采集、时钟、刺激、两处合并像素和六平面敏感性不变。计 `ack ≤ start ≤ end < until` 的第一及第二张正确截图，30 ms 严格小于，另列实际曝光差 ≤1.5 ms 的配对。每臂仅两次启动，结果仅用于选择后续开发实验，不授权动作或修改默认。
