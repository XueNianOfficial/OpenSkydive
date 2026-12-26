# snap03：冷准入未通过

简体中文 · [English](CAPTURE_TIMEOUT.en.md) · [启动前方案和前两次失败](CAPTURE_ADMISSION.md) · [回执](capture/snap03.failure.json) · [逐样本投影](capture/snap03.admission.jsonl.gz)

冻结 `9046997f77f443714f07a8dd8607334513fe7200`。2026-12-26 15:01:17.463952–15:04:21.453112 UTC，匿名 Windows Job 唯一启动退出 1，**未启动浏览器，0 段、0 窗、0 图，无模型或输入**。该编号关闭，不补采、不计入任何截图对照。原始错误：

```text
TimeoutError: no cold admission within 180 seconds
```

进程内遥测 180.046346 s，883 个样本，最大间隔 0.2161681 s。540 个样本同时符合利用率 ≤15%、空闲显存 ≥20480 MiB；343 个仅利用率越界。最长连续合格区间为第 56–122 个样本（从 1 起，含两端），跨度 13.4622307 s。准入要求 30 s。整卡读数无法识别占用方。与上次不同，本次没有样本触及冷准入显存下限。

预约前的 60.423541 s 只读筛查已于 14:52:28 UTC 结束。启动前又尝试了额外一次连续观测，但该进程超时，缓冲区没有落盘，无法验证这段时间的负荷。外层在正式启动前再次读取单个样本并检查利用率、空闲显存与温度。以上都不能保证随后连续空闲。原件仅有配置、遥测与私有监督回执、日志。三个失败批次的投影共有 2,493 个样本，前两次投影保持原字节。

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.admission --local
python -X utf8 -B -m pytest -q tests/test_capture_admission.py
```

`--local` 需要原机文件；公共复算只使用相对时间与两个越界标记。下次申请前延长只读观察并逐条落盘，运行前再核对协同和负荷，保留进程内冷准入、驻留和主动时间限制。先用[历史导航](CAPTURE_VERIFICATION.md)使用过的图像离线检查真实 CPU Reader，独立报告模型耗时。
