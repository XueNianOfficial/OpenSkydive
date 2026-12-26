# snap01 入口失败与 snap02 新方案

简体中文 · [English](CAPTURE_PROBE_RETRY.en.md) · [原方案](CAPTURE_PROBE_PLAN.md) · [失败回执](capture/snap01.failure.json) · [历史来源](CAPTURE_HISTORY.md)

## snap01 永久不计分

2026-12-26 14:27:03–14:29:34 UTC，`071db26561c4864b85662c0e0fb3f0b0c9decd97` 唯一一次启动退出 1。第 719 个样本通过冷准入，末段 149 个样本跨 30.0518094 秒，最高利用率 14%，至少空闲 27485 MiB。首次无头 Edge 启动后，浏览器级 CDP 核验返回：

```text
CDPSession.send: Protocol error (Browser.getBrowserCommandLine): Command line not returned because --enable-automation not set.
```

Playwright 1.66.1 在此次配置下没有设置该参数。尚未创建测试页，0 段、0 张截图、0 窗。`artifacts/paired/snap01/` 只含配置、准入和遥测三份 JSON；原始错误栈、外层进程回执和预检日志留在本机。无浏览器预检曾因 Windows 隐式继承丢失空 CUDA 掩码而拒绝，改为显式传递进程环境后通过；它没有验证 CDP 权限。两次错误分列。保留原目录，禁止再启动该编号或将其并入有效分母。

## snap02 · 采集前变更

只对四臂共同增加 `--enable-automation`，再检查同一自有无头 Edge 实例的参数。校验唯一的无头模式与公共参数，只保留公共参数和无头模式的确认值、两个实验开关及版本。拒绝缺失的请求开关、歧义值或重复项。完整命令行不保存。A 是带公共参数的组内对照；该参数的独立影响未知，不能与历史默认组等同。L、V、B 分别在此基础上添加 `--disable-frame-rate-limit`、`--disable-gpu-vsync` 及两者。参数存在不能证明浏览器内部如何绘制。

沿用[原方案](CAPTURE_PROBE_PLAN.md)其余约束：`ALVBBVLA`，40 段，128 窗，固定 7658 预热及静态对照，7650/7654 动态换位，40/75 ms，串行单请求，原时间戳、两种像素判定、第二张机会、配对与曝光敏感性。每臂两次浏览器启动，探索性比较。两次命中均只代表画面可用，不涉及模型输出或动作。原 `Latest`、`BrowserLatest`、`stimulate`、计时和判分文件保持 `071db26` 字节。

使用新建一次的 `artifacts/paired/snap02/`、独立匿名 Windows Job、离线 CPU 环境。仍须连续 30 秒利用率 ≤15%、空闲 ≥20480 MiB，准入上限 180 秒；驻留样本年龄 ≤3 秒、空闲 ≥12288 MiB、温度 <85°C。主动阶段 55 秒，单计时段 256 帧上限，任一错误立即停止并保留原件。不给桌面、模型或自动动作增加权限。采用事先约定的时段，仅在协同无冲突时执行一次。
