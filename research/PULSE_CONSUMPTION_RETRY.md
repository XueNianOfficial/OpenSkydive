# 瞬变定位：Windows 监督失败与一次复验

简体中文 · [English](PULSE_CONSUMPTION_RETRY.en.md) · [原预注册](PULSE_CONSUMPTION_PROTOCOL.md)

2026-12-26，查看任何 `pulse04` 窗口得分之前固定。[技术失败记录](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8093089379)。

* `pulse04` 使用 `ce66405ce8e1946cfbcd774c195b3b1ecfa06b48`，12:29:12 UTC 启动，12:29:50 准入，12:33:45 退出。启动的程序返回 0；外层监督器退出 1，报 `ValueError: missing child completion`。3 次预热、72 次正式解码的文件均在，9 张去重原图。78 份 JSON 原件的文件名→SHA-256 映射按键排序、紧凑 UTF-8 JSON 摘要为 `c3135e4b52562b5b2dacd868774cf78ee22ba391ba171205ac84780e6b97b2e8`。物理卡、会话与文件摘要相符；父进程记录的 `Popen.pid` 和 Python 工作进程自报 PID 不同。无模型探针复现：Windows 虚拟环境入口另启解释器，入口 PID 对应解释器的父 PID。原件未记录该父 PID，不能补证。完整保留原件，标为**监督失败**。只诊断技术失败，不统计效果、不合并、不进入决策。
* 新 ID `pulse05`，只允许一次新的正式启动。保留 `42b8e6d52bdf35fd0916d41af3eb76d5cb6f06b2` 全部实验条件、顺序、分母、门槛、模型与安全边界。冻结 `ce66405` 的订阅、观察、刺激、读取、定位和计分。唯一变更是批次身份与进程监督：在本机直接启动基础解释器并指定原虚拟环境入口，预检其解释器环境及包路径，准入前核对父子 PID，结束后重新比对进程、会话、物理卡和文件。失败继续保留，不启用间接匹配或降级通过。
* 仅在 `pulse05` 监督成功、完整性和时间顺序通过后用于原先的采用门槛。主表保留原来两处各自 56×56×3 个通道值的平均绝对误差，另按[第一次采集前的澄清](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8092968575)报告六个单独颜色平面均满足阈值的结果。两套分母相同。逐次检查监听结束、关闭置位、同步信号和生产者排空。无外部交换认证。即使达到研究门槛，保持默认路径不变。
