# 并行研究复核 · 2026-12-26

[English](./RECALL_AUDIT.en.md) · [协作 Issue](https://github.com/XueNianOfficial/OpenSkydive/issues/2) · [记忆实验](./RECALL_ALIASES.md)

## 计划先执行、后绑定会造成什么问题

独立的 [fast_planner.stream_qwen_plan](../openskydive/duplex/fast_planner.py) 曾按已解码的参数动作数，从请求参数列表末尾取值。输入“打开记事本写入「甲」，再打开便签写入「乙」”，模拟解码为 `记事本|写入|便签|写入`。读到第一次写入后，旧回调先发出乙。完整计划返回甲、乙，调用方却已经收到了乙、乙。只比较最终字符串会漏掉这种错误。

修复后保留确定前缀的提前派发。从首个写入、计算或滑块步骤起等待完整计划。检查已派发的完整步骤，禁止撤销后恢复派发。参数动作存在但与该类型的参数数量不符时，拒绝猜测。空步骤、截断输出和混入动作的停止符也会被拒绝。已经发出的打开窗口等前缀动作无法撤销。[31 项合成回归](../tests/test_recall_planner_binding.py)逐步核对回调负载。测试没有运行 Qwen，未修改 streams.py 的同名入口或 V3 计划协议。

## 已发布目标不等于已消费目标

[独立复核器](../openskydive/recall/protocol_audit.py)读取协作提交 `37505b7` 的 protocol01 归档。原始日志的时间次序通过检查。对 r01-c201-prefix 做负对照，将目标开始时间从 128.0726 ms 后移到 150 ms，动作约在 128.160 ms 发出。仅验证同名目标曾经发布无法抓到该错误。新复核按高精度 issue 边界查当前需求，检查请求版本、取消和失效时间、重复目标、翻页重试、回执顺序和浏览器事件。协作方[已确认复现并更新检查](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8088439165)。

[汇总数据](./recall/protocol-demand.json)覆盖 16 题 × 4 轮 × 4 路，共 256 条记录、544 次目标激活和 856 次动作派发，含 576 次打开与 280 次翻页。表中为毫秒 P50 / P95，open 指发出打开动作，页面显示和任务成功另行评估。

| 路径 | 有派发 / 总数 | 首次派发 | 首次 open | 改口到新 open，各 16 条 |
|---|---:|---:|---:|---:|
| prefix | 64/64 | 149.963 / 262.963 | 197.346 / 287.528 | 232.310 / 294.330 |
| buffered | 64/64 | 411.030 / 568.890 | 417.114 / 625.951 | 295.279 / 446.885 |
| symbolic | 60/64 | 640.824 / 803.926 | 640.824 / 838.804 | 475.980 / 680.142 |
| complete | 60/64 | 870.406 / 1066.984 | 889.856 / 1121.821 | 747.457 / 1023.904 |

前缀组在解码结束前发出动作 52/64，发出 open 51/64，另有一条只翻页。没有派发的请求不进入时延分位数。这里只发布聚合结果及源归档 SHA-256。测试用合成数据。最后一条命令另需协作分支的原始归档。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m pytest -q tests/test_recall_planner_binding.py tests/test_recall_protocol_audit.py
& $py -B -m openskydive.recall.protocol_audit --archive artifacts/recall/protocol01.jsonl.gz
```
