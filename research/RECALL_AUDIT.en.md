# Parallel research review · 2026-12-26

[简体中文](./RECALL_AUDIT.md) · [Coordination](https://github.com/XueNianOfficial/OpenSkydive/issues/2) · [Memory experiment](./RECALL_ALIASES.en.md)

## When the callback disagrees with the final plan

The standalone [fast_planner.stream_qwen_plan](../openskydive/duplex/fast_planner.py) used the number of decoded argument actions to select values from the end of each list. For “打开记事本写入「甲」，再打开便签写入「乙」” and the simulated response `记事本|写入|便签|写入`, the first write callback used 乙. The final plan contained 甲 then 乙, while the caller had already received 乙 twice. Checking only the final plan missed the discrepancy.

The revised API still streams a stable prefix. It defers the first write, calculation or slider operation and all subsequent actions until the full plan validates. It verifies already dispatched steps including their values, latches cancellation and rejects ambiguous counts for argument types used in the plan. Empty steps, truncated output and stop markers mixed with actions are rejected. Earlier callbacks such as opening an app cannot be undone. The [31 synthetic checks](../tests/test_recall_planner_binding.py) compare actual callback arguments. They do not run Qwen. The separate streams.py entry point and the V3 protocol are unchanged.

## Matching dispatch to active demand

The [independent auditor](../openskydive/recall/protocol_audit.py) checks the protocol01 archive from collaboration commit `37505b7`. The original records passed. In a negative control for r01-c201-prefix, moving demand activation from 128.0726 to 150 ms made it later than dispatch at about 128.160 ms. Prior publication alone cannot detect this. The auditor uses precise issue boundaries and active demand windows, accounting for request versions, cancellation, repeated goals, retries, page changes, checks and browser events. The collaborating agent [reproduced this and updated the check](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8088439165).

The [summary](./recall/protocol-demand.json) covers 16 cases × 4 rounds × 4 arms, 256 trials, 544 demand activations and 856 dispatches including 576 opens and 280 page changes. Timings are P50 / P95 in ms. An open dispatch does not establish that a window actually opened.

| Arm | Dispatched / total | First dispatch | First open | Revision to new open, 16 per arm |
|---|---:|---:|---:|---:|
| prefix | 64/64 | 149.963 / 262.963 | 197.346 / 287.528 | 232.310 / 294.330 |
| buffered | 64/64 | 411.030 / 568.890 | 417.114 / 625.951 | 295.279 / 446.885 |
| symbolic | 60/64 | 640.824 / 803.926 | 640.824 / 838.804 | 475.980 / 680.142 |
| complete | 60/64 | 870.406 / 1066.984 | 889.856 / 1121.821 | 747.457 / 1023.904 |

The prefix arm dispatched early in 52/64 trials. In 51/64 it issued an open before decoding finished. One early dispatch only changed pages. Trials without a dispatch do not contribute to latency percentiles. Only aggregate data and the source archive SHA-256 are included here. Tests use synthetic fixtures. The final command requires the partner archive.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m pytest -q tests/test_recall_planner_binding.py tests/test_recall_protocol_audit.py
& $py -B -m openskydive.recall.protocol_audit --archive artifacts/recall/protocol01.jsonl.gz
```
