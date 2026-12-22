# Stage 9 · Visual Grounding Under Randomized Layouts and Chinese Rerouting

[简体中文](./GROUNDING.md) | English · [Project Home](../README.en.md) · [Open Cloud Harbor](./harbor.html) · Click-by-Click Replay (locally generated `artifacts/grounding/replay/index.html`) · [Source Code](../openskydive/grounding/) · Grounding Weights (locally generated `artifacts/grounding/pointer.pt`)

## How to Inspect

Open Cloud Harbor, click the task name in the top-left corner, enter order seed 95431 and layout ID 8016, and select “跨仓补发” (Split-Warehouse Resupply). Set the layout ID to 0 to view the standard interface. Keeping the order seed and task unchanged holds business data constant while randomizing window positions, bottom app order, form arrangement, search-bar orientation, dialog button order, and map station placement.

The replay lives in the local build directory and displays the screenshot behind each click with an orange marker at the predicted coordinates. It lists clicks only; typing, key presses, waits, and external events are recorded in [Full Action Data](./grounding_results.json) and [Chinese Input Log](./grounding_stream.json).

## Model and Control Flow

The high-level policy reuses Stage 8's frozen `Qwen3.5-4B` vision encoder, GRU, and recurrent Transformer, adding a fully convolutional pointer network that predicts spatial score maps across 19 target classes. Each 4 × 4 pixel patch is converted into channel features, followed by 8 convolutional layers extracting local text, icon, and control context. For each chosen operation, the executor queries the matching score map to pick click coordinates; if no reliable candidate is found, it stops rather than falling back to hardcoded coordinates.

Training data consists of 492 local crops from split-warehouse resupply and recall-and-archive runs across 12 layouts. The training collector uses DOM elements to generate target boxes. During policy inference, only screenshots and past actions are read; task IDs, page elements, scenario seeds, and final scores are never passed to the policy. Click grounding still relies on manually specified control classes and panel regions, legacy title icons to locate windows, font templates to read fields, and inventory readouts to choose target rows. Document search and form entry steps remain hand-written.

Because station labels are small, score maps occasionally assign two station names to the same button. Averaging predictions across shifted crops raised dev validation misclicks from 1 to 8 and was discarded. The final method finds 4 mutually separated candidate points, evaluates all 24 one-to-one assignments between the 4 station names and 4 candidates, and picks the highest-scoring assignment. This constraint assumes the current scenario has exactly 4 stations.

## Closed-Loop Evaluation and Verification

| Experiment | Local Result |
| --- | ---: |
| Visual-grounding executor (4 task types) | 16 / 16 completed |
| Stage 8 executor (same orders, same layouts) | 0 / 16 completed |
| Extra reroute during dispatch | 4 / 4 completed |
| Segmented Chinese reroute | 4 / 4 correct station and completed |
| Dev validation (independent → 4-station joint matching) | 512 / 513 → 513 / 513 |
| Unseen maps (independent → 4-station joint matching) | 128 / 128 → 128 / 128 |

On an RTX 5090, the 16 standard closed-loop runs performed 292 clicks with a median single-click grounding time of 3.60 ms (P95: 7.44 ms). Timing starts at crop extraction and ends at coordinate output, covering click grounding alone. All 8 automatic reroutes and 4 extra reroutes intercepted one pending request each with zero duplicate dispatches. Extra reroutes and segmented inputs reuse the same orders and cannot be counted as new independent orders.

Dev validation covers 123 local crops, where 132 of 513 targets receive target-row position hints. On 32 unseen maps, both methods hit all 128 stations. Joint matching fixed 1 misidentification of an already-selected station in the dev set; current independent checks do not establish that it generally outperforms independent prediction.

Formal closed-loop testing compares both executors under the same high-level policy across four order-seed / layout-ID pairs: 95431 / 8016, 17342 / 40651, 59316 / 77164, and 2741 / 99437. Each pair runs standard transfer, temporary reroute, recall and archive, and split-warehouse resupply; the new executor also receives an extra reroute during each of the four transfer runs. The evaluation budget is 45 high-level decisions.

> [!IMPORTANT]
> Those four layouts were previously run during shift-averaging trials, where one layout picked the wrong station after a reroute and the simulator rejected the invalid waybill; the corrected closed-loop results should therefore be treated as regression verification. The independent map check covers 32 other layouts, testing all four unselected stations per layout. It measures station grounding only and cannot substitute for full-task closed-loop completion rates. See [Independent Audit and Replay Check](./grounding_audit.json).

## Streaming Language Input

| Partial or Earlier Utterance | Final Input | Actual Destination | Final Input Handling Time |
| --- | --- | --- | ---: |
| 原定北岸站 (Originally North Shore Station) | 原定北岸站，现在切换到东港站 (Originally North Shore Station, switch to East Harbor Station now) | 东港站 (East Harbor Station) | 21.74 ms |
| 先别去松林站 (Hold off on Pine Forest Station) | 先别去松林站，请去南湾站 (Hold off on Pine Forest Station, go to South Bay Station instead) | 南湾站 (South Bay Station) | 22.67 ms |
| 去东港站 (Go to East Harbor Station) | 去北岸站，别去东港站 (Go to North Shore Station, not East Harbor Station) | 北岸站 (North Shore Station) | 20.24 ms |
| 先去北岸站 (Go to North Shore Station first) | 先去北岸站？不，去松林站。 (Go to North Shore Station first? No, go to Pine Forest Station.) | 松林站 (Pine Forest Station) | 17.48 ms |

The rightmost column measures from final text submission until the simulator receives the reroute, covering language classification and notice publication; screenshot capture, voucher reading, and re-dispatch still follow. Each example was timed once, all early-exiting at layer 16 and reusing 28 template tokens.

Stage 5's instruction classification head originally predicted three classes: primary station, fallback station, and pause. An adapter extracts one or two mentioned stations from the four known station names and maps them in fixed order to the primary and fallback slots. The shared Qwen language model, CUDA Graph, and early-exit classification head process the full current text, allowing revisions to an already-entered opening phrase. A destination is published only after the complete text passes confidence and stop-word checks; missing station names, too many candidates, pause commands, or low confidence keep the task paused.

When the first segment arrives, the host pauses the waybill and cancels the in-flight request. The evaluator advances 1800 ms of virtual time to verify nothing was dispatched before submitting the final text. Once the simulator receives a valid destination, it generates a new notice and voucher, and the visual policy must re-read the screen, re-attach the voucher, select the new station, and verify the seal code. Instruction classification, stale-request invalidation, and desktop error recovery are handled by separate modules.

> [!NOTE]
> This round tests segmented text only, without speech recognition or arbitrary place names. Short utterances reuse only the template prefix and cannot be used to infer incremental-reuse speedup on long text. If optional linear-attention acceleration kernels are unavailable at runtime, execution falls back to the PyTorch reference implementation. Single-click grounding latency excludes Qwen high-level action selection, browser screenshots, form typing, and waits.

## Reproduction

This stage reuses Stage 8's controller and screen-reading templates, Stage 5's language classification head, local Edge, and CUDA. If grounding weights already exist, data collection and training can be skipped.

```powershell
.\.venv\Scripts\python.exe -m openskydive.desktop.build
.\.venv\Scripts\python.exe -m openskydive.grounding.collect
.\.venv\Scripts\python.exe -m openskydive.grounding.train
.\.venv\Scripts\python.exe -m openskydive.grounding.evaluate
.\.venv\Scripts\python.exe -m openskydive.grounding.stream
.\.venv\Scripts\python.exe -m openskydive.grounding.audit
.\.venv\Scripts\python.exe -m openskydive.grounding.replay
```

Collection and replay data live under `artifacts/grounding`. Running `audit` requires keeping the local crops in the `check` directory. Re-collecting uses the current width-corrected app bar, so a few training crops may differ from the initial collection.
