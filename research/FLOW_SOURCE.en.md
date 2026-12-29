# Flow · Can an earlier view confirm the target after an interruption?

[简体中文](FLOW_SOURCE.md) · [Protocol](FLOW_SOURCE_PROTOCOL.md) · [Scenes](../openskydive/flow/source_scene.py) · [Memory](../openskydive/flow/source_memory.py) · [Scoring](../openskydive/flow/source_study.py) · [Record](flow/source_study.json.gz)

**The candidate failed.** Two readers share a capture. One recognizes glyphs quickly, the other reports availability later. Allowing the slow observation to predate a new command raised correct virtual dispatches under 30 ms from 2 to 76 per 448 ordinary windows. Incorrect dispatches rose from 5 to 115. This offline study leaves the default path unchanged.

## Input and timing

* We projected 32 all-enabled four-target layouts from the old Reader bank onto a 240 × 144 canvas at quarter scale. We generated 32 disjoint layouts on the right. Both sets use newly drawn RGB tiles with a 13 × 13 glyph and an 11 × 2 status stripe in a 19 × 19 square. No fonts, private data or model weights are needed.
* Both readers find tiles from pixels. The fast reader uses shape alone. The slow reader checks status as well. They share the renderer's closed vocabulary and assume known scale. Costs come from a simulated clock. These assumptions preclude claims about open-world recognition or processing speed.
* A binding, interrupt, revision and nested interrupt precede two scored returns. Command types and bindings are given. A return carries no target. Commands win ties with callbacks. The same index uses the same clock, command order and target permutation in both layout strata.
* Captures are spaced 8, 12 or 16 ms apart. Fast reads take 3–7 ms. Every third capture has a slow callback after 15–27 ms. Stress drops the first three sources after each return, delays every fifth fast callback by another 31 ms and replays every seventh 41 ms after delivery. Two channels on one source cannot supply two independent observations.
* We lock the first proposal in a half-open window, even if a later proposal would be right. We evaluate the supporting capture, callback and virtual dispatch at callback +8 ms separately. A command or end of stream at or before dispatch cancels it. Timely requires a correct virtual dispatch strictly before command +30 ms. This study did not issue real actions or measure task completion, model execution or end-to-end latency.

## Results

Each layout stratum contains 32 clocks × 2 returns × 7 visible interventions. Every row below is the result for **each** stratum separately. The counts agreed exactly. Shared clocks, paired scenes and policy arms cannot be pooled as independent trials. Each row has 448 windows. Windows without a proposal remain in the denominator.

|Delivery|Arm|First right|First wrong|None|Sent right|Sent wrong|Cancelled|Sent right <30 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|normal|hold|210|238|0|199|249|0|199|
|normal|fresh|304|80|64|269|115|0|137|
|normal|fast|304|80|64|269|115|0|137|
|normal|slow|345|30|73|337|30|8|2|
|normal|double|308|76|64|309|75|0|48|
|normal|reset|370|5|73|362|5|8|2|
|normal|linked|298|80|70|258|115|5|76|
|stress|hold|192|256|0|185|263|0|151|
|stress|fresh|378|6|64|384|0|0|0|
|stress|fast|378|6|64|384|0|0|0|
|stress|slow|366|0|82|348|0|18|0|
|stress|double|378|0|70|378|0|0|0|
|stress|reset|351|0|97|333|0|18|0|
|stress|linked|351|0|97|333|0|18|0|

Hold reuses the last unique hit even on missing input. Fresh accepts the first read of a new maximal source. Fast and slow restrict fresh to one channel. Double needs two consecutive matching sources after the command. Linked requires a post-command fast hit, a strictly earlier slow anchor and unambiguous agreement across all intermediate observed sources. The latest age is at most 32 ms, anchor age at most 64 ms, adjacent gaps at most 24 ms. Reset additionally requires the anchor to have been captured since the latest command. Policies receive command events and timestamped reader hits. Hidden transitions and scoring labels stay with the evaluator.

## Failure analysis

* **Normal delivery.** Reset and linked shared 255 correct dispatches. Linked gained 3 and lost 107. It retained both timely successes and gained 61 more on unchanged targets and 13 before a delayed move. On the first 224 returns, first errors rose from 2 to 41 and wrong dispatches from 2 to 60. On the second 224, these counts rose from 3 to 39 and 3 to 55.
* **Visible disablement.** For 40 ms a stripe shows that the target is disabled. Fast ignores it. Linked made 64 wrong first proposals and 64 incorrect dispatches. Reset had 58 correct dispatches, 3 cancellations and 3 abstentions. On all 32 first returns, the complete observed prefixes in the stable and disabled scenes were identical before the 22 ms cutoff for a timely proposal. Earlier interventions can already distinguish the histories on the second return.
* **Motion during dispatch.** The target moves 16 ms after the command. Linked made 16 first errors. Another 35 proposals became wrong during the queue delay. In old layout 0, the first return at 500 ms restores D. The 505 ms capture supports (84,76) at 511 ms. The target moves to (120,76) at 516 ms, leaving the 519 ms dispatch wrong. Reset still made 5 dispatch errors in this condition.
* **Three lost captures.** Even at zero phase, the next eligible frame takes at least 24 ms to start, then 3 ms to read and 8 ms to dispatch. This 35 ms minimum rules out timely success. The minimum 32 ms gap to the last pre-command source also breaks the 24 ms chain. Both policies produced identical proposals in all return windows. An independent reviewer identified this structural limit before seeing any scores. The original criterion stands. Hold can appear timely using old evidence.
* **Hidden disablement.** Another 64 windows per stratum and transport have the same RGB and all the same inputs as the stable control but are disabled for 40 ms. Under ordinary delivery all 64 linked dispatches were correct in the stable world and incorrect in the hidden one. This impossibility control is reported separately.

## Reproduction

The 1,024 episodes include the full design, callbacks, proposals and window scores. A callback records arrival, source ID, capture start, channel, replay flag and hits. A proposal records its callback index, target, x, y, supporting source ID and capture start. Indices begin at zero. The evaluator obtains all proposals before consulting world state. An independent implementation matched all 75,136 callbacks, 288,292 proposals and 14,336 per-arm scores on the same episodes.

The uncompressed record has SHA-256 `4717393ee9f5c84bbe9d694a9246c0b70e7ad0e7867de56e00174d2599d86f41`. Verification regenerates all scenes and compares the complete record byte for byte. To write a new file use `--output` and an unused path.

```sh
python -B -m openskydive.flow.source_study --verify research/flow/source_study.json.gz
python -B -m pytest -q tests/test_flow_source_memory.py tests/test_flow_source_adversarial.py tests/test_flow_source_scene.py tests/test_flow_source_study.py
```
