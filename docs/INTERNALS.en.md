# From a frame to an action

[简体中文](INTERNALS.md) · [Developer guide](../DEVELOPMENT.en.md) · [Reproduction guide](REPRODUCE.en.md)

Suppose the user asks to open Camera and then Mail. As Camera opens, the user switches the target to Calendar. The system needs to answer three questions. Was the current frame captured before or after the click? Which old actions have already been sent? Did Calendar actually reach the foreground?

The repository isolates these questions in separate experiments. They have different models, observations and scoring rules. A latency from one and an accuracy from another cannot describe a single end-to-end system.

| Experiment | One step | Scope |
| --- | --- | --- |
| [Desktop policy V1](../openskydive/desktop_policy/model.py) | Pre-action screen, text and history → action class, location and change map | Recorded human traces. Predictions cannot change the next frame |
| [Stream Clock V2](../openskydive/stream_clock/model.py) | Synthetic frame, message, interval and last action → grid pointer and press/release decision | Actions affect the next frame. A simulator advances time |
| [Atlas](../openskydive/atlas/runtime.py) | Qwen plan, icon features and favorite memory → one click | Known icons in an isolated browser |
| [Relay](../openskydive/relay/runtime.py) | Plan prefix, continuous frames and before/after evidence → one dispatch and a verdict | Isolated page, limited apps and retryable actions |
| [Duplex](../openskydive/duplex/runtime.py) and [Flow](../openskydive/flow/) | Source, encoder, clock and requests → scheduling, reuse and commit decisions | Depends on the adapters used by each study |
| [Tempo](../openskydive/tempo/live.py) | Screen, issued commands, timing and new text → motion, release, hold or cancel | One response shared across 32 simulated foreground branches |
| [Refer](../openskydive/refer/) | Marked snapshot, current image and a valid reply → a new location or abstention | Scripted responses. Two prior proposals are supplied |

## After a question, the user says “the circled one”

In the [Refer editor](../research/REFER_DESIGN.en.md), two candidates may have swapped positions by the time the user answers. The old image identifies what was circled. The current image determines where a placement could still succeed. Separating these reads tests what the system actually remembers.

```mermaid
sequenceDiagram
    participant User as Scripted user
    participant Plan as Language
    participant Vision as Visual memory
    participant Loop as Controller
    participant App as Isolated editor
    App->>Vision: Initial view and two past proposals
    User->>Plan: First utterance
    Plan->>Loop: Need clarification
    Loop->>User: Mark the captured view and send the question ID and epoch
    App->>Vision: Candidates have moved
    User->>Loop: The circled one
    Loop->>Plan: Validate question ID and epoch on receipt
    Plan->>Loop: Return prediction and recheck authority before adoption
    Loop->>Vision: Select evidence by the earlier mark
    Vision->>Loop: Locate on the new screen or abstain
    Loop->>App: Issue movement and release only with authority and a location
    App->>Loop: Apply after the queue delay and preserve late effects
```

This is the logical order for a valid reply. The scripted replay charges measured language and vision latencies. The scene changes on a predefined schedule. This diagram establishes neither concurrent device execution nor human response times.

- [Dialogue](../openskydive/refer/dialog.py) distinguishes asking, receiving an answer and still having authority to use it. An unasked branch cannot borrow a hypothetical reply. Even a semantically correct but expired answer cannot authorize a command.
- [Localization](../openskydive/refer/vision.py) retains two 32×32 RGB patches and a role byte per stream. Explicit ordinal requests bypass the overlay. For a shape reply the old mark identifies which patch to seek among shared current candidates. Identical copies can be indistinguishable. Abstaining can prevent a wrong choice or lose a feasible placement.
- [Execution](../openskydive/refer/judge.py) moves at most 24 pixels per tick. Effects follow issuance by one or three ticks. The queue drains after the deadline. A release already sent cannot be recalled. [Tempo replay](../research/TEMPO_REPLAY.md) case 77 illustrates this timing failure.

The separate [speech study](../research/SPEECH_ACTION_DESIGN.en.md) distinguishes pausing at voice onset, receiving a final transcript and authorizing an action. The first cue can delay commitment. The later decision requires semantic and current visual evidence. The [motion study](../research/FOLLOW_DESIGN.en.md) removes the two history boxes. Each protocol states exactly what its policy observes.

## How desktop policy V1 processes an observation

[Sample construction](../openskydive/desktop_policy/data.py) separates observations from supervision. The model starts from random weights. It receives no Qwen plan, app identifier, current action, future image or test answer. `Policy.forward` batches six inputs and `Policy.step` reuses features within a session.

| Input | Shape | Meaning |
| --- | --- | --- |
| `rgb` | B × 224 × 384 × 3 | Current uint8 RGB frame, resized and centered with padding |
| `tokens` | B × 256 | Up to 256 UTF-8 bytes, cut at a character boundary. Add one to each byte and pad with zero |
| `history` | B × 8 × 4 | Eight earlier slots, oldest first and left padded. Each holds class ID, x, y and coordinate validity |
| `prev_rgb` | Same as `rgb` | Immediately preceding frame from the same source |
| `prev_valid` | B | Whether that frame is available, independent of action history |
| `dt_ms` | B | Inter-frame milliseconds. AgentNet lacks a reliable clock and uses zero |

### Computation

1. **Space.** A shared convolutional pyramid encodes both frames. Strides 8, 16 and 32 merge into a 28 × 48 map. Preserve the signed feature delta and its magnitude for a valid pair. A gap zeros both the delta and the time input.
2. **Text.** Byte embeddings pass through 1D convolutions and two attention pools. A new message replaces the current representation. Omitting a message preserves it.
3. **Memory.** Eight action embeddings and a query form nine items. The query combines text, spatial means and maxima, absolute change, validity and `log1p(dt_ms / 1000)`. A GRU reads them in order. Only the final item queries valid history and itself through four attention heads. Each step recomputes this bounded window. Only `visual`, `message` and `history` persist.
4. **Location.** Valid historical coordinates form soft position maps. FiLM scales and shifts spatial features using context. The peak cell of a 28 × 48 heatmap receives an offset of up to half a cell per axis. The result is normalized `xy` on the padded canvas. Action classification pools visual features over the entire probability map, so choosing the peak alone would change it.
5. **Change.** A separate head outputs a 14 × 24 probability map. In a recording triplet, the first two frames are inputs and the third provides supervision only. Unannotated video contributes no action labels.

### Minimal state example

Run the Python snippet from a checkout with dependencies installed. Random initialization and black frames exercise the interface only.

```python
import torch
from openskydive.desktop_policy.model import Policy, encode_text, encode_history

net = Policy("small").eval()
rgb = torch.zeros((1, 224, 384, 3), dtype=torch.uint8)
event = encode_history([[{"action": "move", "xy_valid": True, "xy": [0.2, 0.7]}]])
with torch.inference_mode():
    first, s = net.step(rgb, encode_text(["打开相机"]))
    second, s = net.step(rgb, previous_action=event[:, -1], state=s,
                         dt_ms=torch.tensor([32.0]))
    revised, s = net.step(rgb, encode_text(["改为打开日历"]), state=s,
                          prev_valid=torch.tensor([False]))
assert revised["action"].shape == (1, 9)
assert revised["xy"].shape == (1, 2)
assert revised["change"].shape == (1, 14, 24)
assert torch.equal(s.history, event)
```

Start each session with `state=None`. Supply a full prefix as `history` or append one actual prior action via `previous_action`. Passing both raises an error. An existing state implies a valid frame by default. Explicitly pass a false `prev_valid` tensor at a gap. The third call retains the known move, replaces the text and ignores stale visual differences. This checks state handling only.

The [nine classes](../openskydive/desktop_data/actions.py) are click, double click, right click, drag, scroll, type, key, move and stop. The model emits neither text payloads nor key identities. Drag scoring checks the pickup point alone. The `stop` class cannot serve as an emergency stop.

In the [independent evaluation](../research/DESKTOP_RESULTS.en.md), a joint hit requires the right class and normalized Euclidean distance ≤0.05. On 4,923 labeled locations, the large plain model averaged 18.19% and the mixed model with additional recordings 18.47%. The difference interval crosses zero. Clearing history reduced the mixed score to 10.43%. Permuting nonempty instructions yielded 18.31%. Useful next checks include how much the model relies on action repetition and whether changing only the request changes its prediction.

### Memory length after scaling

The [scaled model](../openskydive/desktop_scale/model.py) increases the base, fusion and sequence widths from 72 / 192 / 256 in L to 144 / 384 / 512 in X. Parameters grow from 24,655,647 to 98,484,015 while residual block counts and window length stay fixed. [Ubuntu V2](../research/DESKTOP_CONTINUITY.en.md) records up to 32 prior steps, but [the study](desktop-scale.en.md) uses only the last eight. Widening the network here cannot directly test action memory beyond that window.

## How the model represents time

A fixed hold interval in [Stream Policy](../research/STREAM_POLICY.md) allowed a policy to pass by waiting extra frames. [Stream Clock](../research/STREAM_CLOCK.md) puts a duration in a Chinese request and varies frame intervals, target position and visibility. It observes 64 × 96 RGB with a visible cursor, the current message, `dt_ms`, the previous actual action and internal state. Outputs are a distribution over 96 cells and scores for `WAIT / MOVE / DOWN / UP / CANCEL`.

Requested duration and elapsed time use separate paths. The request path combines characters and decimal place values when a message arrives. It adds multiple numbers together, so unrelated identifiers remain ambiguous. The elapsed-time path lets the last action determine retention in each of eight channels.

```text
h[t] = sigmoid(g(action[t-1]) + b) * h[t-1] + exp(r) * dt_ms[t] / 128
```

The factor 128 normalizes time. In the [independent blind evaluation](../tools/stream_clock_blind_results.md), raw success was 80.30% with integration, 79.17% without accumulation and 87.41% without auxiliary losses. Evaluate recurrent state separately from the training objective. A guard changes actions and hence future frames, so guarded runs require separate trajectories.

## How Relay handles a revision

![Relay replay and concurrent timelines](relay.png)

Return to the Camera example. The [Relay scheduler](../openskydive/relay/runtime.py) maintains versioned requests, one language worker and a single input writer. The [visual stream](../openskydive/relay/streams.py) refreshes frames independently. One possible sequence in parallel mode follows.

| Event | Runtime behavior | Replay evidence |
| --- | --- | --- |
| Initial message | Planning emits parsed targets one at a time. The first can execute early | Request, `raw` and first usable prefix |
| Click Camera | The reader locates the icon and the writer dispatches the click | Version, pre-action frame sequence, send and page receipt order |
| Switch to Calendar | `submit` cancels the old request. Planning can begin while the new writer waits for the previous one to drain | Check for an old Mail dispatch and retain any Camera click already sent |
| Late old receipt | Completed comparison evidence can remain for audit with `interrupted` set. It cannot advance the new plan | Interruption flags on the action and its `checks` |
| Calendar opens | Verification requires a newer sequence captured after dispatch finished | `verdict`, `raw`, `capture_ms` and `vision_ms` |

Cancellation can prevent later dispatches. It cannot retract an issued click. Score preemption separately from completion of the replacement request.

### Why verify the effect?

The [reader](../openskydive/relay/model.py) locates launch buttons, foreground apps and status markers in 960 × 576 page screenshots. Background updates can change pixels even when an action fails.

- Six features from each of the before and after views plus a three-way action code feed an MLP. It returns accept, wait or retry. Wait reads fresh frames and raises an error if the verdict remains wait beyond 1.2 seconds.
- After an accepted save, the [receipt model](../openskydive/relay/receipt.py) compares the draft with the saved view. A mismatch probability ≥0.5 triggers a retry. If the draft was already wrong, the comparison has no reference text to detect it.
- Each `operate` call allows six attempts, at most two page turns and two additional retries. Retry semantics cover repeated focus changes and overwriting local notes only. They provide no such guarantees for payments, sending or deletion.

On [Relay's 28 fixed tasks](../research/RELAY.en.md), all 28 reached the intended final state and 23 passed strict trajectory checks. Parallel execution started actions sooner on 16 tasks and finished sooner on only nine. Judge the effect of concurrency against the outcome of interest.

## How Atlas connects language, icons and memory

![Atlas icon attention and replay](atlas.png)

Atlas lets you trace a single grounding decision. The [semantic module](../openskydive/atlas/semantic.py) freezes Qwen3.5-4B and restricts plans to a short code vocabulary. Hidden representations of a tool name from layers 12, 22 and 31 form a 7,680-dimensional vector projected to a 96-dimensional query. The visual teacher encodes a 640 × 384 image into a 12 × 20 grid of 2,560-dimensional features. [Training](../openskydive/atlas/train.py) fits teacher projections and queries for 470 steps, then trains a convolutional student for 1,400 steps with location cross-entropy and feature direction alignment. The train and development sets use 600 and 40 grid images. New layouts still contain known icons.

[Online vision](../openskydive/atlas/agent.py) batches four shifted grids. With shift `(dx, dy)`, row `r` and column `c` map to the original center `(32c + 16 − dx, 32r + 16 − dy)`. The normalized query–feature dot product is multiplied by 28 and competes with a learned null score initialized at 8. When a target is absent, the agent can look for a page arrow or pause if evidence is insufficient. CUDA Graph replay covers fixed-shape student encoding. Language planning, CPU selection and browser execution have separate timings.

The [memory module](../openskydive/atlas/model.py) retains the visual vector `v` of the last tool clicked. Turning a page preserves it. When asked to remember a favorite, the text gate produces `g`. Each alias has a vector `m` and evidence weight `w` initialized to zero.

```text
m ← (1 − g) m + g v
w ← (1 − g) w + g
```

Learned mode skips writes when `g < 0.05` and returns a normalized vector only when `w ≥ 0.5`. Returning home changes the most recent click while preserving the favorite. For always-write and first-write controls, see the [vision and memory ablations](../research/atlas_audit.json).

The [session](../openskydive/atlas/runtime.py) binds each proposal to a plan epoch. It rechecks the target before dispatch. A revision after dispatch marks `preempted_after_dispatch` and leaves the new plan intact. `--verify` permits a second observation when the first reveals no change. See the [Atlas fixes](../research/ATLAS_REVIEW.md) for these boundaries.

## When visual evidence expires

[Flow retrieval](../research/FLOW_RETRIEVAL.en.md) illustrates a failure case. In a synthetic scene reshuffled every frame, the matcher for seed 5191 picked correctly 192/192 times on the original frame. Simulated dispatch at the old location 20 ms later succeeded just 15/192 times. A plan version check cannot detect movement within the same plan. Initial localization, continued target presence at dispatch and attribution of the effect to that dispatch each need separate evidence.

[Sixteen Duplex browser controls](../research/DUPLEX_CAUSAL_HEADLESS_RESULT.md) exercised an isolated page, capture and dispatch. The reader, command output and judge were fixed substitutes. This tests event ordering and leaves real desktop model accuracy unmeasured.

## Reading a latency trace

- **One step.** Atlas `cycle` covers `wait + dispatch + execute` and optional `verify_ms`. Capture can overlap in the background, so adding the entire `capture` would double count time. Phase medians need not sum to the overall median.
- **A request.** [262 clicks in the original Atlas release](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_results.json) used precomputed plans. Median policy time was 1.20 ms and median cycle time 37.84 ms. [Fresh requests](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_fresh.json) had a separate planning median of 1.33 seconds. For revisions, measure from arrival to cessation of old dispatches, first correct action and final effect.
- **Frame freshness.** [Duplex streams](../openskydive/duplex/streams.py) distinguish the latest received image from the frame actually encoded. Check the source sequence, capture time and refresh generation when features are reused. Reject cached results after failure or shutdown. Full planning via `v3_complete` and priority vision are optional paths. See the [integration review](../research/DUPLEX.en.md) and [paired study](../research/PAIRED.en.md).
- **Device concurrency.** Overlap of host work does not establish concurrent GPU kernels. Consult the [device traces](../research/OVERLAP.en.md), [audit](../research/NSYS_OVERLAP.md) and [session handoffs](../research/SESSION_WAIT.en.md). Report missing and incomplete pairs separately.
- **OS effects.** System input and the transparent overlay in [OpenSkydiveNative](https://github.com/XueNianOfficial/OpenSkydiveNative/releases/tag/v0.3.2) require separate validation. When annotations are also visible to the model, retain before and after frames to distinguish AI drawing from the application's response to an action.
