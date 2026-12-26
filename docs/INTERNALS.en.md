# Atlas Internals

[简体中文](./INTERNALS.md) | English · [Project Home](../README.en.md) · [Reproduce](./REPRODUCE.en.md) · [Results & Failures](../research/ATLAS.en.md) · [Source Code](../openskydive/atlas/)

Suppose a user says `“先去主页，再打开常用项”` (*"Go to home first, then open favorite"*). Three questions follow: which page is Home on, what does "favorite" refer to, and are the old coordinates still valid after clicking Home? Atlas splits these across three modules: the language model decides only the target sequence, visual memory supplies the referenced object, and the visual grounding network recomputes coordinates before every click.

For concurrent perception, planning and action verification, see [Relay internals](../research/RELAY.en.md).

## Changes since the offline replay

The numbered sections describe the original `stage-13` implementation. The current branch changes four parts of that design.

- **Planning.** The [decoder](../openskydive/atlas/semantic.py) checks for cancellation between tokens. New requests invalidate the old plan during inference. Another worker waits for the previous GPU call to return before reusing its buffers.
- **Grounding.** The absent-target score starts at 8, learns during teacher training and stays fixed during student training. The recorded value is 8.3555. Training includes brightness, noise and small translation jitter. See the [paired comparison](../research/ATLAS.en.md).
- **Memory.** A two-layer MLP with LayerNorm, GELU and dropout replaces the linear gate. Training takes 400 steps on 48 phrases with five prefixes each. A gate below 0.05 skips the write. A leading `@` forces memory mode. The CLI also recognizes a limited set of memory phrases and separates references to prior clicks from new click requests.
- **Execution.** The session serializes proposals and protects dispatched clicks. A late click is logged but cannot advance a replacement plan. With `--verify`, a missing visual response triggers a second observation. After two unchanged frames the agent pauses. The cycle includes verification time in `verify_ms`.

## Original release design

## 1. Module Pipeline for a Single Request

```mermaid
flowchart TD
    U["Chinese Request"] --> L["Local Qwen Generates Tool Sequence"]
    L --> P["Parse and Install Versioned Plan"]
    P --> Q["Read Queue Head"]
    Q -->|"Known Tool Name"| A["96-D Query Vector"]
    Q -->|"Favorite (常用)"| M["Read Visual Memory"]
    M --> A
    F["Async Capture Latest Valid Frame"] --> V["4-Offset Grid Conv Encoder"]
    V --> H["Full-Screen Similarity Map"]
    A --> H
    H --> D{"Sufficient Target Evidence?"}
    D -->|"Yes"| C["Candidate Click"]
    D -->|"No"| N["Find Page Arrow or Request Review"]
    N -->|"Located"| C
    N -->|"Still Unknown"| S["Pause"]
    C --> B{"Plan Version Still Valid?"}
    B -->|"No"| X["Discard Candidate"]
    B -->|"Yes"| E["Dispatch Page Event & Redraw"]
    E -->|"Steps Remaining"| F
    E -->|"Tool Click"| T["Store Clicked Patch Feature"]
    T --> W["Update Memory via Learned Write Gate"]
    W --> M
```

Performance numbers span three distinct timescales: language generation runs once per request, pixel grounding runs once per click, and memory persists across actions. The browser handles capture and event dispatch, while an independent evaluator owns hit regions. The policy receives only RGB frames, user utterances, and its own history—never DOM nodes, hit boxes, or ground-truth answers. The renderer provides coordinate supervision during training and scoring during evaluation.

## 2. Turning Chinese Intent into Query Vectors

[semantic.py](../openskydive/atlas/semantic.py) uses a frozen local `Qwen3.5-4B` checkpoint for three functions: `generate`, `text`, and `images`. Weights are loaded in BF16 locally; no backbone layer is modified or trained.

- **Plan generation (`generate`).** Uses the chat template with thinking disabled and greedy decoding up to 32 new tokens. The system prompt instructs the model to preserve the last confirmed intent, ordering, and explicit repetitions. For example, *"Go to home first, then open favorite"* produces `主页|常用`, parsed into `BX`. The parser accepts only the 12 tool names in [the vocabulary](../openskydive/atlas/__init__.py) plus `常用` (*favorite*), up to 8 steps, with `-` denoting stop; any out-of-vocabulary output raises an exception. Parsing guarantees syntactic executability, not semantic correctness, and generated text is never executed as code.
- **Query construction (`text`).** Tool descriptions and memory instructions each receive their own fixed prefix and a trailing `。意图` suffix. The last token's hidden states at `hidden_states` indices 12, 22, and 31 are concatenated into a 7,680-D vector. The 12 tool rows form matrix $E$: column means are subtracted, followed by per-row LayerNorm, linear projection to 96 dimensions, and L2 normalization. One learnable page-turn query is appended to form a $13 \times 96$ query matrix. Tool queries are computed once at initialization and reused; see [`Pointer.queries`](../openskydive/atlas/model.py).
- **Worked example.** For plan `BX`, step 1 takes the language query for Home (`B`). If Home is not on the current page, clicking the page arrow does not consume `B`. Only after Home is clicked does the queue advance to `X`, which queries visual memory and re-grounds the recalled item on the newly rendered screen.

## 3. From Visual Teacher to Real-Time Student

[Training screens](../openskydive/atlas/screens.py) are 640 × 384 pixels. Each page displays 6 of the 12 icons plus a page-turn arrow. Training uses the grid layout (600 training screens, 40 dev screens); app list, shortcut bar, and orbit menu test unseen layout generalization. All 12 icon semantics appear during training.

| Path | Input & Transform | Output per Screen |
|---|---|---|
| Frozen Qwen vision encoder | Full image through image processor and vision encoder (merged patch tokens) | 12 × 20 × 2,560 |
| Teacher projection head | LayerNorm → Linear (192-D) → GELU → Linear (96-D) → L2 normalize | 240 × 96 |
| Student network | RGB scaled by `/ 127.5 - 1`, five stride-2 conv stages (channels 24, 32, 48, 80, 96) | 240 × 96 |

The student uses BatchNorm and SiLU, adds one stride-1 convolution in each of the last four stages, and ends with a 1 × 1 projection and L2 normalization (total stride 32). Every spatial patch yields a vector comparable with any query, avoiding fixed per-tool screen regions.

### Training Signal

Let $q_i$ be a unit query vector and $k_j$ be the unit visual vector at patch $j$. Each tool computes 240 spatial scores plus a fixed "not visible on this page" score:

$$
s_{ij} = 28\,q_i^T k_j, \qquad s_{i,240} = 8
$$

When visible, center $(x, y)$ receives target label $20\lfloor y/32\rfloor + \lfloor x/32\rfloor$; when absent, the label is 240. This trains explicit absence detection instead of forcing a guess on every page. The constant 8 is a hand-set score margin, not a calibrated probability.

1. [features.py](../openskydive/atlas/features.py) extracts features in batches of 8, caching RGB frames, half-precision teacher features, and ground-truth centers.
2. [train.py](../openskydive/atlas/train.py) optimizes the query and teacher projections with spatial cross-entropy for 470 steps, then freezes them and trains only the student for 1,400 steps. Both stages use AdamW, batch size 24, initial learning rate 0.0025, and cosine annealing.
3. The student loss combines spatial cross-entropy with per-patch directional distillation ($T$ and $S$ are normalized teacher and student features, averaged over batch and all 240 patches):

$$
L_{\text{student}} = L_{\text{CE}} + 0.3\,\mathrm{mean}_{b,j}(1 - T_{bj}^T S_{bj})
$$

Cross-entropy supervises the target location while the distillation term constrains background and non-target patches as well. Existing ablations do not remove the distillation term independently, so its isolated contribution cannot be inferred from the teacher–student accuracy difference alone.

## 4. Full-Screen Grounding, Page Turns, and Refusal

[`Eye.encode` and `Agent.propose`](../openskydive/atlas/agent.py) address patch-grid boundary sensitivity when an icon center straddles adjacent 32-pixel cells. The frame is edge-replicated by 16 pixels on the right and bottom, and four shifted crops are encoded in one batch with offsets $(d_x, d_y) \in \{(0, 0), (-16, -16), (0, -16), (-16, 0)\}$. Because input shape is fixed, the encoder warms up 4 times and captures a CUDA Graph. Each frame copies pixels into the same input buffer, replays the graph, and returns $4 \times 240 \times 96$ visual features. Plan generation, CPU point selection, and browser dispatch all run outside the graph.

For each query, the agent takes the maximum score in each of the four views and averages them. If that mean falls below 8, or if another query scores at least 0.1 higher than the target at the global peak patch, the agent switches to finding the page-turn arrow; if arrow evidence also falls below 8, it pauses. The final click point takes the global argmax of the chosen heatmap and inverts that view's offset:

$$
x = 32c + 16 - d_x, \qquad y = 32r + 16 - d_y
$$

For example, 0-indexed row 3, column 7 under offset $(-16, 0)$ maps to $(256, 112)$. Out-of-bounds candidates are rejected. The lightweight path allows at most one page turn per target. In interactive mode, unresolved targets can trigger a Qwen visual review, which allows one additional return page turn; both attempts can still fail.

In the [ablation audit](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_audit.json) over 144 freshly rendered screens × 12 tools (1,728 queries), single-grid student erred 19 times, four-grid student erred 2 times, and the teacher erred 7 times. Permuting the language–query mapping drops accuracy to 402/1,728. Because selecting the arrow counts as correct when a tool is absent, that score includes cases that do not require fine tool discrimination. These static screens use raw rendered RGB without browser JPEG compression.

## 5. Why "Favorite" Still Points to Mail After Opening Home

[`Archive`](../openskydive/atlas/model.py) tracks a visual vector $m$ and cumulative evidence $w$ per alias, both initialized to zero. Normal tool clicks refresh the most recent tool feature $v$; page turns leave $v$ untouched. Callers prefix memory commands with `@`, and a learned update gate predicts how much to overwrite.

The update gate subtracts the training mean from the utterance embedding, applies L2 normalization, a linear layer, and sigmoid to output $g$. It is trained for 300 steps with binary cross-entropy on 96 strings (12 positive and 12 negative statements × 4 prefixes). Memory updates recursively:

$$
m_t = (1 - g_t)m_{t-1} + g_t v_t, \qquad w_t = (1 - g_t)w_{t-1} + g_t
$$

Reading requires $w_t \geq 0.5$. The stored vector $m_t$ is L2-normalized to $u$, scored against the 12 tool language queries $Q$ (excluding the arrow), combined via softmax weights, and re-normalized into a screen search query:

$$
q_{\text{recall}} = \mathrm{normalize}\!\left(Q^T\,\mathrm{softmax}(28\,Qu)\right)
$$

In the `orbit-memory` replay, the write gate outputs ~0.995 for camera, ~0.999 for mail, and ~0.003 when asked to keep the previous favorite after opening home. Under the recurrence above, mail remains dominant and is located again after icon reshuffling.

> [!NOTE]
> Small weights accumulate under this recurrence: repeatedly writing an unrelated object at weight 0.003 halves the original vector's weight after roughly 231 updates (analytical corollary). On 10 unseen test phrasings, 2 replacement requests were misclassified as keep. The 1,440 evaluation combinations reuse those same 10 utterances and do not constitute 1,440 independent language samples. The interactive CLI currently exposes one default alias.

## 6. Capture, Interruption, and Action Commit

The [capture producer](../openskydive/studio/capture.py) continuously refreshes the latest frame on a background thread, and the [environment](../openskydive/atlas/environment.py) records a timestamp boundary after each redraw. Only frames whose capture **start time** is strictly after that boundary qualify for the next decision; checking capture completion time alone would admit stale frames that straddled the click.

[`Session.one`](../openskydive/atlas/runtime.py) offloads proposal computation to a worker thread, tagging every proposal with the current plan epoch. Calling `interrupt()` increments the epoch and clears the pending queue, invalidating late plan installs and stale proposals. Both epoch and queue head are re-checked before dispatching a click, and the plan advances only after the click returns (each `finish()` call is capped at 18 steps). The browser evaluates hits independently using a 30-pixel radius; the model does not read that verdict back to fix its own state.

Three override trials inject a new plan after a proposal is computed and right before the click is issued, verifying cancellation at that boundary. Already-issued clicks cannot be recalled. The CLI currently reads input turn by turn, and the model does not yet learn to verify action success from application receipts. Supporting multiple concurrent writers would also require mutual exclusion across dispatch and commit.

## 7. Reading a Replay Frame

| Field | How to Inspect It |
|---|---|
| `prompt`, `raw`, `remaining` | Compare user input, raw Qwen output, and remaining queue to rule out planning errors first |
| `memory_logits`, `visual_logits` | Similarity of recalled memory to tool names, and response of the clicked patch to all tools + arrow |
| `attention`, `nav_logits`, `view`, `point` | Inspect per-view target heatmaps, arrow heatmaps on page turns, and final click coordinates |
| `stages`, `ms` | Sum of `query`, `vision`, and `attention` equals policy latency `ms` (including trace construction) |
| `wait`, `dispatch`, `execute` | Valid-frame wait, worker scheduling + inference, and click + redraw; their sum is full cycle `cycle` |
| `capture`, `seq`, `teacher` | Per-frame capture duration, frame sequence ID, and whether Qwen review ran; capture overlaps other work and is not double-counted into `cycle` |

The [regression results](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_results.json) use pre-generated plans: across 262 committed clicks, policy P50 is 1.20 ms and full cycle P50 is 37.84 ms. Stage percentiles cannot be summed directly, and refused lookups do not commit clicks and are excluded from click latency distributions. The [live unseen-instruction log](https://github.com/XueNianOfficial/OpenSkydive/blob/stage-13/research/atlas_fresh.json) times language generation separately (planning P50: 1.33 s). Measuring "how fast the system stops after a correction arrives" requires separate timing anchored at new-input arrival.

## 8. Relationship to Earlier Recurrent Architectures

[Stage 11 (Continuum)](../research/CONTINUUM.en.md) explored dynamic cross-window object memory. [Stage 12 (Studio)](../openskydive/studio/policy.py) projects instructions, prior actions, key state, and object features into 96 dimensions: pure GRU updates a hidden state; the recurrent Transformer invokes a shared-weight [attention block](../openskydive/continuum/policy.py) twice per step with separate KV caches; the hybrid runs GRU followed by two attention passes, outputting 14 action logits and a 2-D binding prediction.

In [Studio's three-way comparison](../research/STUDIO.en.md), all three cores completed 48/48 base tasks with decision P50s of 4.58 ms, 5.70 ms, and 5.73 ms. Base tasks did not separate success rates; delayed recall and same-name overwrites exposed differences, though unequal parameter counts prevent attributing all differences solely to temporal structure.

Atlas keeps asynchronous capture but switches the click path to an explicit target queue plus recursive visual memory rather than chaining those three temporal cores, focusing specifically on language-to-icon grounding and memory rewriting. Key-by-key typing, dragging, and canvas tasks remain in Studio. Cross-stage comparisons require aligning resolution, action space, language overhead, and success criteria first.
