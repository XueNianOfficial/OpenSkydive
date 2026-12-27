# Relay · Does the text in the input field prove that the note was saved correctly?

[简体中文](RECEIPT_VISIBILITY.md) · English · [Paired test design](RECEIPT_PAIRS.en.md) · [Relay](RELAY.en.md) · [Memory receipts](RECALL_RECEIPTS.en.md) · [Online tasks](ONLINE_RECALL.en.md)

**Source review only. No experiment was run.** On Relay’s `corrupt` path the page can receive the full text and retain it in the input field after saving, while the simulator stores a string with the last character missing. Checking the field again cannot rule out this error. A trailing space also raises a testable question: if removing it leaves the captured pixels unchanged, even the request, draft image and saved image together cannot establish whether this write was intact. This review involved no font rendering, capture, model calls or changes to commit criteria.

## From request to storage

Use [this source revision](https://github.com/XueNianOfficial/OpenSkydive/tree/ce197dff8ea88ad3e44df22b012e8bb97bc22099). Hold the layout, window, initial state and `tick` fixed. Start with an empty queue and exclude busy states, delays, revisions and retries. Assume both validity checks pass for a single save, the field receives the exact inserted text, and Enter delivers that string as the sole event consumed. The last two assumptions need confirmation from page evidence in any future experiment.

1. [`instruction`](../openskydive/relay/streams.py#L13-L23) preserves the literal in the final `记录「…」` clause. It accepts 1–16 Python characters, excluding `「」`, carriage returns and newlines. `strip()` cleans the command and preserves spaces inside the quotes. The [scheduler](../openskydive/relay/runtime.py#L111-L140) sends only the command to the language planner. The [paired audit](../openskydive/paired/audit.py#L190-L197) checks that the dispatched value equals the parsed literal.
2. [`Desktop.dispatch`](../openskydive/relay/environment.py#L63-L110) draws `field.value` as a `ready` draft, waits for the preview and presses Enter. The page queues the field value. After Python retrieves the event, `corrupt` sets `truncated=True` and applies `event = event[:-1]` to a local variable. This branch leaves the page input field untouched.
3. [`Desktop.apply`](../openskydive/relay/environment.py#L131-L144) writes the resulting value into `notes`, appends it to `saves`, draws `saved` and records `applied`. Both paths advance `tick` once. Storage here lasts only for the virtual workstation session.
4. The [renderer](../openskydive/relay/desk.py#L127-L147) draws `scene.note[:16]` at fixed coordinates with one color for nonempty notes. The maximum literal length is 16, so a difference at character 17 would fall outside this instruction interface. The examples below use only 8 or 9 characters. The [font loader](../openskydive/atlas/screens.py#L17-L21) specifies the font.

## Five conditions

Let `P = "项目进度07完成"`, `S = P + "\u0020"`, and `V = P + "7"`. Here `\u0020` denotes a single ordinary space. `+` is a fault-free save and `−` uses the existing `corrupt` fault. Judge only whether this write has the exact requested window and string, including spaces. Every row has `applied` and `saved`.

| Row | Request, draft, Enter value and field after saving | Stored value | Intact |
|---|---|---|---|
| P+ | P | P | Yes |
| S+ | S | S | Yes |
| S− | S | P | No |
| V+ | V | V | Yes |
| V− | V | P | No |

**Established by source.** `S+` and `S−` have the same request and field value but different stored values. The same holds for `V+` and `V−`. `P+`, `S−` and `V−` have identical stored values and final `Scene` objects, yet their integrity labels differ. Even an exact readback needs a link to the corresponding request. `truncated`, the actual write list and `notes` are scoring evidence unavailable to the policy.

**Requires measurement.** Suppose P and S have identical glyph rasters under the same screen conditions, V differs, and browser capture preserves those groups at both the draft and saved positions. Then `S+` and `S−` have matching RGB at each position. Compare draft against draft and saved against saved across the two paths. Within either path the status badge and activity bar still change. Font layout, actual browser presentation and encoding each need verification. Equality of `Scene` alone cannot guarantee equality of sampled browser frames.

## How many rows could a rule classify?

These are conditional counts with equal weight on the five rows. Group rows by the available information. A deterministic rule must answer identically within each group. “Maximum correct” sums the majority label count per group; “unambiguous” counts only rows in groups with a single label. Rows 4–6 use the pixel assumption above. Row IDs, timing, faults and event ground truth are excluded unless explicitly listed.

| Available information | Indistinguishable groups with multiple rows | Maximum correct | Unambiguous |
|---|---|---:|---:|
| Saved status and `applied` alone | All | 3/5 | 0/5 |
| Request and field echo | S+, S−; V+, V− | 3/5 | 1/5 |
| Actual stored value alone | P+, S−, V− | 4/5 | 2/5 |
| Saved image alone | P+, S+, S−, V− | 3/5 | 1/5 |
| Draft and saved images | P+, S+, S− | 4/5 | 2/5 |
| Request, draft and saved images | S+, S− | 4/5 | 3/5 |
| Request and actual stored value bound to this write | None | 5/5 | 5/5 |

On just `S+` and `S−`, if both corresponding images match, a deterministic rule using the image pair and request can classify at most 1/2 correctly. Accepting both misses a truncation. Rejecting both blocks an intact save. Abstaining leaves both undecided. These counts cannot estimate natural error rates.

## Implications for models, memory and verification

- [Effect supervision](../openskydive/relay/train.py#L27-L48) checks the goal and post-state. [Receipt](../openskydive/relay/receipt.py#L16-L53) takes two downsampled grayscale images of the draft and saved views and computes their absolute difference internally. Its [training strings](../openskydive/relay/receipt.py#L56-L87) have length 3–14 and exclude ordinary spaces. The [runtime](../openskydive/relay/runtime.py#L214-L230) compares content only after Effect accepts a save under learned verification. A `mismatch ≥ 0.5` changes the verdict to retry. Identical inputs cannot give two different deterministic decisions. Actual scores and the direction of the decision remain unknown.
- [Online saves](../openskydive/online/actor.py#L340-L457) and [VerifiedMemory](../openskydive/recall/verified.py#L318-L424) also check version, action, source, valid publication, actual consumption and comparison evidence. [Candidate publication](../openskydive/recall/verified.py#L495-L561) further requires the visual gate, duplicate suppression and revalidation before commit. Timing or other checks can independently block a write. Existing [online inputs](../openskydive/online/run.py#L74-L83) use fixed text. [Online scoring](../openskydive/online/audit.py#L859-L873) checks the actual write and excludes superseded jobs. This analysis observed no memory commits and did not rescore earlier trials.
- Any future authorized test on an isolated page should first bind the entire input, the actual Enter event, event prefixes and write increments. Then compare rendered images, JPEG, decoded RGB, Receipt grayscale inputs, raw outputs and verdicts. Separate literal mismatches, unknown evidence, visual acceptance, memory commit and [final and strict outcomes](../openskydive/relay/evaluate.py#L169-L195) after retries. Retain cases without a pixel collision. No new experiment was reserved or launched here.
