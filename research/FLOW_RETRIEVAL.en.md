# Flow · How long does a retrieved location remain valid?

[简体中文](FLOW_RETRIEVAL.md) · [Precomputation](FLOW_PRECOMPUTE.en.md) · [Scenes](../openskydive/flow/retrieval_scene.py) · [Matcher](../openskydive/flow/retrieval_model.py) · [Confirmation](../openskydive/flow/retrieval_gate.py) · [Replay](../openskydive/flow/retrieval.py) · [Archive](flow/retrieval.json.gz)

**The learned matcher improved retrieval among similar icons, but locations expired under rapid rearrangement.** With an independent shuffle on every frame, seed 5191 identified all 192 targets in the source image. Simulated dispatch at that location 20 ms later hit only 15 targets. Two visual confirmations yielded 16 hits. The experimental policy stays off the default path.

## Restoring a query

The preceding experiment enumerated 16 possible visibility masks for four buttons. Here a bind, an interruption and a revision each supply an independently rendered query patch. The existing stack transitions save and restore the parent patch. Removing the stack leaves the last revision as the query. Patch boundaries and event types are given. Open-ended detection and event recognition remain untested.

A shared 61-parameter pixel MLP compares a query independently with each candidate. The features are the absolute sum and absolute difference of normalized intensities and the smaller within-row contrast. A 3→12→1 network pools evidence over 64 locations. This takes N comparisons for N candidates. Each seed trains for 2,000 steps of 192 equally balanced positive and negative pairs using binary cross-entropy, Adam at 0.015 and cosine decay. Negatives include four-bit edits, random icons and blanks. Training and evaluation use independent random streams. The distance baseline binarizes at 0.5 and scores Hamming distance d as max(0, 1−d/16).

Each episode allows one proposal. Ties favor the lowest position index. The first rule takes the first maximum ≥0.5. The margin rule also requires a lead of at least 0.2 over the runner-up. Position confirmation requires consecutive qualifying observations at the same slot. Icon confirmation allows a new slot if the two selected binarized patches differ in at most eight bits. Consecutive deliveries can skip source frames.

## Inputs and timing

Each condition has 64 episodes at each width of 4, 16 and 64 objects. Aligned 8×8 binary glyphs undergo gain, brightness changes, noise and occasional two-row occlusion. The target may initially be absent or temporarily replaced by another glyph. Source frames 7 and 8 guarantee visibility. Eleven images can be observed, or five sampled without replacement for drops. Frame 12 is reserved for scoring. Ordinary conditions reuse cue patterns and histories. Shuffle independently permutes each frame. The near distractor differs from the parent by four bits.

Source frames are 16 ms apart. We assume 12 ms delivery, no extra search delay and 8 ms dispatch lag. A successful dispatch requires the same target at the selected position in the **next source frame**, even if that frame was dropped. The 30 ms deadline starts at first actual target availability. Only the scorer reads the target and object IDs after choices are frozen. These are simulated dispatches on pre-segmented glyphs. They do not measure inference runtime, OS input or task completion.

## Results and counterexamples

Each cell gives proposals, source hits and dispatch hits out of 192 episodes at seed 5191.

|Rule|Static|Shuffle|Drops|Near distractor|Twins|
|---|---:|---:|---:|---:|---:|
|Distance, first|170/170/146|169/169/12|167/167/147|171/55/47|170/85/73|
|Learned, flat, first|192/0/0|192/0/9|192/0/0|192/0/0|192/0/0|
|Learned, first|192/192/160|192/192/15|192/192/155|192/185/153|192/96/81|
|Margin|192/192/160|192/192/15|192/192/155|192/185/152|14/7/5|
|Position confirmation|192/192/150|73/73/11|181/181/157|192/188/150|0/0/0|
|Icon confirmation|190/190/153|189/189/16|162/162/141|190/186/152|0/0/0|

- Across seeds 5191, 5192 and 5193 the learned first rule got 185, 188 and 178 source hits on near distractors, with 153, 155 and 148 dispatch hits. Shuffled dispatch hits were 15, 15 and 14. Static dispatch hits were 160, 159 and 159, including 159, 159 and 158 within 30 ms.
- On shuffled inputs at seed 5191 the first rule dispatched to 144 wrong objects and 33 absent targets. The three widths had 9, 6 and 0 successes each out of 64. All nine flat successes were accidental hits following an incorrect source choice. Icon confirmation retained source coverage but could not predict the next independent permutation.
- With drops, position confirmation increased dispatch hits from 155 to 157, reduced dispatches to absent targets from 37 to 24 and abstained 11 times. Deadline hits fell from 84 to zero. Of 162 icon-confirmed proposals, 87 crossed at least one missing source frame.
- The twins condition has 96 pairs. All visible inputs are identical within each pair and the hidden identity switches. A deterministic policy can get at most one hit per pair. First choice reached this 96-hit ceiling at the source with 81 correct, 81 wrong and 30 absent at dispatch. Both confirmation rules abstained entirely. Disambiguation needs additional evidence.
- Independent per-frame matching and decision code agreed on all 1,920 choices for first and icon confirmation at seed 5191. A separate check found no overlap between that seed's training glyphs and the test glyphs. Next, test trackable motion and compare late localization with rejection of stale actions.

## Reproduction

The archive includes a scene digest covering observations and labels, per-episode choices and metrics. Each choice gives the zero-based delivery and slot, or a pair of −1s for abstention. The first command reconstructs the scenes and scores recorded choices. The second also retrains on one CPU thread and verifies the choices. No external data, display or GPU is required.

```sh
python -B -m openskydive.flow.retrieval --verify research/flow/retrieval.json.gz
python -B -m openskydive.flow.retrieval --verify research/flow/retrieval.json.gz --refit
python -B -m pytest -q tests/test_retrieval.py tests/test_retrieval_gate.py tests/test_retrieval_model.py
```
