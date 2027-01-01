# Two videos end on the same screen. Where should the pointer go?

[中文](FOLLOW_DESIGN.md) · [Swapping two thumbnails](REFER_VISION.en.md) · [Real backgrounds](REFER_TRANSFER.en.md) · [When a request changes](SPEECH_ACTION_DESIGN.en.md)

1 January 2027. Research direction chosen after the frozen locator transfer study and before the formal Refer results. This document states the hypothesis and its limits. The specific models, materials, clocks and splits will be locked separately before generating formal cases.

## Make continuous observation necessary

Place several identical cards in a window. One flashes briefly, followed by another. A sorting animation moves them along different paths until the cards form the same row again. After the cues fade, ask where the first highlighted card went. In a second video it traveled along another path. The initial image, both highlight frames, the final screen and the request can all be byte-identical across the pair. Only the intervening motion tells the answers apart.

**Such pairs give a direct test of the value of video.** A deterministic model which sees only those stills must give the same answer in both cases. For two disjoint valid regions it can score at most 50% per item and zero on both-correct pairs. For independent random guesses without pair information, only the first bound holds in expectation. Verify the visible inputs, timing, prior actions and disjoint valid regions for every pair. Discard the bound if any other visible cue identifies the branch.

Start from pixels. Remove the two proposed boxes that Refer received, any manually chosen crop, and the current target region. Keep elapsed time. The model may see annotation pixels as a distinct historical channel. Highlighting by the application and markings made by the assistant have different origins. Only the underlying document establishes completion. First measure a target center or absence. Then send the same choices through an input queue. Waiting or asking can be appropriate without earning credit for placing an item.

## What to train

Static matching can retrieve a thumbnail that retains its appearance. For identical objects and redraws, spatial relationships over time may help more. The proposed model takes one frame at a time, carrying state forward before it knows which question will be asked.

1. **Detect changes across the full screen.** A shared small visual encoder produces a dense feature map and predicts actionable objects, brief cues and background. Rendered centers, displacements and visibility may supervise training. At inference it receives the permitted images and elapsed time. Exclude object counts, positions, script progress, track IDs and ground-truth masks.
2. **Move evidence with the scene.** Predict a distribution from each previous candidate location to a local neighborhood in the new frame. Some mass may leave the visible scene. Update the evidence associated with each observed cue using the same distribution. Preserve alternatives when several candidates look alike. Track source, observation time, visibility and uncertainty. The average of several plausible points may be an invalid click.
3. **Select a memory when the question arrives.** The first or second cue selects which evidence to read. Keep rapidly evolving visual state separate from slower intent changes. A revised question need not clear reusable imagery. Distinguish window changes, disappearance, insufficient history and expired questions. Check already issued inputs before waiting, moving or releasing.
4. **Compare simpler methods directly.** Include cue frames plus the final image, the same detector with nearest-location or velocity association, and a conventional convolutional GRU using the same visual inputs. Remove the learned association, shuffle intervening frames, and change the question with the final frame fixed. Report actual parameters, bytes per stream, working memory, latency and errors. Keep simple association if it is just as reliable.

Let m(k,i) denote the weight of cue k at location i in the previous frame. If P(i,j) is the probability of moving to j, the old evidence at j is the sum of m(k,i) × P(i,j) over i. Add an event only when a distinct new cue is observed. Preserve mass assigned to an unknown state so repeated normalization cannot turn disappearance into confidence. This is a proposed inductive bias. Fast motion could also compound errors in a local association step.

## How to show that the retained evidence matters

| Intervention | What stays fixed | Expected result |
| --- | --- | --- |
| Change the route through the middle of the video | Both cues, the final screen and the question | The tracked object ends up somewhere else |
| Ask about the other flash after the same video | All state at the time of the question | Read the other event without replaying the video |
| Move only an unmentioned distractor | Target and request | The answer remains unchanged |
| Remove the only frames that reveal identity | All remaining visible inputs across paths | Decline a guess and report the lost coverage |
| Cover the image with an old assistant annotation | Underlying document | The overlay cannot supply an actual target or prove completion |

Group the primary comparison by complete base scene. Require both paths and both queries to succeed, including a timely action on the correct object. Report partial success, appropriate abstention and permanent inaction separately. Compare paired performance against the strong motion association baseline under the same observation budget. Keep incorrect actions on unobservable paths separate from completion where evidence exists. A gain confined to training styles cannot support a changed recommendation.

Also test isolated browser cases rendered independently of the training implementation. Score received inputs and resulting document state. Record wall-clock capture, processing, oldest evidence age, frame drops, queue delay, the last obsolete action and application receipts. The page and pointer operate only inside an isolated session. Keep offline frame inference, simulated queue delay and actual page response separate. The 30 ms target is for local control only.

## Research context

- [Clicking the Past](https://arxiv.org/abs/2612.33907) explores how history helps identify an object while pulling clicks toward its old position. Here, knowing an object's name and seeing the current screen can still be insufficient to recover identity.
- [DynamicGUIBench](https://arxiv.org/abs/2604.25380) studies important interface changes between actions. We make the ability of static frames to distinguish answers directly checkable for each pair.
- [Space-Time Correspondence as a Contrastive Random Walk](https://arxiv.org/abs/2006.14613) motivates propagating correspondences across adjacent frames. [A comparison of video label propagation](https://arxiv.org/abs/2203.05553) motivates matching the sampling and propagation conditions of controls. Our additional question is whether the controller can abstain when evidence is lost.
- [TAPIR](https://arxiv.org/abs/2306.08637) and [CoTracker](https://arxiv.org/abs/2307.07635) inform point matching, temporal refinement and joint tracking. Our focus is on what a streaming controller should keep before knowing which object the user will ask about, and whether the evidence changes an actual action.

These works motivate controls. We claim no invention of point tracking or video label propagation and infer no private Skydive implementation from them.
