# Should the agent move before the next sentence arrives?

[中文](TEMPO_DESIGN.md) · [Previous results](REVISION_MEMORY.en.md) · [Research agenda](STREAMING_RESEARCH_AGENDA.en.md)

Decision protocol for Tempo, 31 December 2026, based on `db058a4`. Written before full training and evaluation on the new sets. The training, data and execution protocols are separate. This study leaves both the default controller and the native desktop unchanged.

## Two ideas that could fail

Suppose the pointer holds a copy and is headed for the first card that flashed. The user might say “switch to the second one” or simply ask “are you sure it was the second one?” The first correction can come too late to turn around. The second sentence, even if understood immediately, gives no permission to release. Delaying the first movement recovered some known failures in an exploratory run and also gave misunderstandings more time to turn into actions. [Earlier observation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8184783636)

* **Reversibility.** Train a small model to estimate how sending a movement now or waiting one tick affects ordinary completion and potential future revisions. Changes visible over the past six rounds may tell the model when to avoid going too far. That same cue can mislead it when the interface changes. A table with the same information might suffice.
* **Understanding.** A fast Chinese classifier reads the new message independently. Only proceed if it and the frozen Qwen3.5-4B agree on a specific instruction. This may block sound requests as well as errors. Waiting longer alone is weak evidence of better comprehension.

Work on asynchronous robot control informed the treatment of actions already committed. Here the decision concerns a single discrete command. [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339)
Research on help-seeking and mobile interaction also motivates scoring the need for clarification separately from physical outcomes. We use our own tasks and scoring and make no conformal guarantees. [KnowNo](https://arxiv.org/abs/2307.01928) · [AmbiBench](https://arxiv.org/abs/2602.11750)

## Evidence available to a policy

* Reuse the frozen two-frame visual memory, event onset estimates and motor controller. The simulator prepares 24 frames. Scoring begins with a copy held and lasts 16 ticks of 50 ms. Only on ticks 0–4 before receipt may the new component replace a proposed left or right movement with a wait. Feed back what was actually sent. Commands in flight take effect in order, including releases and cancellations.
* A complete Chinese sentence arrives at once. Stop issuing new actions pending interpretation. Either retain the original category or defer for clarification with the button held. Deferral and an explicit request to keep holding can look alike physically. Strict scoring distinguishes them. No second user turn is part of the main comparison.
* Future swaps, the next sentence, true intention, queue and probability stratum are hidden. Offline branches may supply training labels. Each evaluation trajectory reads its own subsequent frames. There are 240 training, 32 development and 144 evaluation scenes. Scenes can share geometry. Earlier models have seen this simulator. This evaluation does not cover new applications.
* Cross opposite flash orders, two timelines that differ only in timing and swap versus no swap for eight variants. Each is evaluated with low, middle and high background rates represented by six pairs of prior frames. The main analysis assigns the current swap weights 1/6, 1/2 and 5/6 respectively. Repeat with all three weights at 1/2 or the order reversed, retaining the observations and decisions. This measures dependence on a statistical relationship without online retraining.
* Fix training, seeds and primary comparisons before using development cases to find errors. Lock code and weights before evaluation. Someone independent of training authors the held-out texts. Shared-machine isolation relies on procedure and file digests. Preserve the original record, identify affected comparisons and recheck any scoring errors or information leaks. Label analyses added after inspection.

## A · Correct intentions supplied to the motor

Within each scene, assign equal mass to ordinary tasks and revisions. S is ordinary success, D the tick of physical completion, set to 16 on failure. R is success on revision, accounting for the new request, final state and deadline. Each scene gets one category. First, second, hold and cancel have 16 scenes each, selection by time one second before receipt has 32 and ambiguous inputs have 48. Cross receipts on ticks 1, 3, 5 and 7 with response delays of 2, 4 and 6 ticks. Retain failures where a terminal command was committed before receipt.

**Primary utility is U = (S − D/16 + R) / 2.** Apart from swap weights, average equally over scenes, histories, directions, clocks and applicable message conditions. This expresses a particular cost preference. Also report ordinary success, completion time including failures, clear revisions, erroneous drops or cancellations, movement during hold and success on both clocks. The aggregate should not obscure harm.

The nine policies have 31,104 ordinary and 373,248 revision trajectories. Seed 95131 is primary. Pair learned pacing with a three-tick delay, the same-information table and a separately trained model without history. Fixed delays of 0, 1, 2 and 4 ticks and a visual rule give speed and success references. Any best baseline selected on evaluation data is descriptive.

**Retention criterion.** Under positive association, both lower interval endpoints for the utility difference against the three-tick delay and the table must exceed zero. Ordinary and clear revision success point estimates must also reach both baselines. Attributing a benefit to history requires positive interval evidence against the no-history model. Report costs under independent and reversed associations as limitations on robustness. Never use net utility to dismiss new erroneous releases or cancellations.

## B · Same message, different reasons to defer

Pair 144 new Chinese sentences with the 144 scenes, 96 clear and 48 ambiguous. Submit each once to the local frozen language model, recording candidate output, latency and the tick of adoption. The foreground uses two movement policies (three ticks or learned) crossed with two language decisions (original or agreement) and eight physical variants, totalling 4,608 trajectories. Replay measured adoption delays across four receipts, three backgrounds, eight variants, two movement policies and six language strategies for 165,888 trajectories. Foreground results must match their corresponding replays individually. These replays do not create independent inferences.

The primary contrast uses learned pacing and compares agreement with the original answer. Also retain candidate confidence, lexical screening, clarity alone and universal deferral. **Keep two denominators.** For ambiguous sentences count actual releases or cancellations. For clear sentences require both understanding and timely execution. Report per-message coverage, wrong actions on clear messages, useful and harmful blocks and failures with correct semantics but insufficient time. Reject direct substitution if the upper paired interval endpoint for the change in ambiguous errors is at least zero or if clear strict completion drops by more than two percentage points. This tolerance screens candidates only within this experiment.

## Acceptance

Keep all variants of a scene or sentence paired. Resample with replacement 10,000 times with seed 31122026, taking the 2.5th and 97.5th percentiles. Subgroups resample their own units. These intervals describe sample variation without joint guarantees across comparisons. Replaying one response cannot measure run-to-run variability. Report machine time and simulated completion separately and distinguish first run from steady state. Component latency cannot establish machine-wide performance. Keep failures and simpler references when candidates fall short. Leave defaults untouched.
