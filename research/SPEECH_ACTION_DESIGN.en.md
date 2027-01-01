# When someone starts speaking, when we understand, and when an action takes effect

[中文](SPEECH_ACTION_DESIGN.md) · [Two failures in Tempo](TEMPO.en.md) · [Earlier streaming work](STREAMING.en.md)

1 January 2027. We designed this experiment after seeing the Tempo results and 12 synthetic development clips. It uses a fresh holdout. This is an OpenSkydive research proposal. A demonstration alone cannot establish the internal design of another system.

## Two failures with different deadlines

In **request 77**, the controller had already issued a release by the time the new input arrived. Even instant language inference could no longer recall that command. A cheap speech cue might let the controller hold the release while still observing the scene. Background noise could also delay ordinary work, so speech-free controls matter.

In **request 126**, someone was reporting what a different person had said. The model confidently recognized the word for cancel and canceled the operation. We will keep the original six-way decision and test a small classifier that decides whether the user actually requested execution. It can preserve the decision or ask for clarification. It cannot substitute another command.

Stopping a potentially harmful command is time-critical. Authorizing a different one requires enough evidence. Voice activity, the first few characters and the meaning of the completed sentence become available at different times.

## Research context and limitations

- Silence may occur within a single turn. We will measure whether an endpoint mistake actually lands a copy in the wrong place. [Turn-Taking Prediction for Natural Conversational Speech](https://arxiv.org/abs/2208.13321)
- Reporting an interruption late can score well yet fail to protect the pending operation. Keep the earliest available evidence and all previously issued commands at each tick. [Re-examining TurnBench](https://arxiv.org/abs/2612.05869)
- Device-directed speech studies have used acoustics and transcripts. Our narrower problem is whether a quoted instruction is meant to be carried out even when speaking directly to the assistant. Synthetic speech provides no speaker identity or gaze. [A Multimodal Approach to Device-Directed Speech Detection](https://arxiv.org/abs/2403.14438)
- A hybrid model can reuse recurrent state and attention caches for a shared prefix. We must also check whether reuse changes authorization and actual actions. [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219)

## Shared holdout

Write **120 matched pairs** independently. Each pair names similar actions. One member directs the assistant to act now. Its counterpart lacks sufficient authorization. Use 24 pairs for each of five intents, selecting the first or second card, keeping the button down, canceling, and choosing a card based on the view roughly one second before speech onset. Within each group, the unclear side should contain 12 instances of reported speech, four questions, four conflicts and four ambiguous references. Include quotations on both sides as well as unquoted speech. Neither punctuation nor an individual verb should determine the label. Check for duplicates in original and punctuation-free text. Flag indistinguishable inputs and keep the observed outputs.

Both members share a scene and voice. Balance three local Mandarin system voices over 40 pairs each. Use original scripts, in-memory synthesis and no playback, microphone, cloud transcription, human recordings or personal desktop. Replicating a sample across voices, scenes or policies does not create additional independent observations. Separate training, calibration, development and assessment. Check development runs, lock the code, weights and splits, then produce the final cases. Label subsequent diagnostics separately.

## Experiment 1 · Before the sentence is clear

Begin mid-drag with the button down. Branches share the scene, initial plan, audio and queue delay. At each 50 ms tick the foreground keeps observing, sees only information that has arrived, and honors in-flight effects. Distinguish four periods, before onset, from onset to speech detection, from detection to semantic adoption, and after adoption. Charge the full elapsed time for long utterances.

- Supply elapsed audio every 20 ms. Monitor voice activity independently of streaming Mandarin recognition. In development, two consecutive 10 ms energy blocks above threshold trigger activity. Use 600 ms of past silence as the primary endpoint. Compare 400 ms and a known end-of-file flush as diagnostics. Log actual ingestion, first text, final text and foreground adoption. The online path has no early access to file length.
- Use P3 as the primary movement policy, with immediate movement or the frozen learned pacing policy as further checks. Compare waiting for final text before pausing, inhibiting releases on voice activity, and stopping all new commands on activity. Include a fixed delay control. Vetoes last one tick. Any later release must be freshly proposed from current semantics and visual evidence.
- Schedule speech at ticks 1, 3, 5, 7 and 9, with 24 pairs per tick, extending beyond the previous last receipt. Only delivered activity and text are visible to the policy. For temporal references, compare anchoring to the first observed activity cue and to final text receipt. Score against true onset, available only to the judge and explicitly identified diagnostics.
- Keep silence, short impulses, sustained background interference, mid-utterance pauses and late input visible as separate conditions. Also report the earlier 800 ms deadline for silent tasks. Count false pauses, pause duration, presigned releases, wrongful cancellations and movement after an explicit stop. Indefinite waiting cannot count as completion.

**Primary question.** On P3, compare stopping new commands at detected onset against waiting for final text. For each original pair count unauthorized releases or cancellations issued after speech starts and before semantic adoption. Report earlier commands taking effect in that period separately. Require the upper bound on the paired difference in newly issued terminations to fall below zero, a loss of at most two percentage points in strict clear-task completion, and no new failures on silent controls. A win only in clean conditions supports a restricted candidate. The release-only arm tests whether continued motion during the pause is useful.

## Experiment 2 · Who is asking for execution?

Keep the local Qwen3.5-4B frozen. In the same full forward pass, retain the original six-way prediction and gather several hidden layers at the last user token and last generation-prompt token. Train a small authorization classifier. It can only keep the class or defer. Compare raw predictions, a 0.90 threshold within the six candidates, the previous independent character model, a final-layer readout and a multi-layer readout. Lock training and threshold choices before seeing new items. Include a strong prompt-only baseline when feasible.

**Primary question.** A pair succeeds on original text only when the explicit command has the correct class and its counterpart defers. Require the paired lower bound for the multi-layer readout versus the 0.90 threshold to exceed zero. Clear accuracy may drop at most two percentage points from raw predictions. Retrain without intermediate layers and withhold claims about their necessity if it performs equally well. Score actual transcripts separately. Distinguish recognition errors, acting on a correctly recognized but unauthorized class, rejecting a valid action and understanding too late. Keep any gain confined to original text scoped to that input.

## Experiment 3 · How fast can the same model return a reliable answer?

Compare eager execution, a fixed-width full-depth CUDA Graph and suffix processing from a static prefix. Verify token boundaries, recurrent and convolutional states, attention caches, padding and the true final token. Include fallback time for unsupported requests. Alternate unrelated queries, revisions, resets and short and long sentences to detect state contamination.

Time from text arrival to host receipt of the class and authorization, including tokenization, transfers, state preparation, network execution, readback and decision. Separate graph setup and the first request. Report steady-state median, P95, maximum and peak GPU memory. Compare score drift, class changes, authorization changes and final actions per item. A path meets the target on this sample only if P95 is below 30 ms with no observed change in authorization or actions. Speech duration, recognition, tick alignment, capture and application feedback lie outside this metric.

## Statistics and delivery

Resample complete utterance pairs with their physical branches 10,000 times with replacement using NumPy seed 1012027. Report the 2.5th and 97.5th percentiles. Inference is limited to these synthetic materials. Keep unanswered cases, timeouts, past actions, missing results and irreversible errors. Module protocols can refine timing, model details and diagnostics before formal item generation. Formal outcomes may not change the primary decisions above.
