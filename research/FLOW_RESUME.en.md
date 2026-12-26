# Flow · Restoring a task after repeated revisions

[Next experiment on visual evidence and button availability](FLOW_EVIDENCE.en.md)

[中文报告与复现命令](FLOW_RESUME.md) · [Model](../openskydive/flow/resume_model.py) · [Cases](../openskydive/flow/resume_cases.py) · [Predictions](flow/resume.json) · [Stress tests](flow/resume_stress.json)

The previous event-driven GRU failed all 64 two-revision episodes for each of three seeds. A stack of suspended slow states recovered all 64 for each seed. Both models use 7,853 trainable parameters, the original 56-frame training data, the same initialization per seed and 600 Adam steps. Evaluation uses 32 pairs of 128-frame episodes per suite. Paired histories differ only in the initial focus.

The simulator supplies event types, focus and visibility. Each new binding starts from a zero slow state. A hand-coded interrupt pushes a 40-dimensional latent state, revisions replace the active binding and a resume pops the most recently suspended state. The fast GRU continues across all frames. Each level costs 160 bytes of FP32 payload plus runtime overhead. Neither removing the stack at inference nor retraining that ablation solved a complete two-revision episode.

The full stack also passed all episodes with up to three nested interruptions. Keeping just one parent failed every two- and three-level episode. Misclassifying the first interrupt as a revision broke every two-revision and nested episode. Hiding all targets for three frames at each resume reduced complete passes to 37, 32 and 17 out of 64. The model selected an invisible target on 65, 69 and 126 of the 174 resume frames, yet chose correctly at every first reappearance. A recalled target still needs fresh visual evidence before acting.

These are synthetic classification studies. No real desktop, language decoding or action latency is included. The experimental policy remains opt-in. The linked Chinese report includes all conditions and reproduction commands.
