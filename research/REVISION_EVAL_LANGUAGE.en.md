# L1 scoring and message release

[中文](REVISION_EVAL_LANGUAGE.zh-CN.md) · [Evidence guide](REVISION_EVAL_README.en.md)

The task is already under way. The agent is dragging a copy toward the first card that flashed. A new Chinese sentence arrives during the motion. The simulator changes the goal used for scoring at **text receipt**. The policy can only act on interpreted text after a separate process returns its answer. Any already issued movements or releases still settle. A command due exactly on the receipt tick settles before the new message is observed.

The language model sees the common context and one sentence. It has no access to item identifiers, evaluation labels or which source file a sentence came from. The 80 clear items and 12 ambiguous items are concatenated, randomly ordered, and each processed twice with the order of dispatch rules counterbalanced. The scorer checks the order, validates the classification against the six candidate scores and records whether the unrestricted highest-scoring token follows the requested alphabet. The scorer also checks that a response is never used before receipt and that each controller consumes its own previous physical send.

The first category explicitly names the first flash. The keep category continues the original instruction. These have the same physical target in this experiment. Five-category accuracy and equivalent-action accuracy therefore answer different questions. A hold request forbids further new movement or release. A cancellation requires an explicit cancel. If the classifier requests clarification, all further sends become waits. Responses to ambiguous messages form an unscored diagnostic distribution.

Each sentence generates eight branches sharing one text inference. Two distinct histories, both exchange settings and two receipt times are crossed. Each dispatch policy runs one live call. The main comparison requires all eight branches for a sentence to pass. The clock supplies 50 ms slots for the two staggered controller cohorts. Host availability, action adoption and an observed command sent to the simulator are different events.

The scorer resimulates each of the 184 measured calls and compares raw proposals, guarded commands and actual sends. Only the 80 clear sentences contribute scored movement outcomes. For each measured call it retains the timed result, immediate ground truth, immediate actual prediction, and two policies at each of the following fixed delays. The same-grid analysis uses host latency rounded up to a whole slot. The same-slot analysis uses the actual observed adoption tick. Each hindsight comparison holds the semantic prediction and delay fixed between the two dispatch choices.

[Clear inputs](revision_evidence/language_inputs/inputs.json) · [Ambiguous inputs](revision_evidence/language_inputs/unclear.json) · [Separate answer key](revision_evidence/language_inputs/labels.json) · [Hashes](revision_evidence/language_inputs/manifest.json)

All sentences were written for this synthetic exercise. They are now a public fixture. A model or prompt trained on the fixture needs another independent evaluation set. The lightweight verifier uses only relative measurements and de-identified trial indices. Reconstructing every actual and hypothetical action requires the original local trial log and protocol lock.
