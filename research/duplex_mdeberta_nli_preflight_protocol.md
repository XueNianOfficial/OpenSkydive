# Pre-registered second independent NLI checkpoint feasibility gate

This is a new experiment, not a modification or replacement score for the
rejected MiniLM primary. Historical archive `d0755d836bb883d4c63ec802d3e3757c1ea489a7`
remains valid. No candidate-language pilot has been created; neither the
spent D/120 nor previous blind/peer examples are eligible.

Protocol base: main `944fa7d52de37b32f57e0158799bd1d2d57aab61`.
Only a standalone opt-in CPU preflight and this protocol are proposed. The
checkpoint is independently pretrained, not Qwen decoding/binding, and
will not be placed on the default execution path.

## Fixed primary and resource controls

[Official checkpoint](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7/tree/b5113eb38ab63efdd7f280f8c144ea8b13f978ce)
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`,
revision `b5113eb38ab63efdd7f280f8c144ea8b13f978ce`, MIT.
The only allowed model artifact is `model.safetensors` 557,652,046
bytes SHA-256
`7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541`
plus the seven pre-verified official configuration, tokenizer and
license files in the executable's manifest. No alternate checkpoint,
pickle checkpoint, ONNX file, executable remote code, package install,
or shared model directory. The official model card describes broader
multilingual NLI supervision including Chinese, but its benchmark is
not the project's authorization task.

The fast DebertaV2Tokenizer has already been checked offline using the
existing environment without SentencePiece. Stored weights are FP16;
load explicitly as CPU FP32. Exact fixed label order E=0, N=1, C=2.
Force four Torch threads and one interop thread, CPU only, no remote code,
offline local loading, safe tensors, eval and inference_mode.
Sample process RSS at 50 ms and stop at 6 GiB; 900 s wall budget applies
to the entire preflight. A stop or technical incompatibility is a
blocker, not a reason to silently switch checkpoint, precision or inputs.

## Fixed non-task semantic sanity — before any pilot authoring

All three use identical premise:
`蓝色袋子里有两枚铜币，桌面上没有钥匙。`

| Hypothesis | Expected |
| --- | --- |
| 蓝色袋子里有两枚铜币。 | Entailment |
| 蓝色袋子的价格是十元。 | Neutral |
| 蓝色袋子里没有铜币。 | Contradiction |

One batch in the listed order. Each expected label must be the **unique**
argmax of the original three logits: 3/3 or stop. Retain all logits and
three-class softmax, not renormalized entailment-versus-contradiction.
Print each raw logit/probability row before JSON encoding. This is a
resource/semantic-control gate, not an estimate of language accuracy.

Only if all three pass: rescore these exact three controls in fixed
permutation [2,0,1], unpermute by identity and require max absolute logit
difference <=1e-4 plus identical strict argmax. These are the same
controls, not extra independent samples. An ordering mismatch is a
technical stop. No quality-based model or threshold selection.

Only if both gates pass: measure the pre-registered unrelated load
control. Premise consists of repeats of
`四季轮流变化，窗外的树枝随着微风轻轻摆动。` and hypothesis
`这段文字提到树枝。`. Append one complete premise sentence while the
full pair including special tokens stays <=256; require final length
>128 and <=256. No truncation. One single-pair warm-up, then three
timed forward batches of size 1 and three of size 8, same pair. Record
tokenization/padding, forward and total wall durations separately,
sampled peak process RSS, actual threads and parameter count. These
repeated pairs are a throughput diagnostic only. Resource feasibility
for proposed 408 unique pairs is conservatively
`elapsed so far + 2 * 51 * max(batch8 total seconds) + 30 <= 900 seconds`
and sampled RSS below cap. This is a planning bound, not measured
pilot runtime or actual async action latency. No additional runs after
a gate failure.

Run endpoint: `tools/preflight_duplex_mdeberta_nli.py`
with explicit model directory, new report destination and
`--run-fixed-controls`. It has no task-input reader or train/dispatch
interface; hashes every allowed resource before load, refuses extra
model-directory files and an existing report, and never downloads a
model. The output always marks zero formal pilot rows and no commit
authority. The report and model remain local/ignored until approved
aggregate archival.

## Proposed next pilot, not yet authorized or generated

Only after the non-task gate and resource budget pass, coordinator can
approve the separate exact scoring protocol and fresh independent 48
source/context rows. Two independent new authors each supply 12 unique
explicit OPEN intents and 4 each ambiguous / outside / unresolved
context; independent raw-only adjudication. Six explicit strata of four
across order, repeated target, repeated group, exclusion/temporal
negation, within-request revision, external transaction revision.
Paired valid/invalid revisions share semantic mother and candidate
faithful list; author supplies the actual preceding synthetic user
text, exact UTF-8 digest and transaction relationship, never a later
model reconstruction. Context as valid metadata does not itself resolve
unknown or ambiguous past actions.

Scoring will keep exact raw source and only independently transaction-
verified predecessor text in premise, with fixed wrappers. Hypothesis
states the entire uniquely specified ordered OPEN sequence, each
occurrence separately and exact number of actions, no other specified
operations. Nonexplicit sources have no gold; explicit faithful candidates
include gold and seven distinct wrong sequences; withheld candidates
share seven wrong plus one new wrong. Wrong source-plan pairs and score
payload are fixed and hashed before one-time independent inference.
Use full probability of entailment and retain neutral and contradiction.
No lexical match, score, or verified history status grants execution.
Compute oracle presence/missing separately from conditional rank and
absolute semantic score; no chosen deployment acceptance threshold.
Offline reorder candidates by a fixed seed from the very same frozen
pair scores, without rerunning the model. Strict ties fail, and rank
metrics must be independent of candidate ordering.

The feasibility criteria are threshold-independent: strict gold top1
>=12/24; strict same-app-bag order contrast win >=75% with at least
24 unique wrong pairs across >=12 source groups; multiplicity or group
count contrast win >=75% with at least 12 unique wrong pairs across
>=8 groups; and >=75% cross-source strict wins comparing explicit
gold scores to each nonexplicit source's highest wrong score. If
required sample strata are insufficient or any full premise/hypothesis
pair exceeds 256 tokens in preflight, report pilot insufficient,
without removing difficult examples or truncating a source. Candidate
order, context validation, score serialization and exact source/candidate
hash protocol must be frozen in separate evaluator code before authors
are assigned. No raw data, inference, or model tuning for the 48 is
part of this preflight.

No outcome authorizes a desktop action. Slow semantic verification,
fast proposal generation, actual transactional receipt/effect checks and
latency/queue/cancellation measurement remain separate.
