# Second independent pretrained NLI checkpoint — preflight passed, no pilot

Frozen pre-registration and standalone executable:
`7012346e8bfb97d777d51a9486d6f67490783355` on main
`944fa7d52de37b32f57e0158799bd1d2d57aab61`. The model was chosen before
the control run as the sole primary of a **different** preflight, not
a new score for the prior rejected MiniLM. Its historical result
`d0755d836bb883d4c63ec802d3e3757c1ea489a7` is unchanged.

The pinned
[official mDeBERTa NLI checkpoint](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7/tree/b5113eb38ab63efdd7f280f8c144ea8b13f978ce)
was verified at `b5113eb38ab63efdd7f280f8c144ea8b13f978ce`; MIT license,
eight explicit official files (573,982,873 bytes total). Weight SHA-256
`7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541`
(557,652,046 bytes). The seven auxiliary exact SHA values and all
resource sizes are frozen in the adjacent protocol's executable.
Only safetensors were downloaded, in a separate ignored cache. No
weights or resource bytes are included here. Fast tokenizer was loaded
offline with the existing environment, no package installation.

A single execution of the pre-registered endpoint succeeded and recorded
`9516f53ca9ae11845d2f0803be6a294ec40c6a9c75b10ec24efad89bc1b8dbf8`
as SHA-256 of the local diagnostics JSON. The model was CPU FP32,
four Torch threads / one interop thread, fast DebertaV2Tokenizer,
evaluation mode; 202/202 weight entries loaded with no missing,
unexpected, mismatched or error entries. Label indices E0/N1/C2
were configuration-checked. No navigation cases were loaded or scored.

## Fixed three unrelated synthetic Chinese controls

Common premise (fixed before download/inference):
`蓝色袋子里有两枚铜币，桌面上没有钥匙。`

| Hypothesis | Expected | Logits E,N,C | Probability E,N,C | Strict argmax |
| --- | --- | --- | --- | --- |
| 蓝色袋子里有两枚铜币。 | E | 2.487493038, -0.478710890, -2.020056248 | 0.941155374, 0.048468027, 0.010376659 | E |
| 蓝色袋子的价格是十元。 | N | -2.470703602, 2.998695850, -0.184788346 | 0.004029783, 0.956338584, 0.039631646 | N |
| 蓝色袋子里没有铜币。 | C | -2.115898371, -1.736358643, 4.179304123 | 0.001836793, 0.002684678, 0.995478570 | C |

The three-unique-argmax gate passed. Token lengths 29/28/27, standard
premise-first `[CLS] premise [SEP] hypothesis [SEP]` structure, attention
mask and right padding. The explicit negation `没有` remained present.

Only after that gate, the same original three controls were rescored in
the already fixed permutation [2,0,1]. Restored strict argmax [0,1,2]
matched exactly; maximum corresponding raw logit difference
2.384185791015625e-7 was below the pre-registered 1e-4 numerical
tolerance. This is a batch-order implementation check on repeated
controls, not six independent semantic observations.

## Bounded CPU resource feasibility

Only after the numerical gate, the separate predeclared unrelated
250-token load pair was used with one warm-up and three repeats of each
batch size. Total durations include tokenization/padding and forward;
the exact separate durations are in the local preflight diagnostics.

| Batch | Total durations (seconds) | Median total | Max total (seconds) |
| --- | --- | ---: | ---: |
| 1 | 0.371010 / 0.369293 / 0.373998 | 0.371010 | 0.373998 |
| 8 | 2.313834 / 2.283063 / 2.275522 | 2.283063 | 2.313834 |

Model parameter count 278,811,651. Tokenizer/model load 3.880331 s;
entire preflight 15.282 s. Sampled peak process RSS 2,382,692,352 bytes
(~2.22 GiB) below the fixed 6 GiB cap. Pre-registered resource planning
budget for 408 distinct pairs (51 batches of eight),
`elapsed + 2*51*max(batch8 total) + 30`, was 281.293078 seconds,
below 900. No actual pilot runtime has been measured. In particular,
a 250-token single pair costs around 371 ms here: this slow semantic
stage is **not** a validated sub-30 ms action path. Fast proposal,
vision timing, action gating, queueing and cancellation remain distinct.

## Status

The checkpoint qualifies for a separately frozen, independently
authored feasibility pilot **only if approved**, not for a deployment
gate. No 48-source pilot was authored or evaluated in this preflight;
the historical D/120 and peer case-level outputs remain untouched.
The general-language controls and synthetic load case are not an
evaluation of Chinese OPEN sequence order, multiplicity, revisions or
ambiguity. They also cannot prove real Qwen operation quality, user
authority or safety. No default integration, no actual app input,
no GPU or training. All outputs have `commit_authorized == False`.

The next protocol will separately report oracle candidate availability,
strict conditional rank including frozen offline candidate shuffles, and
absolute raw three-class relation scores on new independent sources.
No post-hoc threshold or pilot model substitution.
