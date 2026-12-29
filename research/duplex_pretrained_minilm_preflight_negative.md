# Independent pretrained MiniLM navigation verifier — preflight rejected

**Negative feasibility evidence, before any navigation evaluation.** We
selected one independent pretrained relation model before authoring the
planned 48-source development pilot. It failed a predeclared elementary
Chinese entailment/contradiction sanity gate. The 48 sources were never
generated or scored, no threshold was selected, and no inference,
training, action execution, or performance benchmark of the planned
navigation verifier was undertaken.

The metadata/download and non-task sanity used the then-checked main
`2f67eaa3e14e3a784a6697200a0b43b731a7baa9` and no project runtime changes.
This documentation archive was created from the newer checked main
`944fa7d52de37b32f57e0158799bd1d2d57aab61`; intervening Flow budget/revision
changes do not imply any result for navigation. This is not a runtime
integration or compatibility claim. Historical factorized results are
separate from this preflight; neither the spent D corpus nor the spent
formal 120, nor any peer's case-level evaluation, was accessed.

## Fixed official resource and offline loading

Primary checkpoint:
[MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli, pinned tree](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/tree/0a71e92a985b6e1ad1828cf67ce9c459639c1dca),
revision `0a71e92a985b6e1ad1828cf67ce9c459639c1dca`. Its
[pinned model card](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/blob/0a71e92a985b6e1ad1828cf67ce9c459639c1dca/README.md)
declares MIT licensing and describes a multilingual distilled encoder
fine-tuned on NLI data; its published XNLI Chinese score is 0.721. That
is the model author's separate benchmark, not authorization accuracy or
a CPU-latency measurement. The pinned tree has no standalone LICENSE
file; the official README license metadata was retained.

The official repository ref and revision-specific API tree were verified,
then only this explicit file allowlist was downloaded. Small files
matched official Git blob object IDs and were additionally SHA-256 hashed;
the official SHA-256 and exact byte length of both large files were
verified. Six verified files, 445,088,398 bytes in total, are retained
in an ignored local cache; none of the weights or cached files are
published with this report.

| File | Bytes | Verified local SHA-256 |
| --- | ---: | --- |
| README.md | 6,741 | `f28aebb1babf603b5c5c107670645f2b00e09a2e9a39132293ad0a9a7ab6fa34` |
| config.json | 1,032 | `79862295be1538a947e0f56d495ef8d658c3eaebcfb42c7ad96229d195ca745d` |
| special_tokens_map.json | 280 | `06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f` |
| tokenizer_config.json | 565 | `86139ce1f39e814bcdb99a6fe30c0c4983911508aad07417e616d994fb74eb25` |
| tokenizer.json | 17,082,758 | `098c131bb4423163db239755e309facaa6850059f850f9f3d88a78344a4b631c` |
| model.safetensors | 427,997,022 | `91b323ccf247ec1e3b5925d566230bae7c52de8147e6062b42e250089a3fc80b` |

No pickle-format checkpoint, ONNX file, alternate model, or executable
remote code was downloaded. Existing fast tokenizer loaded locally
without SentencePiece installation: XLMRobertaTokenizer, fast=true,
250,002 vocabulary entries, supported pair input IDs and attention mask.
The standard configuration specifies a six-layer, width-384
XLMRobertaForSequenceClassification, FP32 storage and exact three-label
mapping index 0 entailment, 1 neutral, 2 contradiction. The offline
AutoModelForSequenceClassification load matched all 105 weight entries
with no missing, unexpected, mismatched or error entries. Model parameters
were CPU FP32, four Torch threads, one interop thread, evaluation mode
(`training == False`), and inference_mode. The fixed tokenizer and model
were loaded with local_files_only and trust_remote_code=False; the model
was restricted to safetensors. No package was installed and no shared
model/default environment was changed.

## Predeclared trivial semantic control, failed

Before any navigation pilot, the run required the clear entailment and
contradiction controls to produce their correct respective argmax.
The controls below were newly written, ordinary synthetic Chinese
statements unrelated to OpenSkydive. They are not pilot examples and do
not estimate a general accuracy rate.

Common premise, unchanged across all runs:
`纸盒里放着一本书，没有任何其他物品。`

| Hypothesis | Expected | Logits E, N, C | Softmax E, N, C | Actual argmax |
| --- | --- | --- | --- | --- |
| 纸盒里有一本书。 | E | 3.666762352, -2.368164539, -1.306730270 | 0.990773320, 0.002371586, 0.006855102 | E |
| 纸盒的颜色是蓝色。 | N | -3.100501060, 3.432471752, -0.378474116 | 0.001421161, 0.976961315, 0.021617455 | N |
| 纸盒里没有书。 | C | 1.796850443, -2.890729666, 1.140608549 | **0.654447556**, 0.006026771, 0.339525700 | **E (wrong)** |

The original preflight scored these three controls in one batch and
terminated at the predeclared assertion `pred[0] == 0 and pred[2] == 2`.
It did not reach the proposed performance benchmark, so no latency or
throughput result is claimed. A coordinator-approved identical
diagnostic run scored these same three controls, but its final logging
raised a JSON serialization error (the local loader's empty status
fields were sets). The values were not retained from that run. This
was a logging error, not evidence of a different model result.

In the final explicitly approved diagnostic, the serializer was first
validated without a model, and the exact same controls were scored in
one batch. Logits, probabilities and argmax were emitted before the
JSON report. The table records that diagnostic, whose canonical local
JSON digest is
`80492a04144810aa10ee618b2576842c963a092a5459390ff59f3d68372950f3`.
No hypothesis was substituted, model was changed, or gate was relaxed.
There were three repeated batches of the same three non-pilot controls,
not three independent trials.

The last run confirmed UTF-8 input, pair premise-first ordering, standard
`<s> premise </s></s> hypothesis </s>` token structure, right padding
and corresponding attention masks. In the contradiction pair the
hypothesis token sequence contains the explicit negation `没有`, followed
by `书`; it was not silently truncated or lost in encoding. Pair token
counts were 24, 25 and 24, with maximum padded length 25. Official
configuration and model-card label order agreed, and all three logits
were finite. We found no evidence of incorrect label mapping, padding
or model evaluation mode. The negative example therefore falsifies
this checkpoint's elementary semantic readiness under the tested
settings, rather than demonstrating a loader failure.

## Decision

Reject the MiniLM primary for this experiment at the original sanity
gate. Preserve the local checkpoint for audit if needed, but do not
repeat controls or tune thresholds. This result neither proves all
MiniLM models fail nor estimates their task-wide error. It does identify
a direct contradiction failure before spending a new navigation set.

The proposed 48-source, threshold-independent feasibility protocol
(two new independent authors and an independent raw-only adjudicator,
closed ordered OPEN hypotheses including exact multiplicity, paired
verified context cases, faithful/withheld oracle candidates and hard
order/count contrasts) remained a **design only**. No source was
authored or evaluated for this primary. Keep the 48 opportunity unused.
Any subsequent independently pretrained checkpoint must be a separate
experiment with its own frozen version, resource/loader verification
and predeclared elementary controls **before** its fresh data is
authored. A replacement is not a successful iteration of this failed
primary. Even a successful NLI control or semantic pilot could not
authorize an action: provenance, revision identity, old effects,
asynchronous queue cancellation and dispatch permissions are separate
concerns. No default behavior changes.
