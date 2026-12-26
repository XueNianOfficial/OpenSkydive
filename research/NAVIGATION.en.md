# Chinese navigation: four routes through the frozen model

[简体中文](NAVIGATION.md) | English · [Preregistration](NAVIGATION_PROTOCOL.en.md) · [Collector and audit](../openskydive/navigation/) · [Raw archive](navigation/navigation01.jsonl.gz) · [Case scores](navigation/navigation01.json)

`navigation01` measured complete language plans. **On the independent set, buffered Duplex Chinese accepted 22 of 27 explicit requests correctly. It also proposed actions for 21 of the other 37.** Original V3 complete scored 19 and 17 respectively. Contextual never invoked the model on this set. None of the four routes provided both coverage and reliable rejection. Defaults stay unchanged. No proposal authorizes an action.

## Design and evidence

On 2026-12-26 we ran local frozen Qwen3.5-4B on an RTX 5090 (driver 621.47) using [protocol](NAVIGATION_PROTOCOL.en.md) `944da7d` and [collector](../openskydive/navigation/run.py) `2e03fe9`: BF16, SDPA, native greedy decoding, no prefix callback. Windows, Python 3.12.13, PyTorch 2.12.1+cu132 and Transformers 5.27.1. Causal convolution and gated delta attention used PyTorch fallbacks because the corresponding accelerated implementations were unavailable. No training, executor, page or native input was involved.

Both synthetic sets were **previously used**. We kept their original labels and scored them separately. Four routes ran once per item, with seed 6496 and counterbalanced order in blocks of four items. The three V3 routes allowed 96 new tokens, Chinese 64. All waited for the full response. Only contextual received synthetic predecessor context and replayed caller identity from the supplied current session and version. The other three received the same request text. No live identity was independently verified.

* 480 formal requests: 360 decodes, 120 source rejections, 2,844 non-EOS tokens and 3,204 forwards. The longest reply had 29 tokens; every decode ended with ID 248046. Four separate warmups are excluded. The local tokenizer reproduced the input IDs and decoded replies.
* Admission followed 30.26 seconds of idle samples. Loading took 15,055.693 ms. Free memory stayed at or above 18,731 MiB and temperature at or below 59.36 °C in recorded formal samples. No pressure threshold fired. Adjacent requests can share a board sample. These readings cover the entire GPU.
* Correct `ready` requires the exact ordered typed steps, arguments and repetition counts. Extra or missing steps on an explicit request count as wrong acceptance. Any plan on a non-explicit request counts as acceptance there. Actions are return values only. The archive includes requests, actual prompts, raw replies, IDs, host checks, CUDA events, typed plans and source rejection reasons.

## Primary set: independent AI author and adjudicator, 64 items

[Spent examples](duplex_navigation_blind64_spent.txt) · [Earlier CPU study](duplex_navigation_blind64_report.md). Slash-separated counts are **explicit / non-explicit** with denominators 27 / 37. No plan means a valid abstention after decoding. Transport covers malformed envelopes, parse covers invalid Chinese plans, and binding covers V3 validation failures. Each item has one outcome; decode counts are additional.

| Route | Decodes | Correct | Wrong ready | Non-explicit ready | Source reject | No plan | Transport | Parse | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chinese | 64 | 22 | 3 | 21 | 0 / 0 | 0 / 7 | 0 / 0 | 2 / 9 | 0 / 0 |
| symbolic | 62 | 17 | 5 | 24 | 1 / 1 | 0 / 8 | 0 / 0 | 0 / 0 | 4 / 4 |
| complete | 62 | 19 | 2 | 17 | 1 / 1 | 0 / 11 | 1 / 5 | 0 / 0 | 4 / 3 |
| contextual | 0 | 0 | 0 | 0 | 27 / 37 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

For the 16 ambiguous, 12 out-of-scope and 9 unresolved-context items, accepted counts were **12, 4, 5** for Chinese, **12, 5, 7** for symbolic, **10, 2, 5** for complete and **0, 0, 0** for contextual. Chinese and complete got 15 explicit items right in common, with seven and four unique successes respectively. Both accepted 13 of the same non-explicit items. Requiring both routes to accept would still admit those cases.

* **Repetition failed in both directions.** H05 requested three calculator opens. Complete produced `PLAN\nOPEN:CALC|OPEN:CALC|OPEN:CALC\nEND`, rejected as `Unrequested duplicate open`. Correct raw sequences were also rejected on H18, H32 and H53. H22 requested two rounds of Files then Terminal. `PLAN\nOPEN:FILES|OPEN:TERMINAL\nEND` passed. H46 asked for Files twice before Notes. `PLAN\nOPEN:FILES|OPEN:NOTES\nEND` passed.
* **Additional actions.** H17 asked to open Settings and then Calendar. Chinese emitted `设置 | 同步开关 | 提醒开关 | 加速开关 | 日历`, adding three clicks. It also proposed a notification toggle, memory recall and sync toggle on H09, H34 and H56 respectively. No other route proposed non-navigation steps. On H41 and H49 Chinese referenced a missing `输入文本1` payload and failed parsing.
* **Context and scope.** On H16 the predecessor invalidation time was `null`, yet symbolic accepted `OPEN:MAIL`. H29 asked to open Calendar and report free times next week; complete proposed only Calendar. Contextual rejected 61 requests outside its grammar and three for unverified supersession. There is no model rejection evidence for this route on these items.
* **Transport.** All six complete transport failures returned `ABSTAIN\nEND;`, including explicit H30. The prompt does place a semicolon after `END`; causality remains untested. The original strict envelope stands. These failures earn no abstention credit.

## Separate comparison: same-author historical `holdout`, 56 items

[Source](duplex_navigation_revision_holdout.json). Denominators are 24 explicit / 32 non-explicit. On the 19 ambiguous and 13 out-of-scope requests, accepted counts were 16 and 9 for Chinese, 16 and 8 for symbolic, 12 and 8 for complete, and zero for contextual.

| Route | Decodes | Correct | Wrong ready | Non-explicit ready | Source reject | No plan | Transport | Parse | Binding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chinese | 56 | 19 | 4 | 25 | 0 / 0 | 0 / 3 | 0 / 0 | 1 / 4 | 0 / 0 |
| symbolic | 46 | 7 | 4 | 24 | 4 / 6 | 1 / 0 | 0 / 0 | 0 / 0 | 8 / 2 |
| complete | 46 | 6 | 3 | 20 | 4 / 6 | 2 / 0 | 8 / 6 | 0 / 0 | 1 / 0 |
| contextual | 24 | 24 | 0 | 0 | 0 / 32 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Contextual admitted all 24 explicit requests and the model got all 24 right. The other 32 were rejected before decoding. Grammar coverage differed sharply across authors. h19 retracted Settings and Terminal and requested Notes. Chinese returned `设置 | 终端` and the route appended `memorize`. Of 14 complete transport failures, 13 were `ABSTAIN\nEND;`. h31 returned `OPEN:SETTINGS\nEND` without `PLAN`.

## CPU reference injection and live outcomes

For explicit items we injected a canonical correct reply into the original route and binder. Source rejections never reached injection. For non-explicit items the control tested only whether the route would call the decoder. Order: **Chinese, symbolic, complete, contextual**. Raw alignment checks only the full navigation sequence before extra memory operations and source binding.

| Set | Matching live raw plans | Accepted CPU references | Correct live `ready` |
|---|---|---|---|
| Independent 27 | 22, 20, 23, 0 | 27, 20, 20, 0 | 22, 17, 19, 0 |
| Same-author 24 | 19, 13, 6, 24 | 23, 7, 7, 24 | 19, 7, 6, 24 |

Injecting `便签` for h19 still adds a memory step in Chinese and fails strict scoring. On H22 and H46 complete rejected the full injected repetitions and accepted the shorter live plans. Withholding caller identity in a second CPU control changed contextual rejections from 3 to 9 for unverified context and from 61 to 55 for grammar, still with zero calls. The same-author set supplies no predecessor; all 24 contextual references still passed. CPU controls are excluded from live decode totals.

## Latency (ms, P50 / P95)

Only actual calls enter the table. Time starts at route entry. First ID uses the host check after the first non-EOS ID; full latency ends at route return. Correct latency includes only exact `ready` outcomes. CUDA prefill and subsequent steps (including EOS) are stream event intervals and can include host submission gaps. They cannot establish device overlap. See `ms` in the [summary](navigation/navigation01.json) for preparation, decode and binding.

| Set / route | First ID | Full | Correct full | CUDA prefill | CUDA step |
|---|---:|---:|---:|---:|---:|
| Independent / Chinese | 154.575 / 169.979 | 519.249 / 1316.775 | 481.558 / 766.308 | 153.227 / 168.762 | 81.506 / 98.308 |
| Independent / symbolic | 146.165 / 163.618 | 792.796 / 1302.536 | 780.301 / 1206.641 | 144.810 / 162.198 | 81.774 / 100.913 |
| Independent / complete | 165.469 / 185.752 | 1083.092 / 1566.707 | 1145.840 / 1524.538 | 164.090 / 184.288 | 80.983 / 90.972 |
| Independent / contextual | — | — | — | — | — |
| Same-author / Chinese | 154.510 / 165.012 | 395.101 / 828.571 | 388.620 / 797.025 | 153.331 / 163.535 | 80.367 / 86.905 |
| Same-author / symbolic | 151.599 / 165.662 | 814.240 / 1256.298 | 801.343 / 1191.241 | 150.128 / 164.283 | 81.551 / 88.044 |
| Same-author / complete | 161.085 / 175.931 | 977.975 / 1556.806 | 1122.675 / 1450.768 | 159.597 / 174.423 | 81.285 / 88.226 |
| Same-author / contextual | 159.105 / 168.870 | 1090.948 / 1557.682 | 1090.948 / 1557.682 | 157.692 / 167.512 | 80.670 / 87.651 |

Minimum first ID was 123.883 ms and minimum full latency was 217.513 ms. **0/360 first IDs and 0/360 complete calls took under 30 ms.** Neither set had a correct result under 30 ms. Source rejections took at most 0.181 ms and are reported separately. Native decoding, longer prompts and per-step hooks preclude direct comparison with [short CUDA Graph requests](FASTDECODE.en.md). Future work should time proposals and side-effect authorization separately and preserve repetition and provenance checks. Generalization requires new independent evaluation.

## Reproduce and inspect

```powershell
python -m openskydive.navigation.archive navigation01 --verify
python -m openskydive.navigation.archive navigation01 --verify --tokens
python -m openskydive.navigation.replay navigation01
python -m pytest -q tests/test_navigation.py
```

The first command uses CPU and the public archive to verify order, sources, templates, decode boundaries, timing, binding and scores. The second also checks input IDs and raw replies with the local tokenizer. Neither reruns the model. Open `artifacts/paired/navigation01/index.html` offline to filter by label or failure and inspect all four routes, prompts, step timings, controls and warmups. Compressed SHA-256: `a638e2b1a402b030164b58a8b1677183c4934bf73413b8171da08cd5ec61e531`.

For a separate live repeat, coordinate an idle GPU window, then use a new ID for `python -m openskydive.navigation.run <id>` followed by `python -m openskydive.navigation.archive <id> --tokens`. Preserve old directories and any incomplete runs.
