# Flow · Can misaligned pixels pass a contrast gain check?

[中文](FLOW_GAIN_CONTROLS.md) · [Frozen protocol](FLOW_GAIN_CONTROLS_PROTOCOL.md) · [Earlier gain study](FLOW_GAIN.en.md) · [Implementation](../openskydive/flow/gain_controls.py) · [Records](flow/gain_controls.json.gz)

**Yes.** On repeated textures, shifting correspondence by one strip in either direction produced 64 accepted estimates out of 64, all off by more than 0.05. Pairing to the right missed every enabled target. Pairing to the left marked every disabled target as enabled. Shrinking the estimation area helped with abrupt changes in illumination but lost too many correct decisions to abstentions under occlusion. Defaults remain unchanged.

The protocol was committed locally before generating observations on base `7121b46`. The experiment uses the [original estimator](../openskydive/flow/pair_gain.py) on synthetic RGB samples. No fonts, models or desktop were used. A fixed contrast threshold serves as a diagnostic proxy. The six original classifiers, dispatch, completion and wall-clock latency were not evaluated.

## Change the correspondence, keep the pixels

Sample a 256×320 scene at stride eight. The center 96×96 target contains alternating dark and light stripes. For four vertical strips, scale one signed texture by 16, 20, 25 and 31, then add 128. A control draws the strips separately. Before applying illumination, current target contrast is 1 or 0.75 times its reference value for enabled or disabled. Inference receives only the reference and current RGB arrays. Divide the observed target contrast ratio by the estimated gain. Predict enabled at 0.875 or above. Abstain on zero contrast or missing gain.

Drop the entire set of target rows to keep target pixels out of the permutations. The matched **bands** view pairs corresponding samples. **plus** and **minus** take current samples 64 pixels to the right and left respectively, wrapping at the boundary. **shuffle** rolls the row-major RGB triples by half their count plus one. All four views have identical current RGB multisets.

Each row uses uniform illumination without occlusion, across 16 seeds, two gains and two target states. Gain error is absolute, with tolerance 0.05. No backup is used in this table.

| Texture | Method | Within | Outside | Missing | Proxy correct | False enable | False disable |
|---|---|---:|---:|---:|---:|---:|---:|
| Repeated | bands | 64 | 0 | 0 | 64 | 0 | 0 |
| Repeated | plus | 0 | 64 | 0 | 32 | 0 | 32 |
| Repeated | minus | 0 | 64 | 0 | 32 | 32 | 0 |
| Repeated | shuffle | 0 | 0 | 64 | 0 | 0 | 0 |
| Separate draws | bands | 64 | 0 | 0 | 64 | 0 | 0 |
| Separate draws | plus, minus and shuffle, each | 0 | 0 | 64 | 0 | 0 | 0 |

For repeated textures, three adjacent strip ratios agree closely. The wraparound strip is a minority. All four views have the same supporting edge count in each case, ranging from 1,444 to 1,508 against a minimum of 24. For true gains 0.75 and 1.00, plus returns about 0.9333 and 1.245. Minus returns 0.6 and about 0.8032. In row 0, minus turns the disabled target's measured ratio of 0.5625 into 0.9375, a false enable. In row 25, plus turns the enabled target's 0.75 into about 0.804, a false disable. Shuffle rejects all slopes in both groups. The span backup gives 64 correct proxy decisions in each shuffle group. The accepted wrong slopes on repeated strips never trigger that backup.

## The cost of using nearby evidence

**full** takes the whole grid and **ring** takes the central 160×160 square. Both exclude the target. Each texture has 1,024 observations crossing four light fields (uniform, step, radial ramp and lateral gradient) with four covers (clear, gray on the left half of the ring, black ring and gray on the left half of the target). Labels never choose the support or the threshold.

| Texture | Method | Within | Outside | Missing | Proxy correct | False enable | False disable | Proxy abstain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Both, each | full | 448 | 512 | 64 | 640 | 96 | 224 | 64 |
| Repeated | ring | 484 | 128 | 412 | 484 | 0 | 128 | 412 |
| Separate draws | ring | 464 | 128 | 432 | 464 | 0 | 128 | 432 |

Mean absolute error on returned gains is 0.13066 and 0.13065 for full versus 0.01568 and 0.01612 for ring. Ring improves the count of accurate gains and reduces false enables. Its correct decision counts are 75.625% and 72.5% of full, below the required 99%. A post-hoc paired check finds 400 and 384 of the original 640 correct decisions retained, 240 and 256 lost to abstention, and 84 and 80 errors corrected.

- Under clear step illumination, full returns 64 inaccurate gains in each texture, with 16 false enables and 16 false disables. Ring gets all 64 gains and decisions right.
- On the clear radial ramp, ring misses the gain tolerance in all 64 cases but gets every decision right. Covering half the target under uniform illumination leaves both gain estimates accurate while both methods miss all 32 enabled targets.
- In each texture the black ring leaves 256 cases without a ring gain or usable backup. For the remaining rejected ring estimates, backing up with a ratio of p95−p5 spans outside the target adds 156 and 176 correct decisions. Of the recovered gains, 34 and 40 exceed tolerance. With backups, ring gives 640 correct decisions per texture and full gives 688. These outcomes do not affect the strict criterion.

## Identical images limit the achievable decision

Illuminating only the target while keeping the background gain at 1 makes enabled at 0.75 indistinguishable from disabled at 1.00. All 160 pairs have identical RGB inputs. Full predicts disabled for both members of 128 pairs and abstains on the other 32. Any fixed binary decision is wrong on one member of each pair. With the entire target covered, all methods abstain on all 640 cases even with backup, despite full returning 640 valid gains. The two control sets overlap.

The 3,200 observations come from 16 texture draws and have 2,336 distinct hashes over the reference and current RGB arrays. Methods, lighting and cover interventions share inputs. The results show constructed failure cases and do not estimate their frequency in an application.

## Verification

```sh
python -X utf8 -B -m openskydive.flow.gain_controls --verify research/flow/gain_controls.json.gz
python -X utf8 -B -m pytest -q tests/test_flow_gain_controls.py tests/test_flow_pair_gain.py
python -X utf8 -B -m tests.test_flow_gain_controls
```

The first command checks the frozen protocol and estimator digests, regenerates all 3,200 observations and compares the decompressed bytes. The third separately reconstructs RGB one site at a time and checks 19,200 method outputs with scalar edge arithmetic. Both passed, along with 36 targeted tests. The archive uses zero-based `rows`. Its `groups` preserve `strict`, only the fallback attempts in `backup_only`, and combined `with_backup` scores. The `mae_returned` field uses estimates returned only. Use `--output` with a new filename to generate a separate copy.
