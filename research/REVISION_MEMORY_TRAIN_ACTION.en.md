# M4 · Training a two-frame writer on downstream outcomes

[中文](REVISION_MEMORY_TRAIN_ACTION.md) · [Preregistration](REVISION_MEMORY_TRAIN_ACTION_PLAN.md) · [Pilot](REVISION_MEMORY_TRAIN_ACTION_PILOT.md)

**The development gain was concentrated in contrast attenuation.** Within the paired architecture, switching from event coverage to frozen-controller outcomes added 463 successful branches out of 23,040, or 2.01 percentage points. The original M2 and a simple contrast-aware variant still did better. This report covers training and development only. Independent evaluation is separate.

## Where the labels came from

The reader is frozen M2 49201 and the guarded controller is 731229. Scenes 81000–81239 in the M2 training domain include the 12 pilot scenes. Each has four direction histories and three historical views. These are clear, attenuated toward gray, and partially covered by a moving opaque panel. The panel can miss the event entirely. All three views share the same fork and subsequent dynamics. There are 276 possible ordered pairs of distinct frames in a 24-frame history. Each chosen pair is fixed for four static requests and both revision directions at 100, 300 and 400 ms, with and without a swap. This yields 20 branches.

For each scene we actually ran all four discrete reader outcomes on all four histories and 20 branches with the original simulated FIFO controller. That took 76,800 closed loops. Enumerating all pair-specific branch outcomes would require 15,897,600 decisions. The discrete lookup derives all of these from 0.483% as many executed loops. Including 2,880 extra end-to-end replays for validation puts the execution count at 0.501% of brute force. Another 26,256 sampled two-frame reads were checked. All agreed. This equivalence requires a controller driven by discrete directions and identical post-fork physics. A confidence-dependent controller or a controller that revisits memory needs a fresh validation.

For each pair, average the resulting success indicator over four histories at the same indices and all 20 continuations. Raw means range from 0.4875 to 0.9. The alternative target is distinct events retained divided by two. Each target is min-max scaled per scene and view. The 12 constant attenuated action tables remain in training with zero normalized labels. The maximum achievable pair score touching each frame supplies its individual target. An independent checker reproduced all 198,720 pair values from direction and execution tables. The digest for the combined raw labels is `ca8bd325bf9e1d8f5b84721367d6d4c3cc61a9de059a34ef5d72a0382a4219ad`.

- Of 240 scenes, 226 have multiple complete pairs. Equally complete pairs produced different rewards in 0 clear, 185 attenuated and 3 partially covered scenes. In attenuated views, a hindsight best common index pair scores 14,750/19,200. Choosing once per history in hindsight reaches 14,966. The common-index comparison cannot bound all adaptive writers.
- For discrete direction outcomes the interaction contrast S₀₀ + S₁₁ − S₀₁ − S₁₀ vanishes for static requests and 100 ms revisions. At 300 and 400 ms, respectively, 220/1,920 and 416/1,920 cases in each revision direction had a nonzero contrast. The result identifies interactions under certain timings. It does not establish a need for a particular neural head.

## Development

Dev 82000–82031 gives 32 base scenes. Each visual condition contributes 32 × 4 histories × 20 continuations × 3 initializations, or 7,680 branches per method. Fixed baselines are repeated for comparability. The last two columns use 1,152 histories. Development reuse received an additional 6,288 reader checks and 384 complete replays.

| Method | Clear | Attenuated | Panel | Total / 23,040 | Both retained | Both read |
|---|---:|---:|---:|---:|---:|---:|
| action_pair | 6,520 | 6,026 | 6,417 | 18,963 | 877 | 1,056 |
| coverage_pair | 6,540 | 5,491 | 6,469 | 18,500 | 1,094 | 988 |
| action_ordered | 6,107 | 5,811 | 5,987 | 17,905 | 688 | 879 |
| coverage_ordered | 6,040 | 4,924 | 5,989 | 16,953 | 662 | 770 |
| Original M2 | 6,540 | 6,036 | 6,486 | 19,062 | 1,053 | 1,071 |
| Contrast stretch | 6,540 | 5,217 | 6,486 | 18,243 | 1,146 | 978 |
| Stretch and favor clear | 6,540 | 6,096 | 6,486 | 19,122 | 1,146 | 1,077 |
| Hindsight common indices | 6,540 | 6,114 | 6,501 | 19,155 | 1,020 | 1,080 |
| Hindsight per history | 6,540 | 6,183 | 6,501 | 19,224 | 108 | 1,092 |

In the primary comparison, gains and losses were 1/21, 735/200 and 29/81 in column order. Passing all 32 fixed branches reached 241 versus 210 of 288 scene-view-initialization groups. Both methods passed all 4,608 hold and cancel branches. Across both directions, successes at 100, 300 and 400 ms were 4,390 versus 4,250, 3,700 versus 3,583, and 1,875 versus 1,809 respectively, each out of 4,608. Wrong destinations totaled 2,058 versus 2,578, late terminal effects 236 versus 232 and terminations signed before revision 2,808 each. Failure reasons can overlap. Hindsight per history can exploit accidental correct predictions from unrelated images.

## Cost and verification

Seeds 69401–69403 each use four arms with matched initialization, data, batches and 600 updates. Each network contains 59,660 parameters. The ordered additive arms use 50,347 with gradients. CPU table generation took 299.19 s. GPU training took 102.06 s, peaking at 1,320 MiB reserved and 1,160.87 MiB allocated. On one CPU thread, first initialization, 704 writes after filling both slots, P50/P95 times in milliseconds were 1.81/2.52 for action-pair, 1.79/2.45 for coverage-pair, 1.70/2.43 for action-ordered, 1.68/2.29 for coverage-ordered and 1.93/2.56 for original M2. These exclude readout, language and control.

Use a fresh output directory with M2 49201 and controller 731229. The recorded CUDA run used `--device cuda` with 5090 checks. Portable CPU retraining may differ. With existing artifacts, run only the second and last commands.

```shell
python -m openskydive.revision_memory.memory_action_teacher
python -m openskydive.revision_memory.memory_action_check
python -m openskydive.revision_memory.memory_fit_action --device cpu
python -m openskydive.revision_memory.memory_dev_action
python -m openskydive.revision_memory.memory_dev_action --verify-only
```

Under `artifacts/memory/action/`, the SHA-256 of `trained.json` is `e5eefb67e1afc9e8948642814eb4e23f2caa887c0348b31d4256c26e9becfd60`. The digest of `dev.json` is `52533e5290e8dd250d1cf2ccc140bac8b733372850b17262326eb67f7c0fb9af`.
