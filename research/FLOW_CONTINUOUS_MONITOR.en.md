# Flow · Can a second observation stream prevent dispatch errors?

[中文](FLOW_CONTINUOUS_MONITOR.md) · [Decision rule](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8095596909) · [Previous analysis](FLOW_DISPATCH_WINDOW.en.md) · [Continuous scenes](../openskydive/flow/continuous_scene.py) · [Monitor](../openskydive/flow/continuous_monitor.py) · [Raw actions and checks](flow/continuous_monitor.json.gz)

**The primary comparison failed.** A second stream provided a newer drawing on 786 of 1,042 uncancelled proposals. It blocked 40 errors and 29 correct dispatches, including two timely hits. The 3.36% loss of correct dispatches exceeded the 1% limit. The fastest-changing scenes accounted for 23 of those 29 losses. Defaults remain unchanged.

## When was evidence available?

Let t be the first GRU proposal supported by a predicted visible bit. Dispatch occurs at t + 8 ms. Every arm shares that proposal, target, command window and environment. The monitor checks the selected object's predicted bit and abstains if absent. It never retargets or retries. Without newer evidence, the original proposal stands. A command arriving exactly at dispatch cancels first.

- Direct dispatches immediately after the fixed wait. Queue checks the original buffer again. Side checks a separately phase-shifted replay clock. Both checks require a strictly newer drawing, permit delivery exactly at dispatch and assume no checking overhead.
- Post additionally requires the auxiliary drawing to start strictly after t. Reserve needs the auxiliary observation at least 2 ms before dispatch.
- Immediate and late assume an additional observation takes just 2 ms in total. They draw at t and t + 6 ms respectively. These hypothetical processing times have no hardware validation.

Of the 786 sources selected by side, 150 were already available at t and 636 were still in flight. **None began after t.** These groups blocked 8 and 32 errors and lost 2 and 27 correct dispatches respectively. Group membership uses the source selected at dispatch. Checking earlier at t might have returned a different drawing.

## Outcomes

There were 1,248 resumption windows, including 1,164 in which the target became visible. Of these 1,248 windows, 185 had no proposal and 21 were cancelled, leaving 1,042 eligible for intervention. No arm chose the wrong target at dispatch. Timely means a correct simulated dispatch within 30 ms of first visibility. Utility equals correct minus four times errors.

| Arm | Newer source | Correct | Absent | Timely | Errors blocked | Correct blocked | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0 | 862 | 180 | 103 | 0 | 0 | 142 |
| queue | 0 | 862 | 180 | 103 | 0 | 0 | 142 |
| side | 786 | 833 | 140 | 101 | 40 | 29 | 273 |
| post | 0 | 862 | 180 | 103 | 0 | 0 | 142 |
| reserve | 695 | 833 | 154 | 102 | 26 | 29 | 217 |
| immediate | 1,042 | 815 | 56 | 98 | 124 | 47 | 591 |
| late | 1,042 | 844 | 20 | 102 | 160 | 18 | 764 |

For each training seed pooled across six conditions, side had to retain at least 99% of correct dispatches, preserve timely hits, strictly reduce errors and strictly increase utility relative to direct. Only the last two criteria passed. Even late with assumed 2 ms processing lost 18 correct dispatches including one timely hit. The primary comparison breaks down as follows, with 208 windows per cell.

| Mean renewal ms | Main clock | Newer | Errors blocked | Correct blocked | Timely blocked |
|---:|---|---:|---:|---:|---:|
| 12 | one | 168 | 12 | 16 | 0 |
| 12 | four | 112 | 6 | 7 | 2 |
| 48 | one | 160 | 11 | 5 | 0 |
| 48 | four | 101 | 3 | 1 | 0 |
| 192 | one | 152 | 7 | 0 | 0 |
| 192 | four | 93 | 1 | 0 | 0 |

The [absence and retry study](FLOW_ABSENCE.en.md) checks when mistakenly blocked targets reappeared and compares recovery rules on new histories.

## Continuous time and scope

Seed 85389 generates 32 paired histories of interrupts, revisions and resumptions. Paired histories differ only in their initial binding. Noninitial commands jitter independently within ±7.5 ms. Four independent bits redraw after exponential intervals with visibility probability 0.72. A redraw may keep the same value. Resumption hides all four for 0–48 ms. State queries include changes exactly at the requested time. First visibility can occur between observations. The simulator no longer holds the environment constant for 16 ms slots.

The primary clocks use the original one and four video timings without acceleration. The auxiliary clock uses four trace (i+3) mod 8 with uniform phase shift ±20 ms per pair. Both streams share a scene and visual prediction table. The GRU receives delivered predictions and command cues. Truth is used only to generate observations and score decisions. This is a replay of archived clocks on new synthetic trajectories. No simultaneous capture, contention, GRU latency or task completion latency was measured.

```sh
python -m openskydive.flow.continuous_monitor --verify research/flow/continuous_monitor.json.gz --refit
python -m pytest -q tests/test_flow_continuous_monitor.py
```

After training each seed, reproduce every action on the previous cohort and freeze the policy for new scenes. Complete records match across 5191, 5192 and 5193, counted once. Omitting `--refit` decodes the archived actions and reconstructs observations, proposals and scores. Further work should distinguish transient disappearance followed by recovery from persistent absence.
