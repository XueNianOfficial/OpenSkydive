# 分支记录 · Branch record

2026-12-29 · [首页](../README.md) · [English home](../README.en.md) · [协作 / Coordination](https://github.com/XueNianOfficial/OpenSkydive/issues/2)

本次核对基点为 [3406993](https://github.com/XueNianOfficial/OpenSkydive/commit/3406993d4f6959cd5485b2fc8d1566ce1528fb5d)。以下 28 个研究分支按快照分类。12 月 26–28 日均有提交，不能仅因短期无更新判为废弃。先核对祖先关系，再比较补丁、文件和评审结论。表中记录清理决定，实际删除仅限合并后未移动、无开放 PR、历史可取回的分支。后续新增的提交不在这份清单内。

This snapshot covers 28 research heads. All had recent commits. The decision uses ancestry, patch and file comparisons, and review outcomes. Cleanup is conditional on the merge, an unchanged head, no open PR and recoverable history. It does not apply to new work.

## 已由主线保存 · Preserved on main (12)

主线保留这些分支的祖先关系。合并离线工具与反例不会启用新执行策略。Use the commit link for the exact revision. The merge preserves history and leaves default execution unchanged.

| research/… | 固定提交 / Commit | 依据 / Reason |
| --- | --- | --- |
| `cloud-astra-01-light-7121b46` | [`e5aa30fb2c2e17b5c5dd0a9f26d3ee68c2b991a8`](https://github.com/XueNianOfficial/OpenSkydive/commit/e5aa30fb2c2e17b5c5dd0a9f26d3ee68c2b991a8) | Flow 光照与对照 / illumination controls |
| `cloud-astra-01-review-970cb26` | [`717bc15b3ed439934234f3e2a850e61ae8245b82`](https://github.com/XueNianOfficial/OpenSkydive/commit/717bc15b3ed439934234f3e2a850e61ae8245b82) | 云端独立复核 / cloud review |
| `flow-renew` | [`7121b460dcebe65a34fd28969aba036617ee3a2e`](https://github.com/XueNianOfficial/OpenSkydive/commit/7121b460dcebe65a34fd28969aba036617ee3a2e) | Flow 稀疏视觉记忆 / sparse visual memory |
| `flow-retrieval` | [`9dba578b9c3cc5ac4b3a2258cc03080a52438d73`](https://github.com/XueNianOfficial/OpenSkydive/commit/9dba578b9c3cc5ac4b3a2258cc03080a52438d73) | 换位后的视觉检索 / target retrieval |
| `gpt62-03-source-edge-main-970cb26` | [`d6b1a12be8f4dbe6146c761a9ecb4188fc756544`](https://github.com/XueNianOfficial/OpenSkydive/commit/d6b1a12be8f4dbe6146c761a9ecb4188fc756544) | 来源事件记账 / source-edge accounting |
| `gpt62-05-causal-dispatch-audit-main-2d5ffe5` | [`5b4bd897ec0caaeed28fb6477403167f1d5525af`](https://github.com/XueNianOfficial/OpenSkydive/commit/5b4bd897ec0caaeed28fb6477403167f1d5525af) | 过期弃权校验 / stale abstention |
| `gpt62-05-causal-dispatch-headless-2d5ffe5` | [`43943c55e30ccf142d43bd969193321a604467de`](https://github.com/XueNianOfficial/OpenSkydive/commit/43943c55e30ccf142d43bd969193321a604467de) | C1 隔离浏览器 / isolated controls |
| `gpt62-05-causal-dispatch-live-adapter-2d5ffe5` | [`2fd0380d49d1829ed6bfa7c74c27a605d73da15b`](https://github.com/XueNianOfficial/OpenSkydive/commit/2fd0380d49d1829ed6bfa7c74c27a605d73da15b) | 虚拟协程适配器 / virtual adapter |
| `gpt62-06-ast-origin-expansion-6ebf44e` | [`372a213b7f953f9524d6b6b325ae3d3969d5846d`](https://github.com/XueNianOfficial/OpenSkydive/commit/372a213b7f953f9524d6b6b325ae3d3969d5846d) | 历史来源与展开 / origin checks |
| `gpt62-07-mdeberta-pilot-schema-amend-main-7465d9e` | [`4f08a837f4cea9aaf14f8edea3568b2da82fde46`](https://github.com/XueNianOfficial/OpenSkydive/commit/4f08a837f4cea9aaf14f8edea3568b2da82fde46) | mDeBERTa 负结果 / pilot failure |
| `gpt62-07-pretrained-nli-main-944fa7d` | [`d0755d836bb883d4c63ec802d3e3757c1ea489a7`](https://github.com/XueNianOfficial/OpenSkydive/commit/d0755d836bb883d4c63ec802d3e3757c1ea489a7) | MiniLM 负结果 / preflight failure |
| `gpt62-07-transaction-ast-main-5c06cd8` | [`6ebf44ecbe295834310e16a107819efa040073b8`](https://github.com/XueNianOfficial/OpenSkydive/commit/6ebf44ecbe295834310e16a107819efa040073b8) | 事务嵌套顺序 / transaction ordering |

## 标签归档 · Tagged history (11)

这些分支包含不同的提交历史。标签由 `archive/2026-12-29/` 加下表第一列组成，替换原来的 `research/`。部分补丁已吸收，暂停或失败的工作保留独立历史。[CWP1 复盘](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8117621741)记录了没有获得有效评分的原因和未知项。

Each tag replaces the `research/` prefix with `archive/2026-12-29/`. Equivalent patches, superseded baselines and failed attempts retain their original commit IDs. An archive tag does not qualify a candidate for deployment.

| research/… | 固定提交 / Commit | 依据 / Reason |
| --- | --- | --- |
| `duplex-stage15-checkpoint-20261226` | [`9d5f70753b5b83642c0891320e2fab1aed2de835`](https://github.com/XueNianOfficial/OpenSkydive/commit/9d5f70753b5b83642c0891320e2fab1aed2de835) | 已暂停的第十五阶段快照 / paused checkpoint |
| `gpt62-03-relay-priority-20261226` | [`2c67b2d86c8284cda34bf04a7937c9b9a124afd1`](https://github.com/XueNianOfficial/OpenSkydive/commit/2c67b2d86c8284cda34bf04a7937c9b9a124afd1) | 优先区域补丁等效 / equivalent ROI changes |
| `gpt62-04-publication-contract-main-a50cacc` | [`8dc47ba9d336fe020fc0f5a15b158c59560b2aa3`](https://github.com/XueNianOfficial/OpenSkydive/commit/8dc47ba9d336fe020fc0f5a15b158c59560b2aa3) | 发布契约补丁等效 / equivalent publication changes |
| `gpt62-04-verified-memory-20261226` | [`321d21465fcd83f6f4519f17b66f589fa63c8b14`](https://github.com/XueNianOfficial/OpenSkydive/commit/321d21465fcd83f6f4519f17b66f589fa63c8b14) | 记忆回执补丁等效 / equivalent receipt changes |
| `gpt62-05-paired-audit-20261226` | [`ed9904d124609a4f73ec994fef0f688434c8d117`](https://github.com/XueNianOfficial/OpenSkydive/commit/ed9904d124609a4f73ec994fef0f688434c8d117) | 冻结快照上的配对审计增量已覆盖 / paired audit carried over |
| `gpt62-06-device-overlap-20261226` | [`1fb2ed89ac5895f40a097e43f6706d138ac01d1c`](https://github.com/XueNianOfficial/OpenSkydive/commit/1fb2ed89ac5895f40a097e43f6706d138ac01d1c) | 旧基线上的设备重叠增量已覆盖 / overlap audit carried over |
| `gpt62-07-ast-qwen-matched-main-2d5ffe5` | [`a16a6711c0186a43324362d6556a5198b0293413`](https://github.com/XueNianOfficial/OpenSkydive/commit/a16a6711c0186a43324362d6556a5198b0293413) | 资源预检未通过 / resource preflight failed |
| `gpt62-07-compact-wire-prereg-main-ce197df` | [`d4bf68760cc36e8bfc27ab8993605739104d7132`](https://github.com/XueNianOfficial/OpenSkydive/commit/d4bf68760cc36e8bfc27ab8993605739104d7132) | CWP1 候选，无有效评分 / unscored candidate |
| `gpt62-07-cwp1-prereg-reason-reachability-ce197df` | [`cbcf4b821ef6d0aa47cf094a3f1eca5be821c16b`](https://github.com/XueNianOfficial/OpenSkydive/commit/cbcf4b821ef6d0aa47cf094a3f1eca5be821c16b) | CWP1 冻结方案 / frozen protocol |
| `gpt62-07-factorized-verifier-main-3423c85` | [`aa74d7287264f257000f698303e77647a7bcb4db`](https://github.com/XueNianOfficial/OpenSkydive/commit/aa74d7287264f257000f698303e77647a7bcb4db) | 因子化验证器盲测未过 / failed verifier |
| `gpt62-07-language-intent-20261226` | [`e03b3daa38614ee110008c8c2550b71a360ea6e8`](https://github.com/XueNianOfficial/OpenSkydive/commit/e03b3daa38614ee110008c8c2550b71a360ea6e8) | 旧语言试验已由后续实现覆盖 / language line superseded |

## 继续保留 · Still in use (5)

| research/… | 固定提交 / Commit | 依据 / Reason |
| --- | --- | --- |
| `duplex-relay-gpu` | [`ccc925a14383a017270b40b8425a9a5cca0a7ef5`](https://github.com/XueNianOfficial/OpenSkydive/commit/ccc925a14383a017270b40b8425a9a5cca0a7ef5) | 历史已合入，本地在用 / integrated, active local worktree |
| `gpt62-05-causal-ack-bounds-prereg-20261227` | [`58d5e49157dc793de74e901bc0064aa8bfbc7474`](https://github.com/XueNianOfficial/OpenSkydive/commit/58d5e49157dc793de74e901bc0064aa8bfbc7474) | C1b 时限设计待审 / open bounds design |
| `relay-check-forward` | [`92d7d3b20dafa049f052c0a732e507a1ee01fe75`](https://github.com/XueNianOfficial/OpenSkydive/commit/92d7d3b20dafa049f052c0a732e507a1ee01fe75) | 中断后的采集研究 / incomplete capture follow-up |
| `relay-receipt-visibility` | [`a424625c95c07da26d7c086d5e025bf988b4ffc3`](https://github.com/XueNianOfficial/OpenSkydive/commit/a424625c95c07da26d7c086d5e025bf988b4ffc3) | 回执可见性方案 / open receipt design |
| `relay-session-wait` | [`4a5bf6aadfaeb9fb6411ebcbbfae04c9799543e1`](https://github.com/XueNianOfficial/OpenSkydive/commit/4a5bf6aadfaeb9fb6411ebcbbfae04c9799543e1) | 交接后续，部分已入主线 / follow-up after partial integration |

## 恢复一个快照 · Recover a snapshot

在干净的克隆中执行。下例只创建本地分支。已合入主线的快照可直接按表中提交号恢复。Run from a clean clone. This creates a local branch only. For a merged snapshot use the full commit ID directly.

```sh
git fetch origin tag archive/2026-12-29/duplex-stage15-checkpoint-20261226
git rev-parse archive/2026-12-29/duplex-stage15-checkpoint-20261226
git switch -c review/stage15 9d5f70753b5b83642c0891320e2fab1aed2de835
```

对比第二条命令与表中提交号，再切换分支。历史协议可能引用当时的分支名、环境或未发布的凭据，按提交阅读。Verify the printed ID against the table before switching. Old protocols refer to their original environment and may require local evidence.
