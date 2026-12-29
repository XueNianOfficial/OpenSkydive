# Flow gain controls · protocol fixed before generating the observations

Local protocol, 2026-12-26 UTC. Base [7121b46](https://github.com/XueNianOfficial/OpenSkydive/commit/7121b460dcebe65a34fd28969aba036617ee3a2e).
No external registration is claimed. The previous [study](FLOW_GAIN.en.md)
reported that its shuffled control always fell back. The questions here are
whether a deliberately wrong correspondence can **pass** the same validity
checks, and whether a smaller region improves a target's local gain estimate
when illumination varies or nearby observations disappear.

Only synthetic uint8 RGB samples are used. There are no fonts, learned
heads, weights, screens, input events, or wall-clock measurements. The fixed
contrast threshold below is a diagnostic proxy. The study has no default
or deployment path.

## Paired conditions

- Use all 16 seeds from 140000000 through 140000015. Draw signed integers
  from −3 through 3 with NumPy PCG64, shape (4,40,8,3), dtype int16. Each
  strip is 64 pixels wide at stride 8. In **repeat**, copy strip 0's signed
  texture into all four strips. In **independent**, use the four draws in
  order. Scale the four strips by 16, 20, 25, 31 and add 128. The textures
  share seeds and the first strip.
- Coordinates start at zero, step 8, width 256, height 320. Center (128,160).
  Let u = x+4−128, v = y+4−160, d = max(|u|,|v|). The target is d < 48
  and the near ring is 48 ≤ d < 80. In the reference replace the target
  with alternating columns 128±64, equal across channels. In the current
  scene before lighting use 128±64 if enabled and 128±48 if disabled.
- Cross both availability states and both target gains g ∈ {0.75,1.00}
  with all five fields. Write b = 1.75−g, and clip t to [0,1] by C(t).
  Each channel becomes round-to-even(128 + field × (channel−128)),
  clipped to [0,255]. The target has exactly gain g throughout.
  - **uniform** uses g everywhere.
  - **step** uses g at d < 80 and b elsewhere.
  - **ramp** uses g + (b−g) × C((d−48)/64).
  - **lateral** uses g + 0.2 × sign(u) × C((|u|−48)/80).
  - **isolated** uses g in the target and 1 elsewhere. Enabled at 0.75
    and disabled at 1 should have identical observed pixels. Check all
    such pairs and report their outcomes separately.
- Independently cross five occlusions, applied to current pixels after
  lighting. **clear** does nothing. **ring_half** covers u < 0 in the near
  ring with 128. **ring_black** covers the entire near ring with 0.
  **target_half** covers u < 0 in the target with 128. **target_full**
  covers the entire target with 128. The underlying enabled bit is fixed.
- Total 16 × 2 × 2 × 2 × 5 × 5 = 3,200 observations, 64 per texture,
  field and cover. All methods use each observation. Comparisons are
  paired interventions, with 16 texture draws, not 3,200 independent trials.

## Methods fixed before scoring

Only the two pixel arrays enter inference. The estimator receives selected
grid samples and the same fixed coordinates. Never pass the light, gain,
seed, texture, cover or availability label to inference. Use the original
[pair_gain.estimate](../openskydive/flow/pair_gain.py) unchanged, including
the target exclusion, 24-edge minimum, [0.5,2] slope and 10% MAD checks.

1. **full** uses the entire grid. **ring** uses d < 80, with the estimator's
   normal target exclusion. These are the support comparison.
2. **bands** drops all rows with |v| < 48 to prevent moving any target
   samples into view during the following permutations. This is the
   matched control for all three permutations.
3. **plus** selects the current pixel at x+64 modulo 256 for each reference
   sample. **minus** selects x−64 modulo 256. The reference and coordinates
   stay fixed. There is no new rendering or artificial scaling of these
   controls. Their current pixel multisets equal bands. For repeated
   textures three adjacent strip ratios should agree, despite a wrong
   location. **shuffle** rolls the row-major current RGB triples of bands
   forward by floor(N/2)+1, without splitting any triple.
4. Keep a null edge estimate as a strict abstention. Separately record a
   backup only when the estimator rejects. Use current over reference
   pooled p95−p5 spans on the same support outside the target, linear
   percentiles, clipped ratio [0.5,2]. A zero span on either side yields
   no backup. This diagnostic backup excludes the target even in full.
5. Compute the median absolute horizontal difference over disjoint adjacent
   column pairs inside the target across rows and channels. Divide current
   by reference. A zero contrast means no target reading. With valid
   evidence predict enabled when this ratio divided by estimated gain is
   at least 0.875. No threshold tuning.

## Decision and reporting rules

Record each observation's labels, RGB digest, measured contrast ratio, support
counts, raw gain, backup when attempted, and both proxy outputs. For each
texture, field and cover report accepted gains, absolute error on accepted
estimates, errors strictly above 0.05, gains within 0.05, missing estimates,
backup coverage, correct decisions, false enables, false disables and
abstentions. Keep every condition in the relevant denominator.

- The correspondence test uses **repeat / uniform / clear**. Require bands
  to return a gain within 0.05 on ≥99% of all 64 observations. Require
  each of plus and minus to return a valid but wrong gain (error >0.05)
  on ≥90% of all 64. Also report independent and shuffle, regardless of
  sign or coverage. Test that all four arms see the same RGB multiset.
- The support comparison uses the first four fields and all covers except
  target_full, 1,024 observations per texture. In each texture require
  strict ring to beat full in count of gains within 0.05, retain ≥99% of
  full's correct proxy decisions, and add no false enables in aggregate.
  Additionally both must achieve 64/64 accurate gains and correct decisions
  under uniform / clear in each texture. Backups cannot rescue a failed
  strict comparison. Report all failures.
- Under target_full every method should abstain on the proxy even if a
  gain was accepted or recovered. Score isolated and target_full controls
  separately. Their overlap is counted once in the complete grid.
