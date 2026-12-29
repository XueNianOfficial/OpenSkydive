# Ubuntu V2 complete trajectories

[中文](DESKTOP_CONTINUITY.md) · [V1 data rules](DESKTOP_DATA.md) · [Reconstruct V1](DESKTOP_REPRODUCTION.md) · [Policy scaling](../docs/desktop-scale.en.md)

V2 keeps whole demonstrations from step zero through termination. Use it to count which targets have a given number of prior actions. Step order carries no reliable physical clock. Offline labels cannot establish task completion on a live desktop.

The OpenCUA team released [this AgentNet revision](https://huggingface.co/datasets/xlangai/AgentNet/tree/d76ee50a63fad81cfdbe576416757d7c2091ed50) under MIT. We selected tasks, converted action labels, letterboxed images and regrouped demonstrations. The repository includes methods and synthetic tests only. Screens and cleaned instructions may still contain sensitive details. Keep data, per-row fingerprints, manifests, reports and outputs in a private local directory.

## Which targets survive?

The original import started with 5,000 demonstrations and 82,448 steps. Before image verification, 3,899 candidates covered 62,197 steps. Verification, component quarantine and partitioning retained 3,120 demonstrations with 49,348 steps.

| Partition | Trajectories | Components | Target rows |
| --- | ---: | ---: | ---: |
| Train | 2,182 | 1,594 | 34,439 |
| Development | 469 | 345 | 7,381 |
| Test | 469 | 344 | 7,528 |

1. [Selection](../openskydive/desktop_continuity/selection.py) requires a unique trajectory ID, consecutive zero-based indices, actions accepted by the AST allowlist, a single final stop and globally unique UUID PNG names. Reject a whole source on any V1 overlap in ID, normalized original or cleaned task keys, including crosswise matches. Preflight counts outcome, correctness and redundancy fields for description only. Selection and prediction ignore them. No corpus action is executed.
2. [Image checks](../openskydive/desktop_continuity/images.py) verify sizes and SHA-256 for 14 volumes, ZIP64 directory and local headers, DEFLATE bounds and ZIP/PNG checksums. Accept non-interlaced RGB8 and fully opaque RGBA8 with stable dimensions throughout each trajectory. PNG dimensions do not establish physical display resolution.
3. [Grouping](../openskydive/desktop_continuity/isolation.py) connects task keys, identical RGB and near duplicates. A near match needs 128-bit horizontal dHash distance ≤ 3 and a 48×28 grayscale thumbnail with mean absolute difference ≤ 0.75 and maximum ≤ 24 on the 0–255 scale. Quarantine the whole component for conflicting actions or coordinates on identical RGB, an old RGB digest match or an old dHash hit. V1 supplies fingerprints only, so the last case remains unresolved without grayscale evidence. Inspect large components caused by common backgrounds.
4. [Partitioning](../openskydive/desktop_continuity/partition.py) targets 70% / 15% / 15% by source count within lengths 1–8, 9–16, 17–32 and 33+ using seed `desktop/20261228/ubuntu/v2`. Components stay intact. Reserve test manifests for independent evaluation after freezing the model. Scaling uses train and development only.

## Offline checks

Use the repository root and a Python 3.12 environment with project, `desktop` and test dependencies installed. NumPy and OpenCV handle matrices and images. Pillow independently checks selected PNGs. The following tests use generated cases without a GPU or downloads.

```powershell
python -B -m pytest -q tests/test_continuity_preflight.py tests/test_desktop_continuity_sources.py tests/test_desktop_continuity_groups.py tests/test_desktop_continuity_pipeline.py
```

For real inputs, rebuild the private [V1 study](DESKTOP_REPRODUCTION.md) first and retain these files under its root.

- `sources/agentnet/meta_data_merged.jsonl`, `data-reports/working-set.json` and `processed/agentnet/chunks/rows.jsonl`. The last file contains 59,743 pre-split candidates in original order. Only the canonical hash prefix within the first 350 bytes of each row is matched. The final 59,607 rows cannot replace this input.
- For both `agentnet` and `video`, retain `processed/<dataset>/frame-hashes.txt` and `data-reports/<dataset>-dhash128.txt`.
- Place the pinned Ubuntu annotations at `sources/agentnet-continuity/agentnet_ubuntu_5k.jsonl`. Preparation also requires `images.z01` through `images.z13` and `images.zip` under the adjacent `ubuntu_images/` directory. These total 73,520,638,209 bytes. Reserve additional space for staged and published matrices.

The [portable preflight](../tools/desktop_continuity_preflight.py) adapts the original script (SHA-256 `8c08ec91e353fcc785bd2609e062782d7cb2085855e6ae3adfac9fb3ad3d8bc3`) with an explicit root and [pinned digests](../openskydive/desktop_continuity/provenance.py). Storage estimates reconstruct the initial inventory of V1 z01, z02, z09, z17 and the final ZIP, with no Ubuntu volumes. They do not query today's cache. The output uses UTF-8 without BOM and Windows CRLF through the last line. It creates `continuity/continuity-v1.json` only on matching the original SHA-256 `9268f2ab780ac2fa50e716109fbdfdea690d4ae991cf32c6ecb32975b2dfdbc9`. Skip generation if a verified original exists. Only synthetic inputs have exercised this port. Regeneration from the real corpus remains unverified. On mismatch investigate the inputs and versions, keeping the original lock intact.

```powershell
$Root = '../desktop-study-v1'
python -B -m tools.desktop_continuity_preflight --root $Root
if ($LASTEXITCODE) { throw 'preflight failed' }
python -B -m openskydive.desktop_continuity prepare $Root --jobs 4
```

After preparation succeeds, review `decode`, `components.quarantine` and the largest components by rows and sources in `continuity/v2/data-reports/prepared.json`. Preserve unresolved matches and large groups for review. Exclude `stage/` from training because it contains quarantined examples. Once grouping is accepted, materialize the local splits and audit them.

```powershell
python -B -m openskydive.desktop_continuity publish $Root
if ($LASTEXITCODE) { throw 'local publication failed' }
python -B -m openskydive.desktop_continuity audit $Root
```

Check that `audit.json` in the same reports directory has `passed=true`, that `published_sha256` matches `published.json` and that legacy and cross-component matches are zero. The audit checks image fingerprints, labels, histories and padding for every row. It independently decodes the first frame in each partition and PNGs with IDs starting in 00.

## Reading a row

Under `continuity/v2/processed/agentnet/`, use a partition JSONL's global `index` to read the read-only `frames.npy` (uint8 NHWC, 224×384 RGB). Trajectories are contiguous. The first step has `previous_index=-1`. Later steps reference only the adjacent predecessor from the same source. All have `time_valid=false`. Exclude sources, groups, indices and step numbers from model inputs.

- `source_size=[W,H]` and `box=[left,top,w,h]` describe the PNG and content area. Map normalized source point (u,v) to `[(left+w*u)/384,(top+h*v)/224]`. Missing coordinates have `xy_valid=false`. Empty instructions have `instruction_valid=false`.
- Top-level actions and coordinates are targets. Chronological `history` retains the latest 32 strictly prior action classes, coordinates and validity flags. Scaling uses the latest eight. Inputs exclude current action descriptions, future images, reflections, key names and typed content.
- `partitions.<split>.available_history.<K>` reports targets for histories of 0–32 steps. Length L contributes max(0, L−K) distinct targets. Compare lengths on common targets with matched update and image budgets, pairing by component.
