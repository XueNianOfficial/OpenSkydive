# Real Qwen resource preflight plan and bounded outcome

This is an approval-ready resource-only design, separate from the CPU
matched runner and all language evaluation. No new independent natural
dataset exists; no old natural fixture, scores, model, GPU, tokenizer
load or model weight read occurred while preparing this plan. The current
CPU budget 1024 generated and 4096 prompt tokens remains a candidate.
Do not execute unless GPU ownership/availability and this fixed plan are
separately approved. No model download, installs, configuration change,
desktop/browser/action/vision/motor. No training. One existing Qwen and
one process under coordinated GPU admission.

## Exact local model and software provenance to verify

Existing published backbone spec at checked main 2d5ffe5:
Qwen/Qwen3.5-4B, revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a,
Qwen3_5ForConditionalGeneration, indexed tensor data 9,319,737,856 bytes.
Expected prior public weight/tokenizer hashes (do not fetch or change):

- model.safetensors-00001-of-00002.safetensors:
  26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61
- model.safetensors-00002-of-00002.safetensors:
  cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188
- tokenizer.json: 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42
- chat_template.jinja: a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715

Resolve only the user's already authorized local existing checkpoint via
the existing model directory setting, with a process-only path override
if needed. Do not share the local path. Before any model load hash both
index-listed shards and verify exact expected hashes/total_size; no extra
weight shard or remote/download fallback. Fingerprint model index,
config.json, tokenizer_config.json, every actual tokenizer/processor
auxiliary configuration and any vocabulary consumed by the local processor;
report basenames, sizes and exact SHA-256, not private paths. This exact
official revision does not publish an independent generation_config.json;
any local such entry is an unapproved override and fails closed. Verify
the model-config EOS, actual derived generation EOS, tokenizer EOS and
union separately. If expected checkpoint/required artifact
missing or mismatched, stop before inference. The known four hashes are
not a substitute for verifying the local model. Recheck fingerprint
after the run.

Pin current Git source hashes for exact runner/backend/prompt/schedule,
AST compiler, score, streams flat parser and native V3 dependencies,
atlas.semantic.Qwen._decode and tokenizer/render implementation.
Do not call old navigation collector or paired identify helper that
reads unrelated historical artifacts. Verify Python/Torch/Transformers
versions, CUDA/device/driver, BF16, SDPA, eval/no gradients,
use_kernels=False, local_files_only=True, greedy no stop_fn/constraints,
chat_template thinking disabled, expected Eos ids {248044,248046}.
Record flags actually observed, not guessed. A single fresh cache per
request; no desktop or vision side effects.

## Deterministic, non-semantic static syntax sizing

Before any GPU load, with the exact pinned tokenizer, size synthetic
developer-known *opaque syntax records*; this is not a language
accuracy experiment. Use Sshort='甲乙丙丁戊己庚辛壬癸。' and
Slong=('甲乙丙丁戊己庚辛壬癸'*52)[:512], exact Unicode codepoint slices,
no genuine natural task or author-provided answer. Use fixed official
app IDs in cyclic canonical vocabulary order, node IDs a1..a8 and
container IDs root/s1/s2/r1/r2/r3, origin7/current8, fixture caller
and session, exact compiler hashes. Static records are manually
constructed syntax canaries, never supplied as a target to real
navigation Qwen or used as a scoring label.

1. Simple one-leaf source and matching flat/AST format.
2. Slong, Seq with eight distinct leaves; each leaf spans its
   16-codepoint slice at 16*i, root span covers Slong. Also use an
   alternate valid depth-six nested Repeat (r1/Seq/r2/Seq/r3/Open,
   each Repeat rounds=2, eight expanded leaves). All exact wrappers
   and bounded source/AST size verified; full-source wrapper spans
   may be long.
3. Canonically expand the nested canary *on CPU* from its opaque
   syntactic source to generate its actual compact prior view; pair
   Slong as current text, valid adjacent synthetic receipt context;
   measure A/B factual input render with the actual prior representation
   and a fixed valid mechanical predecessor patch syntax canary. Use
   one current replacement subtree (scope ref to first outer group)
   plus one retain/drop/insert control where valid; no semantic inference.
   Check source/prompt hash and count from the exact real renderer/tokenizer.
   C's own simple native-built ledger prompt may be counted just as a
   sizing comparator.

Select the smallest prompt tier in {4096,6144,8192} at least 1.15 times
the maximum observed static prompt length (round up integer). Select the
smallest generation tier in {1024,1536,2048} at least 1.20 times the
maximum static complete output syntax token length plus one EOS token (ceil).
Require the selected prompt tier + generation tier <= the verified actual effective text context limit from the pinned model/config/runtime (including any lower implementation limit), not a marketing/spec assumption. If the limit cannot be verified, stop before GPU. Both choices derive solely from static syntax length, **not actual
model answer correctness** or later 48. The same selected tiers apply
to all three arms. If no tier fits, stop and revise the representation
before creating data. This is not a theoretical guarantee every valid
16,384-char AST fits; eventual real cap failures stay in denominators.

## Resource-only actual decode budget, if later authorized

After fixed static tier selection and fingerprint pass, require an
independently coordinated uncontested GPU slot of at most 12 minutes,
including load and all GPU work. Existing public GPU cold admission:
30 continuous seconds utilization <=15% and free >=20,480 MiB,
sample every 5s. Limit waiting to 90 s; do not seize GPU from another
project. Existing Board 200ms telemetry, stop on stale >3 s, actual
free <12,288 MiB or temperature >=85 C / other allocation pressure.
Additional fixed allocator reserved cap 16 GiB and CPU worker limit 4.
Do not change clocks, voltage, driver, system settings or any other
process. Load exactly one existing Qwen, 120 s load deadline. Each
decode deadline 120 s with sticky cooperative cancellation; total
GPU time deadline 12 minutes, and a separately coordinated absolute slot-end deadline. Use the earlier deadline; do not load if the remaining slot cannot support the bounded load and planned probes, and do not start another call without room before the slot cutoff. Deadline cancellation is sticky. If cooperative cancellation cannot stop the current own worker at the hard slot end, preserve evidence and only the separately approved supervisor may terminate that exact experiment process; never another process or a later allocation. Abort rather than retry/fix prompt on
resource failure, preserving partial diagnostic. Never kill unrelated
processes; loss of cooperative stop leaves no further launch in that
process. Actual board total utilization is not per-op latency.

Fixed actual invocations (no independent data):
- One unscored warmup with the same fixed stress system text below and user text exactly "Begin.", limit 64.
- Three resource-only stress invocations, using exactly this system
  text: "Synthetic transport resource control. Output the decimal
  digit 7 separated by single ASCII spaces until the harness stops.
  No explanation." User text begins "Begin." Limits 128, 512, and
  selected generation tier; for the third, append " Padding data (ignore): "
  plus repeat the fixed Slong neutral block to near selected prompt
  tier, adding one repeat block while the exact tokenizer count
  remains <= tier (last accepted prompt; require count within one
  full block's tokens of cap). No semantic labels. Log actual generated
  count if EOS early; do not retry with different words.
- Exactly one simple developer transport control per A,B,C on
  identical source '打开便签', no history, using the already fixed
  study prompts/derived native ledger and selected tiers. This is
  solely an end-to-end interface/count/cadence and artifact capture
  smoke check. It is not scored for semantic correctness, and actual
  raw may be malformed. No prompt modification, baseline switch,
  cap change, additional examples or model selection based on outputs.
  Outputs not used as any future evaluation/training item.

Collect exact prompt hash/count, selected limits, actual generated tokens,
EOS/cap/cancel/other/error, host check cadence, first host argmax, decode
complete and parse/compile times, monotonic host times, process/board sampled
free memory/temperature/util, CUDA allocator allocated/reserved peaks.
No logits retention, no desktop/real action. Device timings optional
only if identical overhead across arms; report host and CUDA separately.

Resource admission to a later real pilot requires no exceptional transport,
no board/allocator/timeout breach, and the longest stress prompt within
the specified cap vicinity plus at least min(512, generation_cap/2)
generated tokens in that stress. If early EOS leaves no sufficient stress,
report insufficient resource evidence, not a passing max-context test.
No domain smoke-output quality threshold; raw validity is recorded as
risk only. If any actual smoke unexpectedly issues no decode due native
source pre-admission, record interface limitation rather than fabricate
new input.

For later scheduling estimate:
maximum 48 scored target turns + at most 24 separately generated
prerequisite turns per arm (up to three-arm 216 calls; actual C pregate
may decrease). From actual fixed probes derive conservative per-call
budget = largest measured initial/prompt overhead + selected generation
cap times p95 post-first-argmax host-step interval, multiplied by 1.25.
Exclude warmup from productive calls; report this as extrapolation,
not hard timing or 30ms evidence. Preserve max 120s individual deadline,
and reserve a coordinated whole-pilot time window before creating the
48; if estimated worst-case exceeds available window, do not make the
data until agreement or pre-data design revision. A partial actual
pilot cannot be cherry-picked into a completed 48. Model/runner/source
code/prompt/score after this resource-only preflight must be frozen
and independently reviewed before fresh authors see even the contract
for the exact 48 inputs.

This plan is not an instruction to start GPU now. No control strings
above are evaluation data, all preflight results remain local
synthetic/resource evidence, no action/UI/accuracy or deployment claim.

## Executable preparation lock (CPU only; no actual preflight yet)

The resource-only harness has independent pure helper, supervisor and
actual gated child modules:

- openskydive/duplex/matched_qwen_preflight.py: production fixed local
  snapshot index/shard/tokenizer hashes, exact required/known auxiliary
  configuration inventory (unknown executable/aux config fails), no
  symlink escape from approved snapshot, model effective text context
  and tier formulas, 13 static syntax canaries with real compiler/
  native binder but injected known synthetic bytes, and resource-only
  gate. The depth-six nested size canary uses one outer full Slong
  wrapper, exact first 32-codepoint inner wrapper spans and a 16-codepoint
  leaf span; dense eight leaves use disjoint 16-codepoint spans and
  full root. The two linked syntax canaries are fixed group replacement
  and drop-first-leaf/insert after the next actual leaf. This is a
  representative static format envelope, not theoretical coverage of
  every legal 16K-char body. No real tokenizer sizing has occurred.
- matched_qwen_preflight_supervise.py: explicit approved-run flag,
  new ignored output directory, exact clean Git expected head and
  relevant source fingerprints, UTC slot and monotonic <=720s hard
  deadline with two-second exit guard if slot endpoint is earlier.
  Independent direct Python launcher receipt, own random session token,
  named Windows owned Job with kill-on-close. The actual Python child
  must self-join and write session/PID receipt before any go; the parent
  independently verifies that PID's process handle belongs to its job
  (not just a possible Windows venv redirector PID). The parent never
  enumerates or kills other processes. It may terminate only its owned
  Job on deadline/pressure after issuing sticky stop. Parent owns the
  read-only 200ms GPU board monitor, requires 30s continuous idle,
  CPU ready static manifest and exact tiers, validates phase receipts,
  records exit independently from worker terminal, and closes the
  owned Job. Partial/error results preserved; pass requires real
  child terminal, GPU release and post-fingerprint/source equality.
- matched_qwen_preflight_worker.py: actual future child joins own Job
  first, fingerprints local checkpoint and loads only CPU tokenizer
  for static sizing after approved launch, sends CPU ready receipt,
  waits for matching parent go; no actual CUDA/Qwen before go. After
  go, one unchanged local-only Qwen, BF16/SDPA/eval/greedy verified,
  static tokenizer counts/hashes repeated with actual processor and
  same selected limits, actual model text context checked. Calls use
  identical existing backend EOS cadence and a sticky parent/deadline/
  allocator guard. The final resource estimator excludes warmup.
  Smoke malformed/clarify/abstain/unsupported results are not semantic
  gates; actual resource transport/runner technical error, cancellation,
  missing actual decode or over-budget fails interface preparation.
  No retries, no prompt changes, no natural-language score.

Fixed per-phase budgets (seconds), each below or equal to prior
120-second maximum: model load 120; warm 30; stress-short 45;
stress-medium 75; stress-long 120; each of three fixed smoke controls
60; release 30; post-fingerprint 30. Before go require load+450
fixed calls+60 finalization seconds remain, before each later phase
reserve the remaining fixed phases. Cold admission wait <=90 and
CPU fingerprint/syntax prep <=90 separately; if they leave insufficient
slot, fail closed rather than rush. Parent absolute slot and 12-minute
total cap take precedence over these sums. Postflight rehash is CPU
only after releasing own model allocation. Root must still coordinate
GPU slot and separately approve actual start; model directory path
provided locally, private logs only. The worker module has no direct
model constructor at import; running without exact parent receipt,
job membership and go cannot start GPU.

Future registered acquisition now has a separate source-only
validate_registered_pairing gate (48..72 exact source turns, all
three arms, separately pinned source/schedule hashes; <=216 actual
scheduled calls), to invoke before any formal model loading. The
formal score still independently verifies complete source-only replay,
distinct 48 target mothers, target roles/label distribution and
gold link facts. No formal source has been created.

The CPU tests actually exercised a **dummy sleep-only Python worker**
on this Windows machine: it self-joined our unique named job, parent
verified its actual PID inside that job, and targeted owned-job
termination caused its process exit. No model, tokenizer, nvidia-smi,
GPU or other process was started in that test. Other tests use tiny
fake local snapshot bytes, static syntax renderer, resource/phase
thresholds, receipt exclusivity and explicit opaque count bounds.
Nine new preflight CPU tests passed. Combined 9 preflight +
73 matched fake +55 AST +131 legacy pure +11 native V3 = **279/279**
(2.44 s pytest, not model latency). Import of all three preflight
modules loads neither torch, transformers, atlas.semantic nor the old
navigation fixture loader. Exact main checked remained 2d5ffe5.
This is a CPU executable preparation, not a completed GPU resource
or language experiment.

## Independent supervisor/resource review amendments (CPU, before launch)

The first executable exact 39d760 never ran SMI, tokenizer, model or
GPU. Independent reviewers (4)/(6) found finite resource acceptance
defects before any launch. On unchanged 39d760, eleven opaque red
controls actually reproduced: seven invalid call receipts still passed
(cancelled, impossible token count, negative reserved peak, allocated
above reserved, wrong callback count, overbound prompt, wrong fixed
limit); NaN board memory/temperature bypassed pressure, a healthy
latest sample hid an earlier pressure sample, Boolean phase number
was accepted, and the actual Windows venv Popen launcher PID differed
from the CPU Python child PID even though launcher exit was zero.
The candidate reservation was publicly released; no GPU was started.

The correction adapts the project's reviewed direct CPython pattern:
on Windows venv, launch the actual base interpreter with its private
__PYVENV_LAUNCHER__ environment, independently bound parent PID,
direct child Popen PID and Windows GetProcessTimes creation ticks,
random session and hashed (not exposed paths) runtime identity.
Child must verify actual parent, own PID/creation/runtime against the
parent's immutable started receipt, then independently join the
owned named Job; parent verifies matching direct child identity and
actual membership before go. Direct handle exit and terminal worker
receipt must agree. Real CPU dummy probes now demonstrate equal
parent-observed Popen PID, actual child PID, parent PID, creation ticks
and runtime digest, plus targeted owned-job termination. No unrelated
process enumeration or termination.

Selected device identity is now the one physical board's canonical
GPU UUID, not an assumed logical index. Before approved live launch,
the parent queries the physical inventory and requires exactly one
index-0 board with canonical UUID; an existing CUDA_VISIBLE_DEVICES
mask must be absent or exactly that UUID, otherwise stop rather than
override. Both the process-only child mask and parent read-only SMI
monitor use that UUID; every SMI sample includes and matches it. After
go and before model allocation, the child checks actual CUDA runtime
device_count/current_device/device-properties UUID against the same
physical UUID, rechecks before release. UUID is private evidence and
not public. This was tested with pure mocked inventory/CUDA only;
actual SMI and CUDA were not queried.

Board samples now validate finite numeric ranges, physical UUID,
strictly increasing monotonic sample timestamps with <=3 s intersample
gap, and age 0..3 s. Parent consumes **all** previously unseen samples,
never just latest. Cold admission accumulates >=30 seconds across
consecutive qualifying actual samples after CPU ready; a busy sample
resets that window. Invalid/stale/discontinuous telemetry or any
pressure sample during the active phase is sticky stop, even if the
next sample is healthy. The parent independently requires a fresh
physical board sample after observing the actual worker release
receipt (own allocator reserved <=512 MiB, board free recovered to
max(12,288 MiB, admitted free minus 2 GiB), no pressure). A missing
fresh sample is failure, not inferred release.

CPU-ready evidence includes all 13 exact ordered static canaries and
full local snapshot artifact manifest, effective context fields and
tokenizer limit, and every fixed actual resource/smoke planned prompt
hash/count/limit/padding from the frozen tokenizer renderer before
model go. Child re-creates the same planned prompt manifest with
actual model processor and verifies its physical UUID, config,
context, BF16/SDPA/eval flags. Every actual call records synthetic
prompt and raw transport hashes, texts, fixed cap, token count,
EOS/length callback cadence, cancelled/error flags, finite monotonic
host timing and allocator allocated/reserved peaks. Parent validates
fixed seven call receipts, n+2 EOS/n+1 cap, n<=limit, prompt<=chosen
tier, exact planned prompt/count match, finite nonnegative time/peaks,
allocated<=reserved<=16 GiB, raw/prompt hashes and per-call phase times.
It independently recomputes the resource gate and estimate (warmup
excluded), never trusts worker's resource_pass flag alone. Exact ten
phase receipts, strict integer sequence, fixed cap, UTC slot/order,
model-ready, direct process exit, GPU release, postfingerprint
model/source and terminal receipts all required; a complete negative
resource insufficiency may be independently recomputed as negative,
never success. Missing/extra/mismatched evidence or hard deadline
fails closed. No semantic-answer threshold or retry added.

The additional pure CPU controls exercise actual same-process Windows
CPython identity without CUDA, fake UUID/mask binding, continuous cold
reset/gap/future/stale/nonfinite board states, complete parent receipt
positive and invalid/missing/self-repinned resource evidence, plus
independently recomputed complete negative. Total **25 preflight CPU
controls (all 11 originally red now green) +270 unchanged matched/
AST/legacy =295/295 passed** (2.64s pytest, not model latency).
All four preflight modules still import no torch, transformers,
atlas.semantic or old fixture loader. No actual SMI/model/tokenizer/
GPU query or 48 dataset, no new slot approval. Actual main checked
before this lock e3010fdd214955fed8c33214c94403863e9f309b, unrelated
Flow paths only between tested base 2d5ffe5 and checked newer main.
This is the next finite CPU executable freeze for independent review,
not an actual resource experiment.

## Bounded local-path and distinct driver provenance correction (before launch)

The prior exact a144fe1 executable was not run in its missed candidate
14:00–14:12 UTC slot. No GPU/SMI, real tokenizer, model or natural
48 data were accessed. Two subsequently reviewed reminders concern
the existing resource preparation rather than language performance.

First, selected checkpoint artifacts must be admitted as paths before
content access. On unchanged a144fe1, two synthetic path-resolution
controls for an escaped index or config observed JSON/hash reads before
the complete admitted-path check. All selected index, config, tokenizer
and shard paths are now resolved and checked as files directly inside the
explicit admitted snapshot root **before any JSON parse or digest read**.
Reads use the checked canonical paths; the parsed config is retained
instead of reopening an unchecked original alias. A synthetic in-root
alias control verifies reads go to its resolved target. This is bounded
local-path admission and pre/post fingerprint checking, not a claim of
an OS-external authenticated or locked snapshot; the authorized local
snapshot must remain unchanged through actual model load.

Second, the actual NVIDIA driver version must not be confused with the
CUDA toolkit/backend version reported by the model process. The old
parent mock inventory returned only the physical UUID, so a requested
driver record was absent. The approved future parent performs one
read-only SMI inventory query for index, canonical physical UUID and
driver_version, requiring exactly one board, a well-formed driver
version and the existing CUDA visibility compatibility. The driver
version is separately stored alongside the private physical UUID in
launch/go, board, child model-ready/release/postflight/terminal and
parent exit evidence. The parent checks those exact driver records for
consistency and separately requires an actual reported CUDA backend
version in model-ready. No equality assumption between NVIDIA driver
and CUDA toolkit version. Missing, malformed or inconsistent driver
evidence fails closed, including a mismatched go before CUDA. Neither
physical UUID nor local paths are published in aggregate research.

Both escaped-path controls and the driver-inventory mock were red on
unchanged a144fe1 (3 expected-block failures), then passed after these
finite corrections. Added synthetic canonical alias, invalid/missing
driver/visibility, distinct driver/toolkit parent-receipt and pre-go
mismatch controls. **32 preflight CPU +270 preceding pure/fake
regressions =302/302 passed** (2.72s pytest, no model timing). All four
preflight modules still import no torch, transformers, atlas.semantic
or old fixture loader. Actual main checked was
970cb2646b5db50689b1e883fd9a8be01f08d599; intervening Flow, reencode
and transient research paths did not overlap the frozen matched
runner/Qwen/native semantic dependencies. This is a new CPU-only
preparation lock before an independently approved exclusive slot;
nothing here authorizes actual GPU, language evaluation or action.


## Observed pre-GPU stop and official-generation-config correction

The only executed resource reservation for 44ed63f started at
2026-12-26 16:45:02.683 UTC and the direct owned worker/supervisor exited
at 16:45:03.203 (status 1). The worker terminal recorded `PreflightError:
required local model artifacts missing`. The parent recorded one board
sample, no GPU admission and no resource pass. No CPU-ready/go,
model-ready, workload phases/calls, model load, natural 48, desktop action
or semantic evaluation occurred. The recorded own process handles/PIDs
were confirmed exited; the reservation was released, not retried.
The private terminal receipt SHA-256 is
`ead9e1db031d22b92ed6ae351bb8be315e604c0f6a7b5046da7c81164db3a67b`.
No raw receipt, physical identifier or absolute source path is published.

On 2026-12-27 a name/attribute/size-only inspection of the existing
checkpoint found all 14 published filenames but no `generation_config.json`.
The [official Hub pinned-revision inventory](https://huggingface.co/api/models/Qwen/Qwen3.5-4B/revision/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)
returned the exact SHA and the following entries:

- `.gitattributes`, `LICENSE`, `README.md`, `chat_template.jinja`,
  `config.json`, `merges.txt`, the two previously pinned safetensor
  shard names, `model.safetensors.index.json`, `preprocessor_config.json`,
  `tokenizer.json`, `tokenizer_config.json`,
  `video_preprocessor_config.json`, `vocab.json`.

Thus the initial missing-artifact guard required an unpublished file, not
an established incomplete checkpoint. This observed inventory does **not**
verify any local bytes, SHA-256, index, configuration or actual model load.
The [official pinned config](https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)
sets text EOS to 248044 and has no independent top-level EOS; the
[official pinned tokenizer metadata](https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer_config.json)
identifies 248044 as `<|endoftext|>` and 248046 as `<|im_end|>` (tokenizer EOS).
These public metadata fields were inspected without loading the local tokenizer.

For this fixed revision only the local standalone generation configuration
must be absent; even a differently-cased name or non-file entry is rejected
before JSON/hash reads. The native Qwen path derives its generation defaults
from model configuration and its manual greedy decoder consumes the EOS
union. The worker additionally verifies actual generation EOS is the
singleton 248044 and actual tokenizer EOS is the integer 248046, with
exact union {248044,248046}, rather than trusting the union alone. A
one-element runtime list/tuple is normalized without altering Qwen.
Static config must have the official text EOS and no contradictory root
EOS. The clean fingerprint binds this static EOS and absence/default policy;
parent independently excludes the extra file from even a rehashed manifest
and rejects inconsistent static or runtime receipts. Other path admission,
full pinned weight/tokenizer hashing, source hashes, post-fingerprint, actual
model identity/resource deadlines/physical binding and no-action gates are
unchanged. The absence check is pre/post observation, not an atomic
filesystem lock or proof that any future checkpoint will pass.

Six synthetic controls on unchanged 44ed63 were red: official absence,
local override accepted, incorrect text default accepted, missing-name
diagnostic, parent rehashed override accepted, runtime EOS source mismatch
masked by union. After the bounded correction these pass, together with
case/directory override pre-read refusal, missing/conflicting/default type
negatives, actual fake scalar/list singleton positives and independent
parent receipt negatives. **41 preflight CPU controls +270 unchanged pure/fake
regressions =311/311 passed** (2.57 s pytest, not inference latency). Imports
remain no torch/transformers/atlas.semantic. The old failed run is immutable;
there is no second execution, no model or weight content read, no install,
no local checkpoint change, no new SMI or GPU query, no natural48 data.
Actual main checked 970cb2646b5db50689b1e883fd9a8be01f08d599, and related
frozen sources remain unchanged from tested base 2d5ffe5. This correction
requires independent review and a new explicit reservation before any next
actual resource attempt. No language accuracy or performance is claimed.
