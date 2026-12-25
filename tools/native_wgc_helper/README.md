# Optional exact-owned-window WGC bridge (offline prototype)

This adapter is **not wired into any existing runtime or collector**. No actual
Windows Graphics Capture session has been opened in this revision. The API-only
probe and mocked state/provider tests are deliberately separate from future
authorized native execution.

## Local build, no dependency installation

On the designated Windows machine, run `tools/native_wgc_helper/build.ps1` with
the installed x64 MSVC/Windows SDK. It builds only on CPU, without /MP, into
`artifacts/duplex/wgc_owned_bridge/openskydive_wgc_owned.exe`, an ignored artifact
directory. The local SDK is 10.0.26100.0 and the VS18 MSVC toolset is 14.52.37025.
The installed compiler rejects the C++17 SDK's deprecated experimental coroutine
header, so the script uses the supported C++20 mode. Record the resulting hash. The verified local build SHA256 was `b65b0de36fa539ff96d362d5314732a57ebb51d96c8e57ab9bad3ac82bcddf96`.

The Python `api_probe(path, expected_sha256)` helper invokes only `--probe` on
the hash-pinned executable. That mode checks WinRT API metadata and
IGraphicsCaptureItemInterop activation-factory availability; it does **not**
call CreateForWindow, create a D3D device, frame pool, or start a session.

## Intended future scope, deliberately not enabled

- A separately owned single-window Tk renderer may explicitly arm one direct
  child helper via `OwnedWgcProvider(..., allow_native_capture=True)` only after
  a fresh authorization and the existing targeted-only passive guard is live.
- C++ verifies its actual direct parent PID, retained process handle and
  creation-time FILETIME, session ID, challenge token, exact root HWND and
  owner PID/TID, 960×624 borderless client geometry, descendant identities,
  foreground-independent occlusion stack and unchanged session input tick.
  No arbitrary target changes, monitor capture, picker, fallback, global input,
  foreground force, elevation or capture-border settings.
- The helper accepts a bounded immutable ARM message, then only authenticated
  CAPTURE requests (maximum 16). A valid CAPTURE validates the time budget
  before creating a capture item/device/session. WGC uses CreateForWindow,
  FreeThreaded capacity 2 and bounded latest-frame drain; each session is
  closed before returning the frame, with **no capture between READY requests**.
  This favors safety over streaming/low startup latency in this prototype.
- Parent perf_counter/QPC 100 ns timebase is bracket-calibrated. Frame
  SystemRelativeTime must be at or after READY. Python owns the child process
  handle and uses one bounded transaction at a time; any timeout, stale frame,
  changed ownership/input/occlusion, size mismatch or wrong visual witness
  closes the provider, with no retries/fallback.
- The actual raw 960×624 owned RGB frame must decode the exact 24 px top
  witness declared by the immutable READY. Only the remaining 960×600 content
  is supplied as localization pixels; the marker stays separate for auditing.
  Changes in size, non-client margins, protected/blank content or compositor
  behavior may cause a safe rejection. No heuristic resizing/marker search.

## Remaining limitations

- No real WGC frame, capture consent/indicator, D3D11 device or system-level
  behavior has been exercised. Build/API availability are not evidence of actual
  native capture, autonomous actions, latency, GPU stability or training benefit.
- The actual WGC session path uses hardware D3D11 and readback; it must be
  separately authorized and tested under the machine's current stability limits.
  The child watchdog is owned-process bounded; kernel-level driver stalls are
  not preventable by user-space timeout code.
- QPC and marker checks reject stale/ambiguous frames but cannot prove general
  desktop perception. This is one owned passive test renderer, not a general
  desktop capture or action system.


## Verified offline status

- All five API metadata/activation-factory checks true on the reviewed local binary, exit 0, no capture item/device created.
- 25 mocked/source tests pass, including duplicate/out-of-order READY, strictly increasing frame QPC, concurrent ARM/close, exact child cleanup and actual witness crop.
- Provider metadata binds run/session, binary hash, owner attestation, READY generation/digest, QPC and actual full/content/witness hashes. No file hash is claimed until a separate WGC writer persists a file.
- Evidence: `research/duplex_wgc_offline_probe.json`.

The provider assigns the exact helper Popen process handle to a new unnamed non-inheritable Job Object with only KILL_ON_JOB_CLOSE before sending ARM. If the existing Windows sandbox refuses job assignment, the exact child exits without a capture session. Collector hard-exit closes its job handle at OS level. The single approved non-GUI Windows API smoke assigned an exact disposable sleeping direct child and job closure terminated it in 0.239 ms, with no WGC/GPU/UI. This does not demonstrate WGC capture stability.


## Separate strict-QPC emission candidate (offline)

The original reviewed helper remains intact at `artifacts/duplex/wgc_owned_bridge/openskydive_wgc_owned.exe`, SHA-256 `b65b0de36fa539ff96d362d5314732a57ebb51d96c8e57ab9bad3ac82bcddf96`. To build the optional strict candidate with the existing compiler, use `tools/native_wgc_helper/build.ps1 -StrictQpcCandidate`. This passes `OPENSKYDIVE_WGC_STRICT_QPC_EMISSION=1`, writes a distinct ignored directory `artifacts/duplex/wgc_owned_bridge_strict_qpc_v1`, and refuses to overwrite an existing candidate executable. The verified local candidate SHA-256 is `f43c420741f2a8dc031e64455e295635540989e1cc6d0b9b03b5968e74e5fcd7`; the old binary hash was rechecked unchanged. The compile also executes only a pure C++ integer policy test (4,096 cases), not the native helper. A separate independent hash-pinned `--probe` passed all five API checks, without a device/capture item/session.

The strict candidate aligns helper emission to Python's existing bound `ready<=stamp<=end` and `ready<=begin<=end`. It discards a `stamp>end` frame after closing the frame/readback; no pixel, FRAME, timestamp adjustment or ACK is emitted for that candidate. It may inspect a subsequent fresh frame only within the original same capture deadline. It does not restart the scene/session, extend the deadline, clamp timestamps, wait to relabel capture end, or loosen Python's original checks. A timeout after future-frame discards can return a fixed numeric `ERROR WGC strict_future_frame_timeout ...`; Python validates/records that reject-only event separately. The parent's exact transaction timeout may win the race and prevent receipt of that helper error, in which case the run still fails closed with an unresolved generic timeout. Successful FRAME protocol carries no prior discard count, so a future successful strict run alone would not prove a discard occurred or establish the historical failure cause.

No strict candidate live WGC capture has been performed. The historical four-scene original-helper diagnostic is frozen separately, exact scene specs from the failed 16-scene plan, not a training dataset. A native experiment still requires fresh explicit authorization, health/idle preflight, exact helper hash/owner/Job Object and independent guard review.
