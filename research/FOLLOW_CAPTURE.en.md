# Does faster frame delivery preserve identity through motion?

[中文](FOLLOW_CAPTURE.md) · [Design](FOLLOW_DESIGN.en.md) · [Previous Flow measurements](FLOW.en.md)

1 January 2027. Our existing Flow study measured screenshots, screencasts, canvas video and direct access on a headless page. With four threads, median video delivery was 6.11 ms and P95 from a window change to the first correct classification was 36.97 ms. The task used 12 window classes. This study asks whether the controller retains evidence through motion before it knows which object will matter, then acts correctly on the answer.

## Three input paths

Capture only a canvas drawn by our program in an isolated browser. The page requests no monitor, camera or microphone access. Match scenes, schedules and output sizes. Balance the order of capture methods across base scenes and check capabilities before running.

| Route | Purpose | Keep separate |
| --- | --- | --- |
| Browser PNG screenshot | Reference with page compositing and lossless encoding | Request, reception, decoding, cropping and resizing |
| Direct canvas read | Pixel access available to the page owner | Readback, transfer, copy and host availability |
| Canvas video track | Deliver frames without encoding a PNG on each request | Request, video timestamp, readback, format, color changes and drops |

Control video sampling with [captureStream(0)](https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/captureStream) and [requestFrame](https://developer.mozilla.org/en-US/docs/Web/API/CanvasCaptureMediaStreamTrack/requestFrame). The context exposing [MediaStreamTrackProcessor](https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrackProcessor) depends on the browser. Record whether the main thread or a dedicated worker handled the stream. [VideoFrame.copyTo](https://developer.mozilla.org/en-US/docs/Web/API/VideoFrame/copyTo) copies pixels. Removing PNG encoding can still leave readback, color conversion and transfer costs. Report unsupported capabilities.

## Separate pixel changes from missing evidence

**Did the image change?** A separate strip supplies a source frame number and checksum to the judge. It encodes no path, group, request or answer. Crop it fully out of the policy's 384×224 RGB view. Match the visible area and clock semantics. On a stationary scene check dimensions, color, stride and orientation. During motion compare pixels against the same source frame and check cue visibility. Determine whether capture changes decisions even with complete input.

**Did the evidence arrive in time?** Record when the source submits a drawing, then sampling, receipt, policy entry, proposal, input, page reception and attributable result. Count repeated and skipped source numbers. Never replace a missing disambiguating frame with the original. Replay at the measured delivery times and separately apply the same drop pattern to the original frames. This helps separate image differences from observation gaps. Submitting a draw does not establish display emission, and an application event alone cannot establish a correct document.

[VideoFrame.timestamp](https://developer.mozilla.org/en-US/docs/Web/API/VideoFrame/timestamp) is in microseconds. Video, page and host clocks may have different origins. Preserve all three, estimate offsets and record the round-trip interval. Report only within-clock deltas when synchronization is unreliable.

## Minimum report

Keep scheduled denominators for frame coverage, repeats, drops, visible cues, abstention, wrong choices, success and all-correct groups. Report median, P95 and maximum age at receipt, capture to eligible action, and request to verified document. Count missing results, late results and inadequate evidence separately. The 30 ms target applies to the local path. The still-image bound applies only to inputs verified to match, including action history. Report wall-clock trials separately.

These tests cover a canvas under our control. They do not measure Windows desktop capture, direct GPU surface sharing or performance in human-operated applications. A separate protocol will fix hardware, splits, model selection and sample counts.
