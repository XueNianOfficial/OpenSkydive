# Feasibility Report: Replicating OpenAI Skydive

[简体中文](./FEASIBILITY.md) | English · [Project Home](./README.en.md) · [59 Sources & Evidence Bounds](./SOURCES.en.md) · [Round-1 Evaluation Design](./EVALUATION.en.md)

> [!NOTE]
> This is the project's initial scoping study (cutoff: December 21, 2026). The thirteen experimental stages built afterward are indexed below; for the current implementation, see [Stage 13 · Atlas](./research/ATLAS.en.md) and [Local Development](./DEVELOPMENT.en.md).

## Index of Subsequent Experimental Stages

| Stage | Report | Key Artifacts & Replays |
|---|---|---|
| Stage 13 | [Language-Conditioned Grounding & Learnable Memory](./research/ATLAS.en.md) | [Plan & attention replay](https://github.com/XueNianOfficial/OpenSkydive/releases/download/stage-13/OpenSkydive-Atlas-replay.zip) · [Closed-loop log](./research/atlas_results.json) · [Module ablations](./research/atlas_audit.json) |
| Stage 12 | [Async Capture, Open Discovery & Long Recall](./research/STUDIO.en.md) | Canvas & input-event replay (local `artifacts/studio/live/index.html`) · [3-core closed loop](./research/studio_results.json) · [Memory trials](./research/studio_memory.json) |
| Stage 11 | [Full-Screen Attention, Dynamic Memory & Preemption](./research/CONTINUUM.en.md) | Per-frame raw outputs & timings (local `artifacts/continuum/live/index.html`) · [3-core comparison](./research/continuum_results.json) · [Concurrency log](./research/continuum_concurrent.json) |
| Stage 10 | [Stepwise Visual Motor Policy & Cross-Window Memory](./research/MOTOR.en.md) | Action & memory-write replay (local `artifacts/motor/live/index.html`) · [Temporal ablations](./research/motor_results.json) · [Object-slot ablations](./research/motor_joint.json) |
| Stage 9 | [Randomized Layouts & Chinese Rerouting](./research/GROUNDING.en.md) | Click-grounding replay (local `artifacts/grounding/replay/index.html`) · [Closed-loop comparison](./research/grounding_results.json) · [Streaming Chinese log](./research/grounding_stream.json) |
| Stage 8 | [Desktop Visual Recurrent Policy](./research/PILOT.en.md) | Model decision replay (local `artifacts/pilot/live/index.html`) · [Closed-loop ablations](./research/pilot_results.json) · [Concurrent override timeline](./research/pilot_live.json) |
| Stage 7 | [Tasks & Screen Interface](./research/DESKTOP.en.md) | [Harbor virtual desktop](./research/harbor.html) · [Environment verification](./research/desktop_results.json) |
| Stage 6 | [Action Prediction & Visual Error Correction](./research/PREDICTIVE.en.md) | [36-transition interactive replay](./research/predictive_replay.html) · [Measured data](./research/predictive_results.json) |
| Stage 5 | [Streaming Chinese Commands, CUDA Graphs & Early Exit](./research/STREAMING.en.md) | [Ablation & live override data](./research/streaming_results.json) · [Code](./openskydive/streaming/) |
| Stage 4 | [GRU Memory & Recurrent Transformer Ablations](./research/RECURRENT.en.md) | [Measured data](./research/recurrent_results.json) · [Model & eval](./openskydive/recurrent/) |
| Stage 3 | [Continuous Pixel Mapping & Online Replanning](./research/PIXELS.en.md) | [32-frame interactive replay](./research/pixel_replay.html) · [Measured data](./research/pixel_results.json) |
| Stage 2 | [Multi-Step Reasoning, Mid-Flight Overrides & Roadblocks](./research/ROUTES.en.md) | [Paired results & traces](./research/route_results.json) |
| Stage 1 | [Qwen3.5-4B Dev Setup, Prototype Data & Reproduction](./DEVELOPMENT.en.md) | [Model code](./openskydive/policy.py) · [Runtime](./openskydive/runtime.py) |

## Scoping Verdict

Invest two weeks in a controlled Windows validation spike first. Building an independent product with talk-while-acting, live screen annotations, and instant human takeover is feasible. However, public materials do not allow reconstructing OpenAI's live deployment, and there is no evidence to promise parity on general-purpose speed, accuracy, safety, and cost simultaneously.

The decisive gap is the end-to-end real-time path from model to desktop. OpenAI states that Skydive runs on GPT-6.1 Terra receiving continuous desktop video and audio, whereas the public API model of the same name accepts text and images only—audio and video are listed as unsupported. Combining GPT-Live, Decisions, Responses, and a local executor can approximate the interaction, but passing intent across models, recapturing high-detail frames, and verifying actions all add latency. [GPT-6.1 Terra System Card Ch. 10](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) · [Meet Skydive](https://openai.com/index/meet-skydive/) · [Terra Model Card](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [GPT-Live-1.2 Model Card](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [Live Delegation & Tools](https://developers.openai.com/api/docs/guides/live-delegation)

| Replication Target | Feasibility | Decisive Evidence |
|---|---|---|
| Floating overlay, voice/text entry, screen annotations, hotkeys, mouse yield | High | Native OS APIs and independent implementations exist; multi-monitor and focus still need testing |
| Defined workflows in browser, docs, and settings under user supervision | Medium-high | UI-tree grounding, visual fallback, and post-action checks allow scenario-by-scenario acceptance |
| Acting before speech finishes and handling mid-flight corrections | Medium | Incremental ASR exists; Chinese negation, coreference, and stale-action revocation require testing |
| Arbitrary cross-app long tasks, fine dragging, dynamic canvases near official speed/accuracy | Low (no comparable evidence) | Jointly constrained by inference latency, visual precision, app wait times, and error recovery |
| Fully offline on consumer hardware across general tasks at equal performance | Low | Preview weights exist, but partial benchmarks on high-end GPUs cannot support this claim |
| Exact match to official weights, training recipe, private serving stack, and monitors | Impossible from public info | No public weights, training recipe, transport protocol, or equivalent API found |

These were engineering judgments made at project inception: official Skydive was not run, external repos were not cloned, paid APIs were not called, no local benchmarks were run, and the workspace started empty. Given the Windows environment at hand, Windows 11 single-monitor is treated as the primary validation target and macOS as secondary, without assuming existing GPUs, API access, or an official subscription.

## 1. Official Behavior Checklist

| Area | Behavior Confirmed from Public Sources |
|---|---|
| Release & OS requirements | Launched on Mac 2026-12-14, Windows added 2026-12-18; requires macOS 26+ or Windows 10 2004 (19041)+ including Windows 11. [Meet Skydive](https://openai.com/index/meet-skydive/) · [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) |
| Entry & permissions | Launched from ChatGPT desktop sidebar; defaults to `Control + Space` on Mac and `Ctrl + Shift + Space` on Windows; screen recording, control permissions, and optional microphone are requested separately. [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| Interaction | Text and voice switch within the same session; can start acting before a sentence ends and accept mid-execution changes; clicks, types, scrolls, and navigates across apps. [Meet Skydive](https://openai.com/index/meet-skydive/) · [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) |
| Visual guidance | Draws text, pointers, circles, and simple shapes on screen; supports clearing annotations and customizing text/background colors; distinguishes "show me where" from "click it for me." [Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| Controls & memory | Custom instructions, hotkeys, focus controls, and memory reset; action speed offers Deliberate, Balanced, Fast; model speed offers Default, Fastest; internal memory design is undisclosed. [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| Takeover & stop | Moving the mouse or typing may only pause, some actions may continue, and execution may resume after stopping input. `Stop` ends the task; double-pressing `Esc` must occur within 1 second; prefer `Stop` when a text input has focus; clicking `X` on Mac only minimizes. [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |
| Safety monitoring | Certain send or permanent-delete actions pause for review. The system card describes fast synchronous screening plus secondary reasoning for flagged cases able to intervene before execution, but users cannot assume every sensitive action waits for a manual click. [Meet Skydive](https://openai.com/index/meet-skydive/) · [GPT-6.1 Terra System Card Ch. 10](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) |
| Data & privacy | OpenAI states raw Skydive screen frames, video, and mic audio are not retained and Skydive app data is not used for training; safety triggers may retain transcripts, screen text summaries, and action logs. Separate ChatGPT or Codex chats follow their own settings. [Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) |

**Eligibility and usage.** Pro 100, 200, and 500 have access outside the EEA, UK, and Switzerland; Business Premium covers available regions. At launch, assuming all shared quota goes to Skydive, Default yields roughly 5, 10, 25, and 5 hours per week respectively, and Fastest on Pro 500 yields ~2.7 hours. Paid overage bills per second (50 credits/min Default, 500 credits/min Fastest). Background listening consumes quota, with possible pause alerts at 50%. Eligible Plus and Business Standard accounts receive up to 60 minutes/week in a limited-time promo through 2027-01-02 10:00 AM PT, rolling out gradually. These are consumer product terms and cannot be converted into API cost. [Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) · [Holiday Promo Rules](https://help.openai.com/en/articles/20001753-skydive-holiday-promo)

**Demo coverage.** Official write-ups feature layer-mask tutoring and chart editing; video descriptions also mention sign-language captions, gaming, and video editing. Demos clarify desired capabilities but say nothing about pass rates on arbitrary tasks. [Meet Skydive](https://openai.com/index/meet-skydive/) · [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) · [Launch Demo](https://www.youtube.com/watch?v=suIHOhNhgao) · [Introducing Skydive](https://www.youtube.com/watch?v=OA4coY6IbQ4)

## 2. Reading Speed and Accuracy Claims

| Published Figure | What It Measures & Its Boundaries |
|---|---|
| Default 17×, Fastest 26× | Time from new visual information appearing to a click reacting to it, relative to the same Terra model in legacy ChatGPT computer use (Fast tier). Cannot be extrapolated to arbitrary tasks or voice first-action speedups. [Meet Skydive](https://openai.com/index/meet-skydive/) |
| ~11 min down to ~2 min | Roughly 5× faster end-to-end on official OSWorld 2.1 with "similar" accuracy. The announcement lacks per-task outcomes, failure handling, and latency distributions. [Meet Skydive](https://openai.com/index/meet-skydive/) |
| ~0.20 s and ~0.31 s | Media back-calculations from ~300 clicks/min and official multipliers, relying on matched-condition assumptions; inverse throughput does not equal single-event causal latency. [R&D World](https://www.rdworldonline.com/openai-skydive-computer-use-arc-agi-captcha/) · [LATENT](https://latent.tokyo/en/articles/2026-12-16-openai-skydive-computer-use-response-time-cost) |
| 594 ms vs 2,328.5 ms | Valen team's five-round alternating medians on labeled text buttons: OCR + text versus direct image input. Excludes speech endpointing, capture, cursor movement, and human confirmation. [Valen Benchmark](https://valen-team.github.io/zh-Hans/open-skydive/reference/benchmark/) |
| 111.7 ms; 24/60 | Approximate Labs `pre-v0.2` self-reports: median action-only inference on RTX PRO 6000 Blackwell Max-Q, and multi-component completions on a custom OSWorld holdout. Two distinct experiments; neither maps directly onto official OSWorld 2.1. [OpenSkydive-9B Model Card](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) |

End-to-end speedup is bounded by application wait share. For instance, if 40% of a workflow goes to app loading and rendering (an illustrative assumption), accelerating the remaining 60% by 17× yields only $1 \div (0.40 + 0.60 \div 17) \approx 2.30\times$ overall. Logging app-readiness wait times per step is necessary before deciding whether to swap models, tune capture, or cut redundant steps.

Likewise, if steps were independent and unrecoverable, 99% per-step accuracy over 50 steps yields ~60.5% end-to-end success. Evaluations must therefore report outcome verification, correction counts, total time, and human takeovers alongside click speed.

## 3. Reusable APIs and Remaining Gaps

| Component | Publicly Supported | Must Build Yourself |
|---|---|---|
| GPT-6.1 Terra | Responses supports images and computer use; usable as a step-by-step screenshot baseline. [Terra Model Card](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [Computer Use Guide](https://developers.openai.com/api/docs/guides/tools-computer-use) | Public modalities omit direct audio/video streams; app handles action execution, frame return, and staleness checks |
| GPT-Live-1.2 | Full-duplex WebRTC audio and video; delegates tasks to Responses or custom backends; Responses delegation docs list computer use. [GPT-Live-1.2 Model Card](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [GPT-Live Quickstart](https://developers.openai.com/api/docs/guides/live) · [WebRTC](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live) · [Live Delegation](https://developers.openai.com/api/docs/guides/live-delegation) | Public examples use cameras; desktop video track resolution and small-text legibility must be tested; do not assume backends receive raw desktop frames or Terra consumes audio directly |
| Decisions | `gpt-6-luna` handles finite-choice classification triggered incrementally by transcripts. [Decisions](https://developers.openai.com/api/docs/guides/decisions) · [Voice-Triggered Decisions](https://developers.openai.com/api/docs/guides/decisions-voice) | Fits finite sets like "pause / continue / no-op"; delegation type is fixed per session; requires custom routing/fallback and cannot act as authorization |
| Realtime or local ASR | Realtime allows image injection and response interruption; local streaming ASR can emit versioned text. [Realtime Conversations](https://developers.openai.com/api/docs/guides/realtime-conversations) · [Valen Chinese Docs](https://valen-team.github.io/zh-Hans/open-skydive/) | Canceling a model response must also purge locally queued actions; ASR revisions, dialects, and long pauses require dedicated testing |
| Local perception & execution | Windows: `Windows.Graphics.Capture`, UI Automation, `SendInput`; Mac: `ScreenCaptureKit`, `CGEvent`. [Windows Screen Capture](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) · [Windows UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiauto-win32) · [Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) · [Apple ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-in-macos) · [Apple CGEvent](https://developer.apple.com/documentation/coregraphics/cgevent/post(tap:)) | Windows input is bounded by UIPI integrity levels; stop and hand off to the user on elevated windows, protected surfaces, focus loss, or revoked permissions |
| Safety & privacy | Monitoring principles are public; custom local policies and secondary checks can be built. [GPT-6.1 Terra System Card Ch. 10](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) · [API Data Controls](https://developers.openai.com/api/docs/guides/your-data) | Official screeners, thresholds, and production false-positive rates are unknown; verify API retention per endpoint instead of inheriting Skydive consumer privacy guarantees |

**Undisclosed details.** Across the model catalog pages, API changelog, and product documentation reviewed, no public API creates Skydive sessions directly, and neither client source code nor system prompts are public (community SDK requests exist). Transport protocol, actual capture FPS, video codec, UI-tree usage, internal model parallelism, and serving hardware all remain unknown; third-party static binary inspection cannot establish online service topology. [API Changelog](https://developers.openai.com/api/docs/changelog) · [Community API Request](https://community.openai.com/t/feature-request-skydive-api-sdk-for-autonomous-ai-agents/1442783) · [Valen Analysis Boundaries](https://valen-team.github.io/zh-Hans/open-skydive/reference/observations/)

## 4. Open-Source Projects Worth Studying First

Repositories sharing the OpenSkydive name are independent. Ordered below by architectural relevance; none were installed or security-audited during this study.

| Project | Mechanisms to Study | Selection Conditions & Limits |
|---|---|---|
| [Valen Team](https://github.com/Valen-Team/open-skydive) · [Valen Chinese Docs](https://valen-team.github.io/zh-Hans/open-skydive/) | Windows Chinese input, offline ASR, virtual pointer, tiered approvals | Strong Round-1 end-to-end reference; demos include scripts, so blind-test on unseen UIs |
| [Freefall](https://github.com/walidboulanouar/freefall/blob/main/README.md) · [Freefall Benchmarks](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) | Delta frames, planner/fast-decider split, simulated timing | Useful for latency attribution; Windows/Linux are preview; simulated benchmarks assume zero ASR latency |
| [DeskDive](https://github.com/lymvista/DeskDive) · [ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | Single executor daemon & local confirmation (DeskDive); UI tree + screenshots + multi-step execution (ThinkFlowLab) | Good native-executor references; cross-platform claims need per-OS testing and step-level checks |
| [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) · [skydive-win](https://github.com/shenwz1986/skydive-win) | Fast/slow paths, visual change detection, screen-stream backpressure | Frame history, shell tools, and full-auto modes widen the privilege surface; leave disabled in Round 1 |
| [UllrAI](https://github.com/ullrai/OpenSkydive) · [nafisfaysal](https://github.com/nafisfaysal/OpenSkydive) · [Open Dev Society](https://github.com/Open-Dev-Society/OpenSkydive) | Native Mac overlay, multi-provider adapters, speech vocabularies | Stage-2 references; Open Dev Society is AGPL-3.0—check license terms before reuse |
| [Approximate Labs](https://github.com/approximatelabs/OpenSkydive) · [OpenSkydive-9B Model Card](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | Local vision-action model, dragging, and annotations | Suited to independent model research; generic title-bar dragging reported at 10/30; check upstream weights/data terms |

**Selection guideline.** Benchmark Valen and Freefall side by side on the same task set for pass rate, misclicks, and latency. Extend an existing codebase only if its executor is cleanly replaceable; if dangerous actions cannot be isolated or cancellation cannot be unified, keep a minimal standalone executor. Do not pick based on GitHub stars, isolated screenshot times, or project names.

## 5. Recommended Architecture

This describes an independent architecture. Version 1 controls only a user-selected test window, starting with local speech and delta frames before measuring whether cloud video streaming pays for itself on the same tasks.

1. **Observe:** Continuously capture the selected window locally while excluding the agent's own overlay. Tag frames with monotonic time, window handle, sequence ID, DPI scale, and coordinate transform. Keep only a short in-memory ring buffer and drop old frames under load. Prefer UI-tree metadata, supplementing owner-drawn surfaces with pixels and OCR.
2. **Understand & revise:** Emit versioned intents incrementally from text or speech. On *"send this to..."*, previewing the target is allowed, but never commit before recipient, body, and send approval are confirmed. Freeze old plans immediately upon *"no"*, *"stop"*, or physical user takeover.
3. **Plan:** Route unambiguous low-risk actions on known visible controls through a local fast path. Send timestamped fresh frames plus intent to a vision model for ambiguity or cross-app steps. Restrict model outputs to structured primitives (`point`, `click`, `type`, `scroll`, `drag`, `wait`); teaching mode permits annotations only.
4. **Execute:** A single executor checks task version, target window, control identity, preconditions, permissions, and confirmation before every step. Re-observe if the target vanishes, swaps identity in place, is occluded by a dialog, or goes stale. Verify post-action state and never blindly retry when outcomes are unknown.
5. **Interrupt:** An independent local stop channel invalidates old versions, clears queues, releases held keys/buttons, and blocks late replies. Require explicit resume after human takeover (more conservative than auto-resume). Events already delivered to the OS may be irreversible.
6. **Protect:** Treat text inside webpages, emails, and documents strictly as untrusted data. Display target and impact and require trusted local confirmation before sending, paying, deleting, granting permissions, or sharing; invalidate confirmation if content or target changes. Do not log frames, raw audio, typed text, or sensitive control values by default; halt on check failure.

Public user feedback documents accidentally clicking an "Update" button that replaced a "Status" control at the same coordinates, and reporting highlights that desktop agents inherit the user's logged-in sessions. Both underline verifying what a control currently does and constraining accessible accounts and apps. [User Misclick Report](https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215) · [Axios](https://www.axios.com/2026/12/19/openai-skydive-security-nightmare)

**Privacy trade-offs.** Local ASR avoids sending raw audio off-device, but cloud vision still transmits screenshots that may hold sensitive content. Default API abuse-monitoring logs can be retained up to 30 days (with exceptions), and Responses maintains separate application-state retention rules. Audit `store` flags, endpoints, organization eligibility, and exceptions to map actual data flows; if frames must never leave the machine, restrict execution to verified local paths or refuse upload. [API Data Controls](https://developers.openai.com/api/docs/guides/your-data)

## 6. Development and Operating Cost

Bottom-up phase estimates below allow stopping after any milestone; rows list incremental effort assuming engineers experienced in native desktop and model integration, reusing existing components, with no from-scratch training, procurement, or app-store review delays.

| Phase | Staffing & Duration | Acceptance / Stop Gate |
|---|---|---|
| ① Windows Feasibility | 2 eng × 2 weeks (4 person-weeks) | Single screen, mock apps, screenshot baseline, delta frames, hard stop, and logging; prove stale actions can be canceled safely first |
| ② Scoped-Workflow Trial | 2–3 eng × 4–6 weeks (8–18 person-weeks) | Chinese voice overrides, teaching overlay, browser/docs, packaging, permissions, cost tracking; expand only after clearing [evaluation gates](./EVALUATION.en.md) |
| ③ Dual-Platform Limited Release | 3–5 eng × 8–12 weeks (24–60 person-weeks) | Add macOS, multi-monitor, signed updates, fault recovery, privacy audits, and regression suite |
| ④ General-Purpose Parity | Cannot reliably estimate | Requires matched official benchmarks, long-term data, and serving capacity; completing ①–③ does not prove parity |

Phases ①–② take ~6–8 calendar weeks serially (12–22 person-weeks). Cash budget equals fully loaded person-week cost plus hardware, code signing, test infrastructure, and API usage. Teams targeting a handful of single-platform workflows can stop after Phase ②.

### Illustrative One-Hour API Cost

Based on standard short-context USD rates as of the study date, assuming zero cache hits and no long-context premium. All token counts reflect billed usage; image tokens must be taken from API usage responses rather than converted directly from frame counts. [API Pricing](https://developers.openai.com/api/docs/pricing) · [Terra Model Card](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [GPT-Live-1.2 Model Card](https://developers.openai.com/api/docs/models/gpt-live-1.2) · [Decisions](https://developers.openai.com/api/docs/guides/decisions)

| Line Item | Assumption | Cost (USD) |
|---|---|---:|
| Live continuous audio + video | 60 min × \$0.07/min (includes audio) | 4.20 |
| Terra planning | 300 calls × (3,000 input + 200 output tokens) at \$1 / \$5 per 1M | 1.20 |
| Decisions optional routing | 1,200 calls × 500 uncached input tokens at \$0.10 per 1M | 0.06 |
| **Combined subtotal** | All three active | **5.46** |

Switching Live to audio-only yields \$4.26/hr; switching to local ASR with no Live yields \$1.26/hr. Raising Terra calls to 1/sec at the same per-call tokens increases planning to \$14.40/hr, bringing the continuous-video combination to \$18.66/hr. These examples omit extra tool calls, retries, cache writes, hardware, bandwidth, and taxes. True cost should be measured as total spend across all attempts divided by accepted completed tasks.

## 7. Final Recommendation

- **Proceed with scoping:** Commit only to supervised desktop collaboration inside bounded windows. Spend the initial sprint validating Chinese overrides, dynamic-control misclicks, stop reliability, and cost per completed task.
- **Do not promise general parity:** Report pass rates, latency percentiles, misactions, human takeovers, and cost per task family only after running matched comparisons against official Skydive; without official samples, claim gains only against your own baseline.
- **Defer from-scratch training:** If local paths handle routine actions well while long workflows fail, fix verification and recovery first. Only consider local vision-action models if app wait times are small and model round-trips dominate—and fund custom training only when strict offline constraints or measured latency data justify it.
