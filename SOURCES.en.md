# Skydive Sources Index

[简体中文](./SOURCES.md) | English · [Project Home](./README.en.md) · [Feasibility Report](./FEASIBILITY.en.md) · [Round-1 Evaluation Design](./EVALUATION.en.md)

As of 2026-12-21, this index collects 59 links, including official translations, multi-version product documentation, and secondary reporting.

Evidence is verified by source tier: product behavior, deployment architecture, and public API capabilities are checked against OpenAI product docs, the system card, and API documentation respectively. GitHub repos, model cards, and self-reported benchmarks reflect author claims only, and licenses reflect what repositories displayed on the cutoff date; pin exact commits and audit weights, training data, and dependencies before adoption. Media and forum posts surface failure modes and cannot be used to estimate failure rates.

Search coverage spanned Chinese and English web pages, official help/developer portals, GitHub, Hugging Face, arXiv full-text search, and video descriptions using queries including `OpenAI Skydive`, `Skydive API`, `OpenSkydive`, real-time desktop agents, replication, latency, `streaming computer use`, and `OSWorld 2.1`. Skydiving content, the unrelated Skydive network analyzer, reposts, and unverified private-API rumors were excluded. No standalone paper disclosing Skydive's full training or deployment stack was found; papers listed below are for comparison only.

## Product & Launch Records

| ID | Source | Purpose & Evidence Boundary |
|---|---|---|
| P01 | [Meet Skydive](https://openai.com/index/meet-skydive/) | Launch post, Windows update, real-time audio/video, baselines, and privacy statement |
| P02 | [Meet Skydive (Chinese)](https://openai.com/zh-Hans-CN/index/meet-skydive/) | Official Simplified Chinese translation, same source as P01 |
| P03 | [GPT-6.1 Terra System Card Ch. 10](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive) | Model identity, execution environment, two-tier synchronous monitoring, red-teaming, and limits |
| P04 | [ChatGPT Learn Guide](https://learn.chatgpt.com/docs/features/skydive) | OS version requirements, hotkeys, settings, and visual guidance |
| P05 | [Mac & Windows Help Center](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) | Stop, resume, microphone, quota, accounts, and data boundaries (used to cross-check launch post) |
| P06 | [Holiday Promo Rules](https://help.openai.com/en/articles/20001753-skydive-holiday-promo) | Promo window, regions, seat eligibility, and reset cadence |
| P07 | [OpenAI Community Announcement](https://community.openai.com/t/meet-skydive-use-your-computer-at-the-speed-of-thought/1431315) | Day-one product scope record |
| P08 | [Launch Demo](https://www.youtube.com/watch?v=suIHOhNhgao) | Official OpenAI video entry (metadata verified only) |
| P09 | [Introducing Skydive](https://www.youtube.com/watch?v=OA4coY6IbQ4) | Official short video listing sign-language captions, gaming, and video editing (index/chapters verified only) |
| P10 | [Introducing GPT-6.1 Terra](https://openai.com/index/introducing-gpt-6-1-terra/) | Base model positioning and reasoning budgets; not Skydive empirical data |
| P11 | [Ironclad Collaboration](https://openai.com/index/advancing-computer-use-with-ironclad/) | Background on modeling/verifying vertical software workflows; no evidence of direct Skydive dependency |

## Public Developer APIs

| ID | Source | Purpose & Evidence Boundary |
|---|---|---|
| A01 | [Terra Model Card](https://developers.openai.com/api/docs/models/gpt-6.1-terra) | Input modalities, tool support, reasoning tiers, and pricing |
| A02 | [Computer Use Guide](https://developers.openai.com/api/docs/guides/tools-computer-use) | Action schema, screenshot feedback, sandboxed environments, and human review |
| A03 | [OpenAI CUA Sample App](https://github.com/openai/openai-cua-sample-app) | Legacy turn-based interaction reference; distinct from the Skydive client |
| A04 | [GPT-Live-1.2 Model Card](https://developers.openai.com/api/docs/models/gpt-live-1.2) | Full-duplex voice/video input and duration-based pricing |
| A05 | [GPT-Live Quickstart](https://developers.openai.com/api/docs/guides/live) | Frontend/backend session split |
| A06 | [WebRTC](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live) | Camera and mic examples; desktop video tracks require separate testing |
| A07 | [Live Delegation & Tools](https://developers.openai.com/api/docs/guides/live-delegation) | Responses delegation supports computer use; also documents client delegation |
| A08 | [Decisions](https://developers.openai.com/api/docs/guides/decisions) | Finite-choice classification over text, images, and JSON (billed separately) |
| A09 | [Voice-Triggered Decisions](https://developers.openai.com/api/docs/guides/decisions-voice) | Incremental transcript triggers, native delegation, and session config limits |
| A10 | [Realtime Conversations](https://developers.openai.com/api/docs/guides/realtime-conversations) | Alternative voice frontend supporting image injection, interruption, and truncation |
| A11 | [API Data Controls](https://developers.openai.com/api/docs/guides/your-data) | Per-endpoint check of log retention, app state, exceptions, and zero-data-retention eligibility |
| A12 | [API Pricing](https://developers.openai.com/api/docs/pricing) | Recomputing cost by model, context length, and service tier |
| A13 | [API Changelog](https://developers.openai.com/api/docs/changelog) | Checking updates to public tools and endpoints |
| A14 | [GPT-6.3 Astra Model Card](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | Comparison reference for audio, image, and recorded-video analysis paths |

## Open-Source Implementations & Models

| ID | Source | Purpose & Evidence Boundary |
|---|---|---|
| G01 | [Valen Team](https://github.com/Valen-Team/open-skydive) | Apache-2.0; cross-platform, offline ASR, tiered approvals |
| G02 | [Valen Chinese Docs](https://valen-team.github.io/zh-Hans/open-skydive/) | Interactive demos, platform packages, workflows (demos include synthetic speech and scripts) |
| G03 | [Valen Analysis Boundaries](https://valen-team.github.io/zh-Hans/open-skydive/reference/observations/) | Explicitly restricted to static inspection; did not observe signed-in sessions |
| G04 | [Valen Action Benchmark](https://valen-team.github.io/zh-Hans/open-skydive/reference/benchmark/) | Five-round text-button grounding comparison and excluded timing phases |
| G05 | [Freefall](https://github.com/walidboulanouar/freefall/blob/main/README.md) | MIT; delta frames, planner/decider split, Windows preview |
| G06 | [Freefall Benchmarks](https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md) | Separates simulated timings, live calls, and harness overhead |
| G07 | [ThinkFlowLab](https://github.com/ThinkFlowLab/openSkydive) | Apache-2.0; hybrid accessibility tree + screen capture, multi-step execution |
| G08 | [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) | Apache-2.0; fast execution, deep planning, frame history |
| G09 | [DeskDive](https://github.com/lymvista/DeskDive) | MIT / Apache-2.0; Rust daemon, platform adapters, local confirmation |
| G10 | [skydive-win](https://github.com/shenwz1986/skydive-win) | Apache-2.0; Valen fork with Windows screen-stream throttling and backpressure |
| G11 | [UllrAI](https://github.com/ullrai/OpenSkydive) | Apache-2.0; SwiftUI, AppKit, on-device speech |
| G12 | [nafisfaysal](https://github.com/nafisfaysal/OpenSkydive) | MIT; local Mac models and multi-provider backends |
| G13 | [Open Dev Society](https://github.com/Open-Dev-Society/OpenSkydive) | AGPL-3.0; Mac, Whisper, vocabularies, onboarding |
| G14 | [Approximate Labs](https://github.com/approximatelabs/OpenSkydive) | Local visual-control research, evaluation protocol, preview status |
| G15 | [OpenSkydive-9B Model Card](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) | Verify `pre-v0.2`, test GPU, failure modes, and upstream licensing |
| G16 | [Same-GPU Benchmark Index](https://openskydive.ai/benchmarks/) | Third-party speed/grounding index (task split differs from OSWorld) |
| G17 | [Project Directory](https://openskydive.ai/which-openskydive/) | Index of namesake repos (maintainer is also a model developer) |

## Benchmarks, Related Papers & OS Interfaces

| ID | Source | Purpose & Evidence Boundary |
|---|---|---|
| B01 | [OSWorld Project Page](https://osworld-v2.xlang.ai/) | Task background and trajectories (page title still says 2.0) |
| B02 | [OSWorld-V2 Repository](https://github.com/xlang-ai/OSWorld-V2) | Checking v2.1 version pin and runtime setup |
| B03 | [v2.1 Evaluation Guideline](https://github.com/xlang-ai/OSWorld-V2/blob/main/docs/PUBLIC_EVALUATION_GUIDELINE_v2.1.md) | Task access, assets, and self-hosted site dependencies |
| B04 | [Realtime-Bench](https://arxiv.org/abs/2610.22155) | Incorporates action timing into pass/fail grading under dynamic environments |
| B05 | [Qwen-UI-Agent](https://arxiv.org/abs/2607.28227) | Cross-platform and long-horizon GUI agent study |
| B06 | [UI-TARS-2](https://arxiv.org/abs/2509.02544) | Multi-turn RL GUI agent study |
| S01 | [Windows Screen Capture](https://learn.microsoft.com/en-us/windows/apps/develop/media-authoring-processing/screen-capture) | Window/monitor selection and frame capture API |
| S02 | [Windows UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiauto-win32) | Control tree inspection, invocation, and verification |
| S03 | [Windows SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) | Input injection API and UIPI integrity-level limits |
| S04 | [Apple ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit/capturing-screen-content-in-macos) | macOS screen capture API reference |
| S05 | [Apple CGEvent](https://developer.apple.com/documentation/coregraphics/cgevent/post(tap:)) | macOS input event posting API reference |

## Reporting & Single-Case User Feedback

| ID | Source | Purpose & Evidence Boundary |
|---|---|---|
| E01 | [Reuters (via Fidelity)](https://www.fidelity.com/news/article/company-news/202612151744RTRSNEWSCOMBINED_L6N47Q15N_1) | Launch context and product summary |
| E02 | [R&D World](https://www.rdworldonline.com/openai-skydive-computer-use-arc-agi-captcha/) | Summary of post-launch hands-on tests and speed claims |
| E03 | [LATENT](https://latent.tokyo/en/articles/2026-12-16-openai-skydive-computer-use-response-time-cost) | Explicitly states assumptions behind click-latency back-calculations |
| E04 | [Axios](https://www.axios.com/2026/12/19/openai-skydive-security-nightmare) | Enterprise risk from inherited logged-in sessions (limited journalist test scope) |
| E05 | [User Misclick Report](https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215) | Case report of same-coordinate control swap and premature clicking |
| E06 | [Community API Request](https://community.openai.com/t/feature-request-skydive-api-sdk-for-autonomous-ai-agents/1442783) | Demand record only; no official availability commitment |
