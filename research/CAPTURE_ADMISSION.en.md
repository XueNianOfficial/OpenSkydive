# snap02 admission timeout and snap03 protocol

[简体中文](CAPTURE_ADMISSION.md) · English · [Initial protocol](CAPTURE_PROBE_PLAN.en.md) · [Common launch option](CAPTURE_PROBE_RETRY.en.md) · [Audit](../openskydive/capture_study/admission.py)

## Both attempts remain unscored

Each attempt ran once in its own anonymous Windows Job and exited with status 1. Both produced **zero segments, windows and screenshots**. The records are closed, excluded from subsequent latency denominators and ineligible for restart. No model outputs or dispatched inputs.

| Receipt | UTC on 2026-12-26 | Cold samples | Both limits met | Longest eligible interval | Stop |
|---|---|---:|---:|---|---|
| [snap01](capture/snap01.failure.json) | 14:27:03–14:29:34 | 719 | 661 | 571–719, 30.0518094 s | Admitted; Edge lacked `--enable-automation` and CDP refused verification |
| [snap02](capture/snap02.failure.json) | 14:39:21–14:42:24 | 886 | 374 | 233–320, 17.7097866 s | No admission; Edge never launched |

Sample indices are one-based and inclusive. The first attempt also has five samples after admission. The second used `4fbc118e8bb3e8394249a8df418af4605b781794`; telemetry covered 180.026090 s with a maximum gap of 0.2160887 s. Utilization exceeded 15% while free memory fell below 20480 MiB on 315 samples. Another 10 exceeded utilization alone and 187 failed free memory alone. Original error:

```text
TimeoutError: no cold admission within 180 seconds
```

`artifacts/paired/snap02/` contains only the configuration and telemetry. All original file, outer receipt and error log hashes were checked on the host. The [public projection](capture/admission.jsonl.gz) has one line per attempt, `snap01` then `snap02`. Each sample retains relative nanoseconds and two booleans: high load, then low free memory. It supports interval and threshold replay. Original board measurements and polling instants cannot be established independently from these bits. Use `--local` to check the original files. Board activity is not attributed to an individual process.

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.admission --local
python -X utf8 -B -m pytest -q tests/test_capture_admission.py
```

## snap03 · fixed before launch

Before requesting a slot, observe at least 60 continuous seconds of utilization ≤15%, free memory ≥24576 MiB and temperature <80°C. At 14:52:28 UTC, 119 consecutive samples covered 60.423541 s with at least 27248 MiB free. Launch `snap03` once only if there is no scheduling conflict and the board still meets those load limits. Defer on a missed slot or higher load. The in-process admission clock starts from zero.

Retain the `snap02` measurements and scoring. Offline with CUDA hidden and one thread each for Torch, OMP and MKL. Within 180 s from telemetry start require 30 continuous seconds at utilization ≤15% and free memory ≥20480 MiB. Resident checks require a sample age ≤3 s, free memory ≥12288 MiB and temperature <85°C. Limit active work to 55 s and each timed segment to 256 frames. An anonymous Job bounds the owned process tree before the reservation ends. Exclusively create `artifacts/paired/snap03/`, stop on any failure and keep partial records.

Only the owned network-blocked headless Edge page. No models, actions or desktop. All arms use `--enable-automation`; A is the internal control. L disables the frame-rate limit, V disables GPU vsync and B applies both. Check and retain only the specified options and version. `ALVBBVLA`, 40 segments and 128 windows. Static frames 2–12 on 7658, crossed 40/75 ms exposures on 7650/7654, all moving-segment frames including drain. Retain serial JPEG 92 at 960×576, original acquisition, clocks, stimuli, pooled two-site pixel check and six-plane sensitivity. Score the first two matching screenshots satisfying `ack ≤ start ≤ end < until`, strictly under 30 ms, and report pairs with actual exposure differences ≤1.5 ms separately. Two launches per arm. Results can guide subsequent development experiments only, with no action authority or default change.
