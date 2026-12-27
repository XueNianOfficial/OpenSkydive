# snap03: cold admission timed out

[简体中文](CAPTURE_TIMEOUT.md) · English · [Protocol and previous attempts](CAPTURE_ADMISSION.en.md) · [Receipt](capture/snap03.failure.json) · [Sample projection](capture/snap03.admission.jsonl.gz)

Frozen at `9046997f77f443714f07a8dd8607334513fe7200`. The only launch in an anonymous Windows Job ran from 15:01:17.463952 to 15:04:21.453112 UTC on 2026-12-26 and exited with code 1. **No browser launch, zero segments, windows or frames, no model or input.** This ID is closed, with no replacement samples and no contribution to capture comparisons. Original error:

```text
TimeoutError: no cold admission within 180 seconds
```

The in-process monitor recorded 883 samples in 180.046346 s, with a maximum interval of 0.2161681 s. There were 540 samples at utilization ≤15% and free memory ≥20480 MiB. Utilization alone exceeded the limit on 343 samples. The longest eligible run covered samples 56–122 (one-based, inclusive), spanning 13.4622307 s. Admission required 30 s. Board totals cannot identify the source of the load. All samples met the cold memory requirement on this attempt.

The 60.423541 s read-only screen before requesting a reservation ended at 14:52:28 UTC. A further continuous observation before launch timed out without flushing its buffer, so load during that interval cannot be verified. The outer process checked utilization, free memory and temperature on a single fresh sample before launch. Neither screen guarantees continued availability. The originals consist of the configuration, telemetry and private supervision logs and receipts. Public projections cover 2,493 samples across all three failures. The first two projections are byte-identical to the previously published records.

```powershell
python -X utf8 -B -m openskydive.capture_study.admission
python -X utf8 -B -m openskydive.capture_study.admission --local
python -X utf8 -B -m pytest -q tests/test_capture_admission.py
```

`--local` needs the original host. Public replay uses relative time and the two threshold flags. Extend the read-only screen and flush each sample before the next reservation. Recheck coordination and load before launch. Keep the in-process cold, resident and active-time limits. First test the real CPU Reader offline on images already used in the [navigation study](CAPTURE_VERIFICATION.en.md), reporting its timing separately.
