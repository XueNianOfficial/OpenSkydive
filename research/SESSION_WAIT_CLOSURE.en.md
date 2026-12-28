# Relay · Establishing the extent of an interrupted `wait01` series

[简体中文](SESSION_WAIT_CLOSURE.md) · English · [Schedule](SESSION_WAIT_PROTOCOL.en.md) · [Initial admission](SESSION_WAIT_INITIAL.en.md) · [Receiver](SESSION_WAIT_RECEIVER.en.md)

**Offline review and artificial results.** This page describes how independently retained records distinguish closed sessions, unresolved sessions and sessions known never to have launched. The current implementation takes supplied facts. Live monitoring, process creation and task verification still need separate integration. This work cannot establish that any real session ran.

## Distinguishing timeout, interrupted checks and overrun

The [initial review](../openskydive/session_wait/initial.py) differences cumulative CPU readings and checks each pre-sleep entry, visible row count, sleep decision, actual sample and guard. Entry and guard have their own cursors. Rows precede guards at equal timestamps. The terminal decision has a separate timestamp and cursor. Receiver shutdown and drain are separate; the original stream retains drained rows.

|Artificial scenario|Required evidence|Interpretation|
|---|---|---|
|Entry exactly at second 179|There is enough time for 1 more second of sleep. Continue. The count is exhausted only if check 180 still fails to qualify.|`exhausted`.|
|Entry 1 ns after second 179|Insufficient time. The final entry has no sample or check.|`remaining`.|
|Checks end at second 30, rows continue until second 180|The gap is 150 seconds. Record the interruption even if the last entry genuinely found too little time.|Continuous checking is unproven. None of the 24 sessions can be declared unlaunched on this basis.|
|Entry, check or decision after second 180|Record a late entry or check as `late`. If only the decision is late, retain the original reason and the overrun time.|All fail review.|

Report the maximum gaps between loop entries, CPU samples and checks separately, along with the first gap over 3 seconds. This adds a continuity requirement for evidence. The joint admission criteria and service deadlines remain unchanged. Before initial admission, a health violation that clears between checks resets the board interval. An unhealthy or stale latest row at a guard is fatal. After joint admission, check every row and the age of the latest reading at guards, registration completion and the stop request. Preserve the first visible fatal condition even if later readings recover.

## From intent to closure

The [session review](../openskydive/session_wait/binding.py) takes names, order, prior receipt, booking, revision, interpreter and parent from this study's schedule and external context. The intent, ticket, directory, start marker, clock, seal, process receipt and chain append each need evidence. The chain hashes the canonical JSON body. File digests include the final LF.

1. Register the intent before issuing the ticket, creating the directory and writing the ticket. Record the start of the creation call, its return with a suspended process, Job assignment and resumption separately. An attempted call cannot establish creation. Initial accounting requires only the suspended root and cumulative CPU of 0.
2. Child identity and creation time must agree across the Job, start marker and task clock. Check CPU readings at both endpoints of the fixed 10 seconds and report lifetime CPU separately. Endpoint errors outside ±5 ms fail the gate while retaining process facts.
3. From ticket issuance, the final zero reading must precede 40 seconds and closure and chain append must precede 45 seconds. Check the UTC booking, monotonic order and natural exit independently. Each handoff requires the preceding receipt in the chain.

|Established facts|Treatment|
|---|---|
|Only a single receipt verified|Retain closure and verifiable costs. No claim about later launches. Task correctness needs its own review.|
|Intent written, receipt incomplete, directory possibly empty|Keep this session unresolved. An overrun detected after writing forbids directory creation.|
|Complete host supervision, monitor coverage, worker seal and consistent prefixes|Only the contiguous suffix after the last written intent can be classified as never launched.|
|Gap in monitoring, unverified host or inconsistent seal|Retain individually verifiable closures. The rest stay unresolved. Even 24 receipts cannot establish a successful series.|

## Retaining the first error during shutdown

[Failure handling](../openskydive/session_wait/finalize.py) requires every callback before starting. The worker attempts collection, final interpreter review, series sealing and worker recording in sequence. The host attempts supervision, Job recording, summary, input review and host recording. Each callback must confirm success explicitly. Record exceptions in order, then re-raise the first with its original traceback. A receipt writer can record only the preceding steps. The caller must check the final write and actual exit separately. Raw exceptions, stacks, machine evidence and process identifiers stay local.

## First artificial check: 70/72 passed, overall failure

Under the [request](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8145682096), [approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147227460) and [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147354599), `initial01` used only artificial clocks, in-memory bytes, exceptions and process records. The single suite wrote its receipt at 2026-12-28 10:32:47 UTC and exited with status 1. At 10:32:56 UTC an independent read-only review confirmed the failure. The run was [released](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147373037) and will not be repeated.

|Module|Passed/planned|Coverage|
|---|---:|---|
|[Processes and seals](../tests/test_session_wait_binding.py)|30/30|Identity, order, limits, resource endpoints, suffix and post-stop drain.|
|[Shutdown](../tests/test_session_wait_finalize.py)|18/18|Individual and combined faults, first exception, missing seals and host review.|
|[Admission](../tests/test_session_wait_initial.py)|22/24|Loop boundaries, stalled checks, overrun and recovery timing. Two cases errored while constructing fixtures.|

The ordered list of started cases matched the plan. There were 2 errors, no assertion failures, skips, expected failures, unexpected successes or denied operations. Both errors were `TypeError: Loop.edit() got multiple values for argument 'index'`. The helper used the parameter `index` to select a row. A keyword meant to replace the field of the same name also supplied that parameter.

- `test_missing_reordered_or_foreign_evidence` stopped at line 152. It had checked foreign digests. The assertions for a reordered entry and a missing final check did not run.
- `test_typed_clocks_and_intent_are_required` stopped at line 265. It had checked malformed CPU records. Assertions for 7 invalid combinations of loop fields did not complete.

All 9 gaps remain uncredited in the first run. No real monitoring, process creation or model invocation took place. The artificial checks cannot establish continuous checking through a real timeout or a real unlaunched suffix.

|Identifier|Value|
|---|---|
|Revision under review|`2b6a8cb0e059ae60f098bb0a5ed84f97d3ad3192`|
|Manifest of 24 source files|`3dc7f3d7f60627e73d4fe3c8952332f9a4db3ccfeaa6d2abf4806d013e09f45c`|
|72 ordered names|`f193845800be402cac5b8d18607a7878c617410843d0e9ec176f6eb94349befe`|
|Original failed receipt|`e4e01fd24c43dfa1b12fe514048767ec137196907158a0987e1286e72e298902`|

## Separate check after the fixture fix: 2/2 passed

Under [separate approval](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147392352) and the [reported scope](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147485458), only line 44 of the [test helper](../tests/test_session_wait_initial.py) changed, to `def edit(self, index, /, **changes):`. A positional argument now selects a row while a keyword can replace its `index` field. The bodies of both test methods and the entire `openskydive` directory match the first run.

|Method|Assertions reached in this run|
|---|---|
|`test_missing_reordered_or_foreign_evidence`|Rejected a reordered loop entry and a missing final check, covering 2 cases.|
|`test_typed_clocks_and_intent_are_required`|Rejected 7 combinations: a Boolean index, floating-point time, Boolean cursor, integer sleep flag, missing sample, missing check and a sample without sleep.|

After [confirmation](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147800068), both complete methods ran once in the specified order, including their earlier digest and CPU assertions. The receipt was written at 2026-12-28 10:51:01 UTC with exit status 0. Independent read-only review passed at 10:51:06 UTC with exit status 0, followed by [sign-off](https://github.com/XueNianOfficial/OpenSkydive/issues/2#issuecomment-8147813599). The revised version covered all 9 gaps. The other 70 cases did not run again. The original run remains an overall failure at 70/72.

|Identifier|Value|
|---|---|
|Revised test version|`e970830c915bfd6a49525d0dd43119c7bfe6d7b7`|
|Shared `openskydive` tree|`8baf1b300d4220ffad9952d587210e4f1552c0df`|
|Manifest of 6 source files|`49a2e9c3199d39319693a4cf4abcc0b6f6aa82c5213b0b87c00fea6c487cf23c`|
|2 ordered names|`2c24c1a6fc88bb69ebad1617c32edc746b1a57a80459bc1eae5ab00fb58577e9`|
|Supplementary receipt|`0d633fba43dc8ee7dfccd9c397385636db2e3e3db36a9e23c1c1064633e5a11c`|
