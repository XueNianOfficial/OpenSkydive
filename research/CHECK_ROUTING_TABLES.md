# 动作核验帧 · Action checks · `route01`

[简体中文](CHECK_ROUTING.md) · [English](CHECK_ROUTING.en.md) · [JSONL](online/check-routing.jsonl.gz) · [Python](../openskydive/routing/)

仅含原时钟的历史统计。单位 ms；及时指严格小于 30 ms。分位数仅取可测值，缺测记为 —。分组可能重叠。
Historical observations on the original clocks. Durations are in ms. Timely means strictly below 30 ms. Quantiles use measured values only. A dash indicates missing data. Groups can overlap.

Δ 指与上张截图的完整 RGB 摘要不同，首帧无前图。Read 指实读来源，Live 指发布时同代且未关闭。Same 和 Later 按探测时等待的调用归属，Other 指另一调用拒读。未分配的归属单列。
Δ compares full RGB digests with the preceding capture; the first has no predecessor. Read counts consumed sources; Live requires an open signal in the current generation. Same and Later use the call pending at the probe. Other counts a rejection by another call. Unassigned uses are separate.

## 1 · 拒读与调用 / Rejections and calls

命中须同号且是同一次外层读取。Calls 仅计有拒读的调用，Multiple 为其中拒读多次的调用。仅命中项有标记至拒读时长。
A hit requires both the same frame and the same outer read. Calls includes only calls with rejections; Multiple counts calls with repeated rejections. Only hits have a mark-to-rejection duration.

|Arm|Rule|Rejects|Hits|Misses|Other|Calls|Multiple|Any hit|All hit|Mark → reject P50 / P95|Measured|<30|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|E/risk|354|354|0|0|354|0|354|354|0.8293 / 1.262885|354|354|
|H|E/all|354|354|0|0|354|0|354|354|0.8293 / 1.262885|354|354|
|H|T/risk|354|329|25|20|354|0|329|329|0.9486 / 1.47266|329|329|
|H|T/all|354|329|25|25|354|0|329|329|0.9486 / 1.47266|329|329|
|P4|E/risk|365|365|0|0|365|0|365|365|0.8343 / 1.2983|365|365|
|P4|E/all|365|365|0|0|365|0|365|365|0.8343 / 1.2983|365|365|
|P4|T/risk|365|365|0|0|365|0|365|365|0.9566 / 1.49336|365|365|
|P4|T/all|365|365|0|0|365|0|365|365|0.9566 / 1.49336|365|365|

## 2 · 同一次拒读的两处标记 / Two probes for the same rejection

只列出现过的组合。T 是截图返回，E 是编码入口。没有同号入口时，E 保留 no_entry。
Only observed combinations appear. T is capture return, E is encoder entry. E records no_entry if the same ID never entered.

|Arm|Subset|T outcome|E outcome|Rejects|
|---|---:|---:|---:|---:|
|H|risk|check|hit|5|
|H|risk|different_call|hit|20|
|H|risk|hit|hit|329|
|H|all|different_call|hit|25|
|H|all|hit|hit|329|
|P4|risk|hit|hit|365|
|P4|all|hit|hit|365|

## 3 · 四种条件 / Four conditions

分母是标记图。Real 是原本就执行的前向。拒读计送达图，读取计实际来源；入口后替换仍按入口帧号核对。
The denominator is marked frames. Real counts forwards already executed. Rejections refer to delivered frames, reads to actual sources. A replacement retains the entry ID for this comparison.

|Arm|Rule|n|Real|Cache|No encode|Published|Live|Same reject|Other|Read|Same read|Later read|Δ|Δ read|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|E/risk|753|399|354|0|753|753|354|0|399|399|0|72|72|
|H|E/all|1661|1307|354|0|1661|1661|354|0|1307|1307|0|671|671|
|H|T/risk|750|399|351|0|750|750|329|20|399|398|1|72|72|
|H|T/all|1687|1316|370|1|1686|1677|329|25|1307|1306|1|671|671|
|P4|E/risk|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|E/all|1675|1310|365|0|1675|1675|365|0|1310|1310|0|793|793|
|P4|T/risk|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|T/all|1677|1310|367|0|1677|1677|365|0|1310|1310|0|793|793|

## 4 · 帧的用途 / Frame use

T 按所有截图，E 按实际入口。final 从入口继承类别，按最终帧核对用途和变化。末两行只列入口后发生替换的子集。
T includes every capture and E every observed entry. Final inherits the entry class but uses the actual encoded frame for consumption and changes. The last two rows per arm isolate replacements.

|Arm|Stage|Class|n|Real|Cache|No encode|Published|Live|Same reject|Other|Read|Same read|Later read|Δ|Δ read|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|T|all|7203|5967|1211|25|7178|3678|329|25|2459|2458|1|1574|1048|
|H|T|idle|2253|1419|834|0|2253|842|0|0|0|0|0|0|0|
|H|T|early|2055|2055|0|0|2055|0|0|0|0|0|0|526|0|
|H|T|read|1184|1177|7|0|1184|1159|0|0|1152|1152|0|377|377|
|H|T|check|937|917|19|1|936|927|0|5|908|908|0|599|599|
|H|T|risk|750|399|351|0|750|750|329|20|399|398|1|72|72|
|H|T|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|T|closed|24|0|0|24|0|0|0|0|0|0|0|0|0|
|H|E|idle|2287|1430|857|0|2287|865|0|0|0|0|0|0|0|
|H|E|early|2078|2078|0|0|2078|0|0|0|0|0|0|526|0|
|H|E|read|1152|1152|0|0|1152|1152|0|0|1152|1152|0|377|377|
|H|E|check|908|908|0|0|908|908|0|0|908|908|0|599|599|
|H|E|risk|753|399|354|0|753|753|354|0|399|399|0|72|72|
|H|E|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|E|closed|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|final|idle|2287|1430|857|0|2287|865|0|0|0|0|0|0|0|
|H|final|early|2078|2078|0|0|2078|0|0|0|0|0|0|526|0|
|H|final|read|1152|1152|0|0|1152|1152|0|0|1152|1152|0|377|377|
|H|final|check|908|908|0|0|908|908|0|0|908|908|0|599|599|
|H|final|risk|753|399|354|0|753|753|354|0|399|399|0|72|72|
|H|final|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|final|closed|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|entry|replaced|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|final|replaced|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|T|all|6672|5680|968|24|6648|3463|365|0|2462|2462|0|1574|1206|
|P4|T|idle|1755|1155|600|0|1755|633|0|0|0|0|0|0|0|
|P4|T|early|2059|2059|0|0|2059|0|0|0|0|0|0|368|0|
|P4|T|read|1157|1156|1|0|1157|1153|0|0|1152|1152|0|413|413|
|P4|T|check|910|908|2|0|910|910|0|0|908|908|0|721|721|
|P4|T|risk|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|T|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|T|closed|24|0|0|24|0|0|0|0|0|0|0|0|0|
|P4|E|idle|1760|1157|603|0|1760|636|0|0|0|0|0|0|0|
|P4|E|early|2061|2061|0|0|2061|0|0|0|0|0|0|368|0|
|P4|E|read|1152|1152|0|0|1152|1152|0|0|1152|1152|0|413|413|
|P4|E|check|908|908|0|0|908|908|0|0|908|908|0|721|721|
|P4|E|risk|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|E|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|E|closed|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|final|idle|1760|1157|603|0|1760|636|0|0|0|0|0|0|0|
|P4|final|early|2061|2061|0|0|2061|0|0|0|0|0|0|368|0|
|P4|final|read|1152|1152|0|0|1152|1152|0|0|1152|1152|0|413|413|
|P4|final|check|908|908|0|0|908|908|0|0|908|908|0|721|721|
|P4|final|risk|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|final|tie|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|final|closed|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|entry|replaced|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|final|replaced|0|0|0|0|0|0|0|0|0|0|0|0|0|

## 5 · 变图及无等待者的后续用途 / Changes and uses without a pending owner

无等待者意味着无法给实读或拒读分配探测时的调用。Δ no encode 包含在 Δ unread 中。Initial query 仅含首次提议输入。
With no pending owner, a later consumption or rejection has no call to assign at the probe. Δ no encode is contained in Δ unread. Initial query includes only inputs to the first proposal.

|Arm|Stage|Class|n|Check read|Initial query|Unassigned read|Unassigned reject|Discarded|Δ|Δ read|Δ unread|Δ no encode|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|T|idle|2253|0|0|0|0|0|0|0|0|0|
|H|T|early|2055|0|0|0|0|0|526|0|526|0|
|H|T|read|1184|0|528|0|0|0|377|377|0|0|
|H|T|check|937|908|0|0|0|0|599|599|0|0|
|H|T|risk|750|399|0|0|0|0|72|72|0|0|
|H|T|tie|0|0|0|0|0|0|0|0|0|0|
|H|T|closed|24|0|0|0|0|0|0|0|0|0|
|H|E|idle|2287|0|0|0|0|0|0|0|0|0|
|H|E|early|2078|0|0|0|0|0|526|0|526|0|
|H|E|read|1152|0|528|0|0|0|377|377|0|0|
|H|E|check|908|908|0|0|0|0|599|599|0|0|
|H|E|risk|753|399|0|0|0|0|72|72|0|0|
|H|E|tie|0|0|0|0|0|0|0|0|0|0|
|H|E|closed|0|0|0|0|0|0|0|0|0|0|
|H|final|idle|2287|0|0|0|0|0|0|0|0|0|
|H|final|early|2078|0|0|0|0|0|526|0|526|0|
|H|final|read|1152|0|528|0|0|0|377|377|0|0|
|H|final|check|908|908|0|0|0|0|599|599|0|0|
|H|final|risk|753|399|0|0|0|0|72|72|0|0|
|H|final|tie|0|0|0|0|0|0|0|0|0|0|
|H|final|closed|0|0|0|0|0|0|0|0|0|0|
|P4|T|idle|1755|0|0|0|0|0|0|0|0|0|
|P4|T|early|2059|0|0|0|0|0|368|0|368|0|
|P4|T|read|1157|0|528|0|0|0|413|413|0|0|
|P4|T|check|910|908|0|0|0|0|721|721|0|0|
|P4|T|risk|767|402|0|0|0|0|72|72|0|0|
|P4|T|tie|0|0|0|0|0|0|0|0|0|0|
|P4|T|closed|24|0|0|0|0|0|0|0|0|0|
|P4|E|idle|1760|0|0|0|0|0|0|0|0|0|
|P4|E|early|2061|0|0|0|0|0|368|0|368|0|
|P4|E|read|1152|0|528|0|0|0|413|413|0|0|
|P4|E|check|908|908|0|0|0|0|721|721|0|0|
|P4|E|risk|767|402|0|0|0|0|72|72|0|0|
|P4|E|tie|0|0|0|0|0|0|0|0|0|0|
|P4|E|closed|0|0|0|0|0|0|0|0|0|0|
|P4|final|idle|1760|0|0|0|0|0|0|0|0|0|
|P4|final|early|2061|0|0|0|0|0|368|0|368|0|
|P4|final|read|1152|0|528|0|0|0|413|413|0|0|
|P4|final|check|908|908|0|0|0|0|721|721|0|0|
|P4|final|risk|767|402|0|0|0|0|72|72|0|0|
|P4|final|tie|0|0|0|0|0|0|0|0|0|0|
|P4|final|closed|0|0|0|0|0|0|0|0|0|0|

## 6 · 标记属于哪次检查 / Marks by pending check

Checks 含没有标记的调用，Marked calls 为有标记的调用。每个调用可有多帧。每个条件的六组可逐列加回条件表。
Checks includes calls without marks; Marked calls have at least one mark. A call may have several frames. The six groups per condition sum to the condition table column by column.

|Arm|Kind|Position|Rule|Checks|Marked calls|n|Real|Cache|No encode|Published|Live|Same reject|Other|Read|Same read|Later read|Δ|Δ read|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|open|initial|E/risk|528|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|after_wait|E/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|E/risk|164|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|after_wait|E/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|E/risk|216|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|after_wait|E/risk|399|399|753|399|354|0|753|753|354|0|399|399|0|72|72|
|H|open|initial|E/all|528|528|528|528|0|0|528|528|0|0|528|528|0|379|379|
|H|open|after_wait|E/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|E/all|164|164|164|164|0|0|164|164|0|0|164|164|0|90|90|
|H|page|after_wait|E/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|E/all|216|216|216|216|0|0|216|216|0|0|216|216|0|130|130|
|H|save|after_wait|E/all|399|399|753|399|354|0|753|753|354|0|399|399|0|72|72|
|H|open|initial|T/risk|528|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|after_wait|T/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|T/risk|164|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|after_wait|T/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|T/risk|216|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|after_wait|T/risk|399|398|750|399|351|0|750|750|329|20|399|398|1|72|72|
|H|open|initial|T/all|528|528|546|536|9|1|545|537|0|0|528|528|0|379|379|
|H|open|after_wait|T/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|T/all|164|164|165|165|0|0|165|164|0|0|164|164|0|90|90|
|H|page|after_wait|T/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|T/all|216|216|223|216|7|0|223|223|0|3|216|216|0|130|130|
|H|save|after_wait|T/all|399|398|753|399|354|0|753|753|329|22|399|398|1|72|72|
|P4|open|initial|E/risk|528|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|after_wait|E/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|E/risk|164|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|after_wait|E/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|E/risk|216|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|after_wait|E/risk|402|402|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|open|initial|E/all|528|528|528|528|0|0|528|528|0|0|528|528|0|431|431|
|P4|open|after_wait|E/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|E/all|164|164|164|164|0|0|164|164|0|0|164|164|0|121|121|
|P4|page|after_wait|E/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|E/all|216|216|216|216|0|0|216|216|0|0|216|216|0|169|169|
|P4|save|after_wait|E/all|402|402|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|open|initial|T/risk|528|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|after_wait|T/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|T/risk|164|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|after_wait|T/risk|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|T/risk|216|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|after_wait|T/risk|402|402|767|402|365|0|767|767|365|0|402|402|0|72|72|
|P4|open|initial|T/all|528|528|529|528|1|0|529|529|0|0|528|528|0|431|431|
|P4|open|after_wait|T/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|T/all|164|164|164|164|0|0|164|164|0|0|164|164|0|121|121|
|P4|page|after_wait|T/all|0|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|T/all|216|216|217|216|1|0|217|217|0|0|216|216|0|169|169|
|P4|save|after_wait|T/all|402|402|767|402|365|0|767|767|365|0|402|402|0|72|72|

## 7 · 合格截图和发布 / Eligible captures and publications

Before 和 Tied 以外层读取进入为界。Later 为进入后首次合格返回。Read first、Read later 和 Read first live 分别比较本次实读与首张、后首张和首个真实同代发布。
Before and Tied refer to outer read entry. Later is the first eligible return strictly after entry. Read first, Read later and Read first live compare this call's consumption with the initial capture, later return and first real current-generation publication.

|Arm|Kind|Position|Checks|Return before|Tied|Later in call|Later after exit|No later|Read first|Read later|Read first live|Live before|Skipped any|Frames skipped|With reject|Rejects|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|open|initial|528|0|0|528|0|0|528|528|528|0|0|0|0|0|
|H|open|after_wait|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|164|0|0|164|0|0|164|164|164|0|0|0|0|0|
|H|page|after_wait|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|216|0|0|216|0|0|216|216|216|0|0|0|0|0|
|H|save|after_wait|399|26|0|398|1|0|45|69|399|0|354|354|354|354|
|P4|open|initial|528|0|0|528|0|0|528|528|528|0|0|0|0|0|
|P4|open|after_wait|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|164|0|0|164|0|0|164|164|164|0|0|0|0|0|
|P4|page|after_wait|0|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|216|0|0|216|0|0|216|216|216|0|0|0|0|0|
|P4|save|after_wait|402|0|0|402|0|0|37|37|402|0|365|365|365|365|

## 8 · 逐检查的图 / Frames per check

每次检查独立计数。Same、Other 和 Later 以该图 T 时刻的等待者为准。没有首张后续返回时不为该集合补图。
Count each check separately. Same, Other and Later use the owner at that frame's T. A missing later return contributes no substitute frame.

|Arm|Kind|Position|Set|n|Real|Cache|No encode|Published|Live|Same reject|Other|Read|Same read|Later read|Δ|Δ read|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|open|initial|first_frame|528|528|0|0|528|528|0|0|528|528|0|379|379|
|H|open|initial|first_later_frame|528|528|0|0|528|528|0|0|528|528|0|379|379|
|H|open|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|initial|read_frame|528|528|0|0|528|528|0|0|528|528|0|379|379|
|H|open|after_wait|first_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|after_wait|first_later_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|after_wait|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|open|after_wait|read_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|first_frame|164|164|0|0|164|164|0|0|164|164|0|90|90|
|H|page|initial|first_later_frame|164|164|0|0|164|164|0|0|164|164|0|90|90|
|H|page|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|initial|read_frame|164|164|0|0|164|164|0|0|164|164|0|90|90|
|H|page|after_wait|first_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|after_wait|first_later_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|after_wait|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|page|after_wait|read_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|first_frame|216|216|0|0|216|216|0|0|216|216|0|130|130|
|H|save|initial|first_later_frame|216|216|0|0|216|216|0|0|216|216|0|130|130|
|H|save|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|H|save|initial|read_frame|216|216|0|0|216|216|0|0|216|216|0|130|130|
|H|save|after_wait|first_frame|399|45|354|0|399|399|329|25|45|44|1|45|45|
|H|save|after_wait|first_later_frame|399|69|330|0|399|399|329|0|69|69|0|50|50|
|H|save|after_wait|skipped_frames|354|0|354|0|354|354|329|25|0|0|0|0|0|
|H|save|after_wait|read_frame|399|399|0|0|399|399|0|0|399|398|1|72|72|
|P4|open|initial|first_frame|528|528|0|0|528|528|0|0|528|528|0|431|431|
|P4|open|initial|first_later_frame|528|528|0|0|528|528|0|0|528|528|0|431|431|
|P4|open|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|initial|read_frame|528|528|0|0|528|528|0|0|528|528|0|431|431|
|P4|open|after_wait|first_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|after_wait|first_later_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|after_wait|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|open|after_wait|read_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|first_frame|164|164|0|0|164|164|0|0|164|164|0|121|121|
|P4|page|initial|first_later_frame|164|164|0|0|164|164|0|0|164|164|0|121|121|
|P4|page|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|initial|read_frame|164|164|0|0|164|164|0|0|164|164|0|121|121|
|P4|page|after_wait|first_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|after_wait|first_later_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|after_wait|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|page|after_wait|read_frame|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|first_frame|216|216|0|0|216|216|0|0|216|216|0|169|169|
|P4|save|initial|first_later_frame|216|216|0|0|216|216|0|0|216|216|0|169|169|
|P4|save|initial|skipped_frames|0|0|0|0|0|0|0|0|0|0|0|0|0|
|P4|save|initial|read_frame|216|216|0|0|216|216|0|0|216|216|0|169|169|
|P4|save|after_wait|first_frame|402|37|365|0|402|402|365|0|37|37|0|37|37|
|P4|save|after_wait|first_later_frame|402|37|365|0|402|402|365|0|37|37|0|37|37|
|P4|save|after_wait|skipped_frames|365|0|365|0|365|365|365|0|0|0|0|0|0|
|P4|save|after_wait|read_frame|402|402|0|0|402|402|0|0|402|402|0|72|72|

## 9 · 检查时钟 / Check clocks

进入至实读按调用计，拒读至实读按每次拒读计。保留同次调用内的全部拒读。
Entry to read counts calls. Rejection to read counts each rejection, retaining repeated rejections within a call.

|Arm|Kind|Position|Origin → read|n|Measured|<30|P50|P95|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H|open|initial|entry_to_read|528|528|186|33.2025|44.703885|
|H|open|initial|rejection_to_read|0|0|0|—|—|
|H|open|after_wait|entry_to_read|0|0|0|—|—|
|H|open|after_wait|rejection_to_read|0|0|0|—|—|
|H|page|initial|entry_to_read|164|164|39|36.4006|47.173005|
|H|page|initial|rejection_to_read|0|0|0|—|—|
|H|page|after_wait|entry_to_read|0|0|0|—|—|
|H|page|after_wait|rejection_to_read|0|0|0|—|—|
|H|save|initial|entry_to_read|216|216|52|36.47075|47.382525|
|H|save|initial|rejection_to_read|0|0|0|—|—|
|H|save|after_wait|entry_to_read|399|399|186|30.1176|36.37404|
|H|save|after_wait|rejection_to_read|354|354|331|26.4832|30.45507|
|P4|open|initial|entry_to_read|528|528|289|29.2465|40.23975|
|P4|open|initial|rejection_to_read|0|0|0|—|—|
|P4|open|after_wait|entry_to_read|0|0|0|—|—|
|P4|open|after_wait|rejection_to_read|0|0|0|—|—|
|P4|page|initial|entry_to_read|164|164|91|29.04605|46.32236|
|P4|page|initial|rejection_to_read|0|0|0|—|—|
|P4|page|after_wait|entry_to_read|0|0|0|—|—|
|P4|page|after_wait|rejection_to_read|0|0|0|—|—|
|P4|save|initial|entry_to_read|216|216|130|28.0382|41.42195|
|P4|save|initial|rejection_to_read|0|0|0|—|—|
|P4|save|after_wait|entry_to_read|402|402|157|30.35685|36.644605|
|P4|save|after_wait|rejection_to_read|365|365|363|22.4112|25.75852|

## 10 · 拒读时下一帧的进度 / Next capture at rejection

按紧邻拒读送达图的下一张图比较开始或返回时刻。最后三列为相同拒读集合，不重复加总。
Compare start or return of the capture immediately following the rejected delivered frame. The last three columns repeat the same rejection set.

|Arm|Boundary|Rejects|Earlier|Tied|Later|Missing|Reject → read P50 / P95|Measured|<30|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|next_start|354|354|0|0|0|26.4832 / 30.45507|354|331|
|H|next_end|354|0|0|354|0|26.4832 / 30.45507|354|331|
|P4|next_start|365|365|0|0|0|22.4112 / 25.75852|365|363|
|P4|next_end|365|0|0|365|0|22.4112 / 25.75852|365|363|

## 11 · 动作时钟 / Action clocks

issue 是派发开始，sent 是派发返回。分别计至首个合格真实同代发布、首次实读、末次判定。中断保存没有检查，仍计动作总数。
Issue is dispatch start; sent is dispatch return. Endpoints are the first eligible real publication in the current generation, first read and last verdict. Interrupted saves remain in the denominator with no check.

|Arm|Action|Interval|No check|n|Measured|<30|P50|P95|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H|open|issue_to_publication|0|528|528|0|53.102|72.151165|
|H|open|issue_to_read|0|528|528|0|53.1278|72.18033|
|H|open|issue_to_verdict|0|528|528|0|53.37095|72.44413|
|H|open|sent_to_publication|0|528|528|186|33.1981|44.69892|
|H|open|sent_to_read|0|528|528|185|33.22305|44.7229|
|H|open|sent_to_verdict|0|528|528|180|33.4409|44.97682|
|H|page|issue_to_publication|0|164|164|0|54.64205|71.731345|
|H|page|issue_to_read|0|164|164|0|54.66415|71.757915|
|H|page|issue_to_verdict|0|164|164|0|54.89025|71.98736|
|H|page|sent_to_publication|0|164|164|39|36.39255|47.16307|
|H|page|sent_to_read|0|164|164|39|36.41725|47.18755|
|H|page|sent_to_verdict|0|164|164|39|36.658|47.40185|
|H|save|issue_to_publication|24|240|216|0|111.47|144.454275|
|H|save|issue_to_read|24|240|216|0|111.4968|144.479675|
|H|save|issue_to_verdict|24|240|216|0|126.04505|294.844|
|H|save|sent_to_publication|24|240|216|52|36.4615|47.370725|
|H|save|sent_to_read|24|240|216|51|36.4931|47.3941|
|H|save|sent_to_verdict|24|240|216|23|43.3763|210.896325|
|P4|open|issue_to_publication|0|528|528|0|47.877|72.11026|
|P4|open|issue_to_read|0|528|528|0|47.8998|72.15001|
|P4|open|issue_to_verdict|0|528|528|0|48.08705|72.460045|
|P4|open|sent_to_publication|0|528|528|290|29.24015|40.23477|
|P4|open|sent_to_read|0|528|528|287|29.2631|40.274435|
|P4|open|sent_to_verdict|0|528|528|282|29.45145|40.58254|
|P4|page|issue_to_publication|0|164|164|0|48.05015|73.283395|
|P4|page|issue_to_read|0|164|164|0|48.0727|73.320595|
|P4|page|issue_to_verdict|0|164|164|0|48.2499|73.615485|
|P4|page|sent_to_publication|0|164|164|91|29.03925|46.30529|
|P4|page|sent_to_read|0|164|164|91|29.06165|46.34572|
|P4|page|sent_to_verdict|0|164|164|88|29.2431|46.659055|
|P4|save|issue_to_publication|24|240|216|0|96.60395|142.610175|
|P4|save|issue_to_read|24|240|216|0|96.62885|142.646925|
|P4|save|issue_to_verdict|24|240|216|0|113.59955|300.715625|
|P4|save|sent_to_publication|24|240|216|129|28.033|41.4167|
|P4|save|sent_to_read|24|240|216|129|28.05695|41.439875|
|P4|save|sent_to_verdict|24|240|216|62|33.9662|208.396725|

## 12 · 导航时钟 / Navigation clocks

除末两项从改口提交计时，其余均从原查询开始计时。前五项取首次提议所用的实读图。
The last two intervals per arm start at revision submission; all others start at the original query. The first five refer to the frame consumed for the first proposal.

|Arm|Interval|n|Measured|<30|P50|P95|
|---|---:|---:|---:|---:|---:|---:|
|H|to_capture_start|528|528|527|4.5654|15.895955|
|H|to_capture_end|528|528|495|19.20265|31.03271|
|H|to_prediction|528|528|223|30.38005|42.17435|
|H|to_publication|528|528|217|30.40595|42.19924|
|H|to_read|528|528|211|30.432|42.223965|
|H|to_first_proposal|528|528|164|30.81945|42.599945|
|H|to_ready|528|528|139|31.1014|72.25425|
|H|first_issue|528|528|135|31.1472|72.31287|
|H|to_open_issue|528|528|81|36.4641|107.39997|
|H|to_open_return|528|528|0|57.79475|135.27561|
|H|accept|528|528|0|94.29025|176.19127|
|H|to_end|528|528|0|94.2961|176.20059|
|H|revision_to_first_issue|24|24|8|31.18525|39.000795|
|H|revision_to_accept|24|24|0|79.915|149.32922|
|P4|to_capture_start|528|528|525|8.25005|12.08402|
|P4|to_capture_end|528|528|508|24.0033|29.747105|
|P4|to_prediction|528|528|242|30.14575|36.27742|
|P4|to_publication|528|528|240|30.1663|36.308315|
|P4|to_read|528|528|237|30.1886|36.346365|
|P4|to_first_proposal|528|528|192|30.56275|36.91479|
|P4|to_ready|528|528|158|30.86305|68.181575|
|P4|first_issue|528|528|156|30.8957|68.234145|
|P4|to_open_issue|528|528|96|35.2508|108.123945|
|P4|to_open_return|528|528|0|58.4711|140.541375|
|P4|accept|528|528|0|88.42775|169.73454|
|P4|to_end|528|528|0|88.437|169.74144|
|P4|revision_to_first_issue|24|24|8|30.58185|36.6892|
|P4|revision_to_accept|24|24|0|80.13615|121.48906|

## 13 · 分层 / Strata

分臂按轮次、布局和会话位置列出四种条件。会话位置从 0 开始。各行共享原读取与导航时钟，不表示各条件下重新运行。
Conditions are grouped within arm by wave, layout and session position. Positions start at 0. Rows share the observed read and navigation clocks; no conditions were rerun.

|Arm|Stratum|Sessions|Frames|Real|Read|Check read|Rejects|Rule|Marks|Hits|Other|Marked real|Marked cache|Marked read|Marked Δ read|First issue <30|Accept <30|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|H|all|24|7203|5967|2459|1307|354|E/risk|753|354|0|399|354|399|72|135|0|
|H|all|24|7203|5967|2459|1307|354|E/all|1661|354|0|1307|354|1307|671|135|0|
|H|all|24|7203|5967|2459|1307|354|T/risk|750|329|20|399|351|399|72|135|0|
|H|all|24|7203|5967|2459|1307|354|T/all|1687|329|25|1316|370|1307|671|135|0|
|H|wave:1|12|3602|2986|1235|659|180|E/risk|385|180|0|205|180|205|36|75|0|
|H|wave:1|12|3602|2986|1235|659|180|E/all|839|180|0|659|180|659|335|75|0|
|H|wave:1|12|3602|2986|1235|659|180|T/risk|383|163|13|205|178|205|36|75|0|
|H|wave:1|12|3602|2986|1235|659|180|T/all|853|163|17|664|188|659|335|75|0|
|H|wave:2|12|3601|2981|1224|648|174|E/risk|368|174|0|194|174|194|36|60|0|
|H|wave:2|12|3601|2981|1224|648|174|E/all|822|174|0|648|174|648|336|60|0|
|H|wave:2|12|3601|2981|1224|648|174|T/risk|367|166|7|194|173|194|36|60|0|
|H|wave:2|12|3601|2981|1224|648|174|T/all|834|166|8|652|182|648|336|60|0|
|H|layout:416332|4|1166|965|409|217|59|E/risk|128|59|0|69|59|69|12|25|0|
|H|layout:416332|4|1166|965|409|217|59|E/all|276|59|0|217|59|217|114|25|0|
|H|layout:416332|4|1166|965|409|217|59|T/risk|127|56|2|69|58|69|12|25|0|
|H|layout:416332|4|1166|965|409|217|59|T/all|281|56|3|217|63|217|114|25|0|
|H|layout:416333|4|1200|1001|412|220|61|E/risk|129|61|0|68|61|68|12|19|0|
|H|layout:416333|4|1200|1001|412|220|61|E/all|281|61|0|220|61|220|101|19|0|
|H|layout:416333|4|1200|1001|412|220|61|T/risk|127|53|6|68|59|68|12|19|0|
|H|layout:416333|4|1200|1001|412|220|61|T/all|284|53|8|222|62|220|101|19|0|
|H|layout:416334|4|1193|997|413|221|58|E/risk|123|58|0|65|58|65|12|25|0|
|H|layout:416334|4|1193|997|413|221|58|E/all|279|58|0|221|58|221|120|25|0|
|H|layout:416334|4|1193|997|413|221|58|T/risk|123|55|3|65|58|65|12|25|0|
|H|layout:416334|4|1193|997|413|221|58|T/all|281|55|3|221|60|221|120|25|0|
|H|layout:416335|4|1209|1001|415|223|64|E/risk|135|64|0|71|64|71|12|27|0|
|H|layout:416335|4|1209|1001|415|223|64|E/all|287|64|0|223|64|223|106|27|0|
|H|layout:416335|4|1209|1001|415|223|64|T/risk|135|59|4|71|64|71|12|27|0|
|H|layout:416335|4|1209|1001|415|223|64|T/all|291|59|5|223|68|223|106|27|0|
|H|layout:416336|4|1227|1025|417|225|59|E/risk|124|59|0|65|59|65|12|31|0|
|H|layout:416336|4|1227|1025|417|225|59|E/all|284|59|0|225|59|225|116|31|0|
|H|layout:416336|4|1227|1025|417|225|59|T/risk|124|56|3|65|59|65|12|31|0|
|H|layout:416336|4|1227|1025|417|225|59|T/all|292|56|3|231|61|225|116|31|0|
|H|layout:416337|4|1208|978|393|201|53|E/risk|114|53|0|61|53|61|12|8|0|
|H|layout:416337|4|1208|978|393|201|53|E/all|254|53|0|201|53|201|114|8|0|
|H|layout:416337|4|1208|978|393|201|53|T/risk|114|50|2|61|53|61|12|8|0|
|H|layout:416337|4|1208|978|393|201|53|T/all|258|50|3|202|56|201|114|8|0|
|H|session:0|12|3685|3023|1221|645|174|E/risk|365|174|0|191|174|191|36|70|0|
|H|session:0|12|3685|3023|1221|645|174|E/all|819|174|0|645|174|645|277|70|0|
|H|session:0|12|3685|3023|1221|645|174|T/risk|364|160|11|191|173|191|36|70|0|
|H|session:0|12|3685|3023|1221|645|174|T/all|828|160|14|647|181|645|277|70|0|
|H|session:1|12|3518|2944|1238|662|180|E/risk|388|180|0|208|180|208|36|65|0|
|H|session:1|12|3518|2944|1238|662|180|E/all|842|180|0|662|180|662|394|65|0|
|H|session:1|12|3518|2944|1238|662|180|T/risk|386|169|9|208|178|208|36|65|0|
|H|session:1|12|3518|2944|1238|662|180|T/all|859|169|11|669|189|662|394|65|0|
|P4|all|24|6672|5680|2462|1310|365|E/risk|767|365|0|402|365|402|72|156|0|
|P4|all|24|6672|5680|2462|1310|365|E/all|1675|365|0|1310|365|1310|793|156|0|
|P4|all|24|6672|5680|2462|1310|365|T/risk|767|365|0|402|365|402|72|156|0|
|P4|all|24|6672|5680|2462|1310|365|T/all|1677|365|0|1310|367|1310|793|156|0|
|P4|wave:1|12|3317|2826|1235|659|187|E/risk|392|187|0|205|187|205|36|93|0|
|P4|wave:1|12|3317|2826|1235|659|187|E/all|846|187|0|659|187|659|396|93|0|
|P4|wave:1|12|3317|2826|1235|659|187|T/risk|392|187|0|205|187|205|36|93|0|
|P4|wave:1|12|3317|2826|1235|659|187|T/all|848|187|0|659|189|659|396|93|0|
|P4|wave:2|12|3355|2854|1227|651|178|E/risk|375|178|0|197|178|197|36|63|0|
|P4|wave:2|12|3355|2854|1227|651|178|E/all|829|178|0|651|178|651|397|63|0|
|P4|wave:2|12|3355|2854|1227|651|178|T/risk|375|178|0|197|178|197|36|63|0|
|P4|wave:2|12|3355|2854|1227|651|178|T/all|829|178|0|651|178|651|397|63|0|
|P4|layout:416332|4|1091|933|408|216|61|E/risk|129|61|0|68|61|68|12|37|0|
|P4|layout:416332|4|1091|933|408|216|61|E/all|277|61|0|216|61|216|138|37|0|
|P4|layout:416332|4|1091|933|408|216|61|T/risk|129|61|0|68|61|68|12|37|0|
|P4|layout:416332|4|1091|933|408|216|61|T/all|277|61|0|216|61|216|138|37|0|
|P4|layout:416333|4|1091|932|411|219|59|E/risk|126|59|0|67|59|67|12|28|0|
|P4|layout:416333|4|1091|932|411|219|59|E/all|278|59|0|219|59|219|138|28|0|
|P4|layout:416333|4|1091|932|411|219|59|T/risk|126|59|0|67|59|67|12|28|0|
|P4|layout:416333|4|1091|932|411|219|59|T/all|278|59|0|219|59|219|138|28|0|
|P4|layout:416334|4|1113|952|415|223|61|E/risk|128|61|0|67|61|67|12|30|0|
|P4|layout:416334|4|1113|952|415|223|61|E/all|284|61|0|223|61|223|132|30|0|
|P4|layout:416334|4|1113|952|415|223|61|T/risk|128|61|0|67|61|67|12|30|0|
|P4|layout:416334|4|1113|952|415|223|61|T/all|284|61|0|223|61|223|132|30|0|
|P4|layout:416335|4|1108|943|413|221|63|E/risk|132|63|0|69|63|69|12|23|0|
|P4|layout:416335|4|1108|943|413|221|63|E/all|284|63|0|221|63|221|137|23|0|
|P4|layout:416335|4|1108|943|413|221|63|T/risk|132|63|0|69|63|69|12|23|0|
|P4|layout:416335|4|1108|943|413|221|63|T/all|285|63|0|221|64|221|137|23|0|
|P4|layout:416336|4|1165|992|416|224|59|E/risk|123|59|0|64|59|64|12|18|0|
|P4|layout:416336|4|1165|992|416|224|59|E/all|283|59|0|224|59|224|127|18|0|
|P4|layout:416336|4|1165|992|416|224|59|T/risk|123|59|0|64|59|64|12|18|0|
|P4|layout:416336|4|1165|992|416|224|59|T/all|283|59|0|224|59|224|127|18|0|
|P4|layout:416337|4|1104|928|399|207|62|E/risk|129|62|0|67|62|67|12|20|0|
|P4|layout:416337|4|1104|928|399|207|62|E/all|269|62|0|207|62|207|121|20|0|
|P4|layout:416337|4|1104|928|399|207|62|T/risk|129|62|0|67|62|67|12|20|0|
|P4|layout:416337|4|1104|928|399|207|62|T/all|270|62|0|207|63|207|121|20|0|
|P4|session:0|12|3384|2872|1232|656|180|E/risk|382|180|0|202|180|202|36|83|0|
|P4|session:0|12|3384|2872|1232|656|180|E/all|836|180|0|656|180|656|367|83|0|
|P4|session:0|12|3384|2872|1232|656|180|T/risk|382|180|0|202|180|202|36|83|0|
|P4|session:0|12|3384|2872|1232|656|180|T/all|836|180|0|656|180|656|367|83|0|
|P4|session:1|12|3288|2808|1230|654|185|E/risk|385|185|0|200|185|200|36|73|0|
|P4|session:1|12|3288|2808|1230|654|185|E/all|839|185|0|654|185|654|426|73|0|
|P4|session:1|12|3288|2808|1230|654|185|T/risk|385|185|0|200|185|200|36|73|0|
|P4|session:1|12|3288|2808|1230|654|185|T/all|841|185|0|654|187|654|426|73|0|
