# M2 独立验收登记

参见[混合持续时长训练设计](REVISION_MEMORY_TRAIN_MIXED_PLAN.md)。本次对三组封存权重做独立验收，训练方已知开发结果。开发走 0–31 号，训练以 0–239 号核对完整历史字节。正式授权时，每个域按顺序取 0–47 号全部 48 个场景。regular、contact、long、rate、style、late 各有 4 种方向历史，三组初始化与底层场景配对。每次预注册的 12 种读写方法分别保留 192 项读出，合计 41,472 个模型与输入组合。场景为独立抽样单位，不合并开发与正式结果。

优先比较同预算的 learned 与 additive、gap、time、diff，另列用颜色模板的 tag、pixel 和其他登记对照。no_pair 使用专门训练的无互补监督权重写入与读取，其余模型按同一共享读出。全存和离线真索引不属于同预算。按实体持续时长验收是否**每个事件都留到一张**，另报读对两个方向的次数，误选同一段事件的两张、没有覆盖却碰巧读对、两次都在同一侧且无缝接触的表现。逐场景统计四历史全覆盖及四历史方向全对，按 3 个初始化先场景内平均，再对 48 个场景等权。差值均以 learned 减对照，以场景为单位做配对重采样 2,000 次，随机种子 29122026，百分位 2.5% 和 97.5%。记录只改变目标历史时回答是否变化、改变无关事件时能否稳定。

真实动作只测 learned 主臂，与按顺序配对的已冻结 731229、731230、731231 号 full neural 快控相接。所有域均跑 48 场 × 4 历史 × 4 要求 × 2 换位 × 3 配对，共 27,648 个闭环。每条独立产生历史后的控制轨迹，保存原始提议、签发和物理裁判结果，不复用命令。逐场景 16 项全成按两种换位单独计算。按“读对但动作失败”“读错却动作全部完成”核对从证据到操作的差距。此处未增加中途改口，也不比较不同行动策略。

按相同完整长度的历史分批，逐格送入当下画面与自首帧起算的时间，查询后才提供相对负时钟。每张候选的保留不查询流总长。每种方法、域、种子，固定场景 0 的 4 种历史另做单行重算，记录选帧、覆盖或离散方向差异。浮点引起的同内容等效帧交换不更换原分数。若单行和批量离散动作方向不同，停止并保留证据。固定重查后缀、已到前缀、完整历史哈希、动作和独立队列重放。预留域若发生故障，先记录后处理，不根据分数调参。

~~~text
python -m openskydive.revision_memory.eval_mixed dev --out artifacts/judge/mixed-dev
python -m openskydive.revision_memory.eval_mixed lock --out artifacts/judge/mixed-lock.json
python -m openskydive.revision_memory.eval_mixed heldout --lock artifacts/judge/mixed-lock.json --out artifacts/judge/mixed
python -m openskydive.revision_memory.eval_mixed check --out artifacts/judge/mixed
~~~
