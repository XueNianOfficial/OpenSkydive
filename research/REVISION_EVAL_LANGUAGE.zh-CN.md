# L1 独立裁判与中文数据

配套[中文异步协议](REVISION_LANGUAGE_REGISTER.zh-CN.md)。本说明记录如何从匿名日志还原命令、复核时钟、区分意图与动作。它不改变采样、提示、权重、窗口和主分母。

## 判分的时间原点

所有分支先按第一次亮起的卡片行动。用户的中文在第 2 或第 4 格到达。判分要求从**文字到达**那格生效。观察模型计算要多久、什么时候能用答复，属于待测现象。若把判分切换时刻推到模型答复之后，恰好会漏掉这段时间里放错、继续移动或不能保持的错误。

旧命令若在收件格恰好生效，按先结算再收件处理。早先发送、随后才到达的移动按队列继续。两种派发都不清空队列。模型没答复前，继续组照旧要求发送保护后的命令，冻结组仍然每格判断、只发等待。采用模型结果后优先级按最新文本类别。若模型认为需要澄清，余下的格只派发等待。文字要求保持时无需松手。要求取消时必须发送一次 ESC。二者不能互相替代。

每条明确句以 8 项全成作为严格指标。两种相反的历史各配换位与不换位，另有两个收件时刻。每项都按自己的轨迹重建物理队列。一个中文调用共享八个分支，不能将这八个相互相关的分支算作八个独立的语言样本。

## 合成句与封存

输入共 92 条，80 条明确请求分为五个等大类别，12 条信息不足或条件冲突的句子只观察模型是否要求澄清。两张无标签表使用同一上下文，拼接后一起乱序。模型只接收上下文、句子和共同提示，不输入文件名、编号和标签。类别 first 与 keep 都维持原始物理目标，但前者是明确指明第一次，后者是沿用已有要求。分别公布五类文本准确度和动作等价准确度。逐句语义不表示允许任何系统级操作。

- [明确句输入](revision_evidence/language_inputs/inputs.json) 与[歧义诊断输入](revision_evidence/language_inputs/unclear.json)用于冻结语言接口。
- [单列人工答案](revision_evidence/language_inputs/labels.json)只供计分。它只覆盖明确句。[清单](revision_evidence/language_inputs/manifest.json)的原始 SHA-256 为 4fb73f6258ae3f732c7ae7e98dc8fea4c5403c5da3a7d499cd5f037653063f5d。
- 所有句子均为项目原创合成文本。按委托将句子、答案和匿名计数一并提供。再评其他模型时应避免将同一句用作调参和独立验收。

## 复核层次

逐条检查固定乱序、模式次序、上下文分配和对应权重。先核对六个候选词元的最高分和模型预测。完整词表的第一名是否符合六个字母要求单独统计。检查每格开始、实际发出、模拟推进的相对顺序，排除未到答案提前参与动作，统计决策相对于理想 50 毫秒时钟的偏移。记录八分支内的共同延迟，界面动作实际生效沿用模拟执行队列。

从每次调用的动作前缀、实际可用格和预测重播原策略，原始提议、协议保护、最终派发逐格比对。全部分支包括歧义句都做此检查。只有 80 条明确句另做物理验收。每个测量来源各保留七条可比较记录。

| 记录 | 语义来源 | 何时采用 |
| --- | --- | --- |
| timed | 实测预测与实际派发 | 前台实际采用格 |
| instant_gold | 人工正确类别 | 文字到达格 |
| instant_prediction | 实测预测 | 文字到达格 |
| same_grid_continue、same_grid_freeze | 同一次实测预测，分别继续或冻结 | 到达格加上前台实测延迟除以 50 毫秒并向上取整 |
| same_slot_continue、same_slot_freeze | 同一次实测预测，分别继续或冻结 | 固定为该来源的实际采用格 |

两种模式各自测量一次，需要先检查两次预测能否一致。统计同预测子集时单列分母。固定预测和延迟下的策略差异属于离线干预。可复算反事实总数为 80 × 2 × 8 × 7，其中含原有 timed，不是额外观测到的 8,960 次独立中文调用。

## 命令

完整日志位于本地。对已经存在的授权运行使用原协议锁、原始轨迹和独立标签表。可移植小表的命令无需模型或 GPU。

~~~text
python -m openskydive.revision_memory.score_language --trace-dir artifacts/language/formal01 --language-lock artifacts/language/lock01/protocol.json --bundle research/revision_evidence/language_inputs --out artifacts/judge/language-recheck
python -m openskydive.revision_memory.report_revision verify-language --out research/revision_evidence/language
~~~
