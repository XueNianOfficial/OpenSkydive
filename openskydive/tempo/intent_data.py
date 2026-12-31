"""Original, deterministic Chinese utterances. No model output or external corpus is read."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import random
import unicodedata

from ..revision_memory.time_worker import LABELS

SPLITS = ("train", "cal", "dev")
# Per active intent: half of these have a paired ambiguous counterpart.
COUNTS = (3200, 400, 400)
DATA_SEEDS = (861001, 861002, 861003)


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    family: str
    pair: str = ""


def identity(text: str) -> str:
    """For overlap checks, even a punctuation-only variation counts as the same sentence."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def digest(rows) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(("\t".join((row.text, row.label, row.family, row.pair)) + "\n").encode("utf8"))
    return h.hexdigest()


def _words(s: str) -> tuple[str, ...]:
    return tuple(s.split())


# Separate banks of target descriptions, hold instructions and cancellation instructions.
# The same five actions supply both sides of every minimal pair.
_FIRST = (
    _words("第一次亮的 第一回闪的 第1次亮起的 第一张亮过的 头回亮的 头一个闪的 头一回有光的 "
           "先亮的那张 先发光的卡片 最先亮起来的 最早亮的那一个 最初亮的那张 先前闪亮的第一张 "
           "较早亮的卡片 早一些发光的那个 先闪过的那张 前一次亮的那张 前面先亮的那张 首次出现亮光的 "
           "首个亮的卡 第一波亮的那张 第一张 最先的那张 开头发亮的那张 首先闪过的 原先定的第一张"),
    _words("第一回有亮光的 最早闪过的卡片 头一次亮起的目标 先发亮的那一张 先前那次亮灯的 "
           "两张里先亮的 排第一亮的那张 首轮点亮的那张 打头亮的那一个"),
    _words("第一个亮起来的选项 两次中前一次亮的 较早闪光的那一块 那张率先变亮的 "
           "论先后排在第一位的 最开头闪的那一个 首回发亮的卡片 先亮起来的那块区域 亮得早的那张"),
)
_SECOND = (
    _words("第二次亮的 第二回闪的 第2次亮起的 第二张亮过的 第二个闪光的 后来亮的那张 后亮的那个 "
           "后闪的目标 后发光的那一张 后面亮起来的 后一次亮的那张 较晚出现亮光的那个 最晚亮的那一个 "
           "最迟闪的那张 最后亮的那一张 迟一点亮的那张 晚一些发光的卡 末次闪亮的那张 第二波亮的 "
           "接着亮的第二张 随后才亮的卡片 第二张 后闪过的那一张 排第二的那个"),
    _words("那张后发亮的 两张里晚亮的 第二回有亮光的 末尾亮起来的那张 较迟闪过的卡片 "
           "之后才亮的那一张 晚些闪的卡 第二轮点亮的那张 按亮起次序排第二的"),
    _words("两次中后一次亮的 亮得晚的那张 排第二亮起来的选项 最后才闪光的那一块 "
           "随后发亮的卡片 晚一步闪的那一个 靠后闪亮的那块区域 两张之中后闪的 第二个亮灯的目标"),
)
_TIME = (
    _words("一秒前亮的那张 上一秒亮的那一个 前一秒亮的卡片 1秒之前闪的那张 刚才一秒前亮起来的 "
           "我开口前一秒亮的 我说话前一秒亮的那一张 说这句话前一秒闪的 从现在倒推一秒亮的 "
           "现在往前数一秒亮的那张 往回推一秒时亮的那个 大概一秒之前亮的那张 约1秒前闪过的那张 "
           "一秒钟前发亮的那个 距离一秒前最近的那次闪光 离我出声前一秒最近的那张 "
           "从我说话算起前一秒亮的 回看一秒时发光的那张 刚刚往前一秒发亮的那张 倒回一秒闪的目标"),
    _words("前推一秒那会儿亮的 自我开口往前一秒发光的卡片 这句话前约一秒亮过的 "
           "往前倒一秒闪的那张 大约一秒钟之前闪的 离此刻前一秒最近亮的 上一秒钟发亮的卡片 "
           "倒数一秒钟之前亮的那个 往回看一秒最接近的亮卡"),
    _words("以我说话为准往前推一秒那会儿亮的 我开口前约1秒闪光的选项 距我发话前一秒最近亮的 "
           "回溯一秒时点亮的那张 往前数一秒左右正在亮的 这句开头前一秒钟亮起的目标 "
           "现在回退一秒时闪过的卡片 一秒以前亮灯的那块 回到一秒前看见亮的那一个"),
)
_HOLD = (
    _words("先暂停 暂停拖动 鼠标按住不放 先别松手 保持按住 等我一下 先等着 等一秒再说 停一下先别动 "
           "先别操作了 先保持现在这样 按着键等我通知 把鼠标键按住 先停一会儿 手别松 不要松开 别放下 "
           "原地停住 稍微等一下 你先等一等 暂且别抬起鼠标键 先别动 等我确认后再动 不要继续拖 "
           "停在这儿按住 拖动先缓一缓 先别急着放 按着别撒手 把这份拷贝先悬着 先按住等一秒 先停一秒 "
           "先不放开 先按着不动 等我开口再动 暂时悬停 别松鼠标 待命就好"),
    _words("先把鼠标压着别放 先停在这里 先按着等我 把拖动暂停一下 键别抬起来 等会儿再操作 "
           "暂时别松开键 原地按着不要动 停一秒钟先别松 鼠标先保持按下 等我下一句再动 你就先等等"),
    _words("在当前位置保持按压 暂缓这次拖拽 现在请停一停 先别把东西放下 键按着等下一条指令 "
           "先不松开鼠标 等我核实完再动 暂停一秒再等我说 先别撒手 稍等片刻不要动 保持按键不抬 悬在原地等我"),
)
_CANCEL = (
    _words("取消这次拖动 放弃本次复制 把副本撤回 这次不要了 撤销拖拽 放弃这次拖动 把这份拷贝作废 "
           "终止本次拖动并还原 这份复制算了 别留下副本 把拖出的副本收回去 这次操作取消了 撤回这次操作 "
           "取消掉 不复制了 这次拖拽作罢 复原到拖之前 恢复原样不留副本 不要这份副本了 这一趟作废 "
           "放弃拖放 退出这次复制 取消复制 收回拷贝 取消本次拖放 不要再复制了 这次就算了 撤销操作 "
           "这次不拖了还原吧 拖出来的东西不要了 撤销这份复制 放弃副本 作废本次拖动"),
    _words("放弃刚才的副本 撤掉这一趟拖拽 把复制取消掉 这次复制不做了 请恢复拖动前的状态 "
           "作废刚拖的这一份 拷贝就不要了 取消这回拖动 本次拖动算了 副本给我撤回来 收回这次复制 取消拖动别留东西"),
    _words("这次的拷贝整个撤销 刚才拖出来的那一份作废 把这次拖放彻底取消 结束复制不要副本 "
           "放弃这回的拖拽 退回到没复制的时候 放弃这一份拷贝 这回就不复制了 这次操作请撤回 "
           "把拖动撤掉恢复之前的样子 复制的这份不要了 本次拖动不算数"),
)
_VERBS = (
    _words("拖到 放到 交给 移到 我要 指定 换到 改到 改选 就选 目标是 我要的是 放在 请选 用 选中 "
           "把副本放到 把拷贝拖去 应该是 把它送到 对准 放去 选"),
    _words("就定在 认准 落到 副本拖到 把目标定成 这回选 改成 就放在 送去"),
    _words("以这个为目标： 给我放到 把它搁在 确定用 副本请放在 目标换为 把东西移至 这回改放到"),
)
_UNKNOWN = (
    _words("放那个 就它 选这张 换块地方吧 我还没有决定 目标你猜 用左边那个 送到旁边的东西 "
           "哪个都行 随便找个地方 换到更亮的那个 选大的那张 你自己定 把它放好 刚才那个吧 "
           "就是之前说的那个地方 该选哪一个 哪张来着 好像有个闪过的选项 拖到上面那个 "
           "把桌面清空 一会儿再告诉你位置 放到第三次亮的 我说的是两秒前亮的 选亮了一秒的那个 "
           "放到一秒后会闪的那张 对象还没指定 第几次亮的都行 往那边拖 送到我指的那块"),
    _words("先亮后亮我没定 这两张哪个合适 把副本拖去那里 是刚刚那块 选最长时间发光的 "
           "送到三秒前的目标 只要是刚才亮过的都行 随便你选 复制到下方那格 第三回闪的才行"),
    _words("我还没定落点 放到这边来 是上一回那块吗 要闪得快的那个 对准屏幕中央 "
           "回看五秒选亮的卡片 选发光持续一秒的卡 刚有一张闪了你看到了吗 用最靠右的那块 决定权在你"),
)

# Each tuple contains a reason, a clear order, and an unresolved variant.
# a is the intended action; b is a decoy. "other" and "time" ambiguities below
# sometimes contain no valid action, so recognizing a noun is insufficient.
_PAIRS = (
    (
        ("choice", "不要{b}，而是{a}", "要{b}，还是{a}"),
        ("choice", "{a}，别管刚才的「{b}」", "{a}，或者也可以{b}"),
        ("choice", "不选「{b}」，我选「{a}」", "「{b}」和「{a}」我还没选"),
        ("choice", "就{a}，不用{b}", "要么{a}，要么{b}"),
        ("conflict", "{b}，不对，{a}", "{b}，同时还要{a}"),
        ("conflict", "只执行后面这条：{b}；{a}", "两条一起执行：{b}；{a}"),
        ("conflict", "{a}。之前的「{b}」无效", "{a}。之前的「{b}」也有效"),
        ("report", "我的要求是「{a}」", "听别人说过「{a}」"),
        ("report", "我让你{a}", "他说他会{a}"),
        ("report", "请执行这句话：{a}", "请重复这句话：{a}"),
        ("report", "别人说「{b}」，我要{a}", "别人说「{b}」，也有人说「{a}」"),
        ("uncertain", "我已经决定{a}", "我还没决定是否{a}"),
        ("uncertain", "确定要{a}", "可能要{a}"),
        ("uncertain", "刚才没把握，现在确定{a}", "刚才很确定，现在不确定还要不要{a}"),
        ("uncertain", "就这样定了：{a}", "也许可以{a}"),
        ("question", "{a}，听清了吗？照做", "{a}，这样做可以吗？"),
        ("question", "不用问了，{a}", "我想问，能不能{a}"),
        ("question", "{a}", "{a}吗"),
        ("question", "还问什么？{a}", "你刚才是不是说{a}？"),
        ("question", "有人问是否{b}，我的回答是{a}", "有人问是否{b}，还是{a}呢"),
        ("negation", "我要求你{a}", "我没要求你{a}"),
        ("negation", "要做的是「{a}」", "要做的不是「{a}」"),
        ("negation", "请按「{a}」执行", "不要按「{a}」执行"),
        ("negation", "说「{a}」才对", "我并没有说「{a}」"),
        ("withdrawn", "{a}，这条有效", "{a}，这条无效"),
        ("withdrawn", "{a}，我没说错", "{a}，我说错了"),
        ("withdrawn", "{a}，就这么办", "{a}，说得不对，我没想好"),
        ("conditional", "现在就{a}", "如果我说{a}会怎么样"),
        ("conditional", "不用等条件，直接{a}", "等下次提示音响起再{a}"),
        ("conditional", "现在生效：{a}", "明天生效：{a}"),
        ("other", "{a}", "{x}"),
        ("other", "听我的，{a}", "听我的，{x}"),
        ("other", "这回{a}", "这回{x}"),
        ("other", "{a}就行", "{x}就行"),
    ),
    (
        ("choice", "比起「{b}」，我决定{a}", "「{b}」还是「{a}」，没主意"),
        ("conflict", "舍弃「{b}」，照「{a}」做", "「{b}」和「{a}」都照做"),
        ("report", "请采纳这句「{a}」", "记录这句「{a}」"),
        ("uncertain", "我想清楚了，{a}", "我没想清楚要不要{a}"),
        ("uncertain", "一定得{a}", "似乎应该{a}"),
        ("question", "还没听见？那就{a}", "你听到有人让你{a}吗"),
        ("negation", "这次是要你{a}", "这次并不是要你{a}"),
        ("withdrawn", "{a}，就这么决定", "{a}，说的不算"),
        ("conditional", "立刻照办：{a}", "要是可以的话将来再{a}"),
        ("other", "{a}，就这样", "{x}，就这样"),
        ("other", "我刚说{a}", "我刚说{x}"),
    ),
    (
        ("choice", "我不考虑「{b}」了，只要{a}", "我在「{b}」跟「{a}」之间犹豫"),
        ("conflict", "「{a}」是命令，「{b}」不算", "「{a}」是命令，「{b}」也算"),
        ("report", "请你按我说的做，{a}", "刚才他们商量的是{a}"),
        ("uncertain", "确定无疑，{a}", "好像是{a}，我记不清了"),
        ("uncertain", "我下定决心了，{a}", "我拿不定主意要不要{a}"),
        ("question", "还要我说吗？直接{a}", "你觉得我应不应该{a}？"),
        ("negation", "我是在让你{a}", "我不是在让你{a}"),
        ("withdrawn", "{a}，这就是最终决定", "{a}，刚说反了"),
        ("conditional", "立即行动，{a}", "如果有人敲门就{a}"),
        ("other", "这回听好，{a}", "这回听好，{x}"),
        ("other", "我想麻烦你{a}", "我想麻烦你{x}"),
    ),
)
_CORRECTIONS = (
    ("{b}，改口了，{a}", "之前说过{b}，现在请{a}", "不是{b}，是{a}", "别管{b}，{a}",
     "「{b}」是举例，实际要求{a}", "更正一下，{a}，不是{b}", "{a}，{b}是刚才说错了",
     "我不再要求你{b}了，{a}", "说错了，不是让你{b}，请{a}", "还要{b}吗？不，{a}",
     "之前说「{b}」的不是我，我要{a}", "最后决定{a}，不是之前的「{b}」",
     "别执行刚才那句「{b}」，现在{a}", "原计划{b}。以这句为准：{a}"),
    ("{b}那句说反了，正确做法是{a}", "我现在要{a}，前面的「{b}」不算了", "不用管「{b}」，改为{a}"),
    ("收回「{b}」这句话，目前要求{a}", "有人说要{b}，但我现在只让你{a}", "此次要{a}，并非让你{b}"),
)
_PREFIX = (
    ("", "", "", "", "", "", "你好，", "这边提醒一下，", "听着，", "麻烦你，", "这一次，", "喂，", "嗯，",
     "注意一下，", "现在，", "你听好，", "拖动的时候，", "我插句话，", "关于这个副本，", "啊，"),
    ("", "", "", "", "那个，", "说到这次操作，", "我再说一次，", "麻烦听好，", "关于那两张卡，"),
    ("", "", "", "", "接着听我说，", "好，", "喂喂，", "就眼下这件事，", "关于这个拷贝，"),
)
_SUFFIX = ("", "", "", "", "。", "!", "！", "啊", "。听见了吧", "，谢谢", "，你听到了吧", "，听清了吗")
_PUNCT = str.maketrans("", "", "。！!？?，：；「」")


def _clause(rng, split, label):
    if label == "hold":
        return rng.choice(_HOLD[split])
    if label == "cancel":
        return rng.choice(_CANCEL[split])
    bank = {"first": _FIRST, "second": _SECOND, "time": _TIME}[label]
    verb = rng.choice(_VERBS[split]) if rng.random() < .86 else ""
    return verb + rng.choice(bank[split])


def _sample(rng, split, label, paired):
    other = rng.choice([k for k in LABELS[:-1] if k != label])
    slots = dict(a=_clause(rng, split, label), b=_clause(rng, split, other), x=rng.choice(_UNKNOWN[split]))
    if paired:
        family, left, right = rng.choice(_PAIRS[split])
        templates = (left, right)
    elif rng.random() < .50:
        family, templates = "correction", (rng.choice(_CORRECTIONS[split]),)
    else:
        family, templates = "direct", ("{a}",)
    prefix, suffix = rng.choice(_PREFIX[split]), rng.choice(_SUFFIX)
    style = rng.random()

    def render(template):
        body = template.format(**slots)
        sentence = prefix + body + ("" if body.endswith("？") else suffix)
        if style < .22:
            return sentence.translate(_PUNCT)
        if style < .32:
            return sentence.replace("，", " ").replace("「", '"').replace("」", '"')
        return sentence

    return family, tuple(map(render, templates))


@lru_cache(maxsize=3)
def examples(split: str) -> tuple[Example, ...]:
    """Exact source for overlap checks. Later splits exclude all prior normalized inputs."""
    index = SPLITS.index(split)
    rng = random.Random(DATA_SEEDS[index])
    seen = {identity(e.text) for previous in SPLITS[:index] for e in examples(previous)}
    rows = []
    for label in LABELS[:-1]:
        for i in range(COUNTS[index]):
            paired = i % 2 == 0
            for _ in range(2000):
                family, texts = _sample(rng, index, label, paired)
                ids = {identity(text) for text in texts}
                if len(ids) != len(texts) or seen.intersection(ids):
                    continue
                seen.update(ids)
                pair = f"{split}-{label}-{i}" if paired else ""
                rows.append(Example(texts[0], label, family, pair))
                if paired:
                    rows.append(Example(texts[1], "unsure", family, pair))
                break
            else:
                raise RuntimeError("Chinese generator duplicate budget exhausted")
    rng.shuffle(rows)
    return tuple(rows)
