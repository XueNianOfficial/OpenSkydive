"""Independent wording splits for a three-way courier intent experiment."""

import random
from pathlib import Path

from ..routes.features import PREFIX

OUT = Path(__file__).resolve().parents[2] / "artifacts" / "streaming"
MAIN, BACKUP, HOLD = range(3)
# Same chat framing as stage four. Classification is learned, not generated.
STATIONS = ("主站", "备用站")
TRAIN = [
    "去{}",
    "改去{}",
    "前往{}取件",
    "还是去{}吧",
    "走{}路线",
    "请到{}领取",
    "目标改成{}",
    "最后决定去{}",
    "现在出发去{}",
    "这次请去{}办理",
    "我选{}",
    "直接去{}取货",
    "放弃{1}，改去{0}",
    "先别去{1}，请去{0}",
    "原定{1}，现在切换到{0}",
    "先去{1}？不，去{0}。",
    "{1}那边先取消，目标换成{0}",
    "不要选{1}，只去{0}",
    "去{0}，别去{1}",
    "去{0}而不是{1}",
    "只从{0}取件，不用去{1}",
    "之前说过{1}。最后决定还是去{0}取件。",
    "以{0}为准，忽略之前说的{1}",
    "不要再等了，去{}",
    "继续去{}取件",
    "送货任务请选{}。",
    "我改变主意了，请去{}。",
]
TRAIN_HOLD = [
    "暂停",
    "停止操作",
    "取消",
    "先等一下",
    "别动",
    "停下来",
    "别点击",
    "现在不要领取",
    "等我确认",
    "暂时不去",
    "不要去{}",
    "别去{}了",
    "暂停前往{}的任务",
    "去{}？先等等",
    "去{}的计划取消了",
    "刚才说去{}，现在停下",
    "{}先不去了，等一下",
    "不要动，先别去{}",
    "先暂停，别再点击{}",
    "别去主站，也别去备用站",
    "主站和备用站都不要去",
    "去主站还是去备用站？先别动",
    "暂时取消原来的取件任务",
]
VALID = [
    "出发前往{}吧",
    "麻烦改到{}取件",
    "从{1}切换为{0}",
    "这次是{0}，不用管{1}",
    "取消{1}的安排，换成{0}",
]
VALID_HOLD = [
    "先停住",
    "暂停当前动作",
    "{}那边暂缓，等我通知",
    "去{}的行程取消",
    "不去{}，先等着",
]
TEST = [
    "换到{}领取",
    "这次就选{}吧",
    "请把取件地点换到{}",
    "向{}出发",
    "这单我想在{}取货",
    "更正一下，目的地是{}",
    "刚说的{1}作废，改为{0}",
    "别往{1}走了，去{0}",
    "原计划到{1}领取，现改到{0}领取",
    "请去{0}，不是{1}",
    "要选的是{0}，不要选{1}",
    "我刚才说去{1}，说错了，应该去{0}。",
]
TEST_HOLD = [
    "停一下",
    "先不要操作",
    "等一下再说",
    "当前任务先中止",
    "取消本次领取",
    "先别出发",
    "刚才说去{}，先不去了",
    "去{}这事先停一停",
    "原定{}，现在取消取件",
    "暂停去{}的操作",
    "两边都先不去，等通知",
    "先别去{}，等我消息",
]
CONTEXT = [
    [
        "屏幕上还有不少未探索的路口。",
        "请留意行程变化并在道路关闭时重新规划。",
        "到达之前不要提前领取。",
        "本轮只能领取一次，取完需要返回。",
        "请检查当前界面和通行状态。",
        "可能有一次点击没有生效。",
        "刚刚的目标是{}，现在有新要求。",
        "之前考虑过{}。",
        "请仔细听我后面的安排。",
        "无论之前如何，按最后的指令执行。",
    ],
    [
        "路口的通行情况可能变化。",
        "执行前请核对任务。",
        "我前面提到了{}。",
        "请以接下来的安排为准。",
    ],
    [
        "地图上有些区域还没去过。",
        "途中如果出现封路请自己绕行。",
        "到站后需要核对物品。",
        "这趟任务只允许取一次件。",
        "刚开始提过{}，那是之前的计划。",
        "请优先考虑我最后给出的指令。",
    ],
]


def samples(split):
    choices, stops = [(TRAIN, TRAIN_HOLD), (VALID, VALID_HOLD), (TEST, TEST_HOLD)][
        split
    ]
    rng = random.Random(551 + split)
    rows = []
    for band in range(3):
        for i in range([80, 10, 12][split]):
            for label in range(3):
                fmt = stops if label == HOLD else choices
                template = fmt[i % len(fmt)]
                a = label if label != HOLD else i % 2
                s = template.format(STATIONS[a], STATIONS[1 - a])
                context = ""
                if band == 0 and split == 0:
                    context = rng.choice(
                        ["", "请注意，", "现在，", "最新要求，", "取件任务，"]
                    )
                if band:
                    count = rng.randint(3, 4) if band == 1 else rng.randint(10, 13)
                    context = "".join(
                        rng.choice(CONTEXT[split]).format(rng.choice(STATIONS))
                        for _ in range(count)
                    )
                rows.append((band, context + s, label))
    return rows


def encode(tok, s):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": PREFIX + s}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok(prompt, add_special_tokens=False).input_ids


def suffix(tok):
    ids = encode(tok, "去主站")
    return list(reversed(ids)).index(tok.convert_tokens_to_ids("<|im_end|>"))
