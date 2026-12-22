"""A closed-loop pointing task. No real keyboard, mouse, or screen access."""
from itertools import permutations
from PIL import Image, ImageDraw

COLORS = ("#cf3245", "#166ed8", "#169463", "#f7b70a")
# The command is only supplied on its arrival tick. Indices are labels, not model inputs.
COMMANDS = tuple(
    phrase
    for template, wait, cancel in (
        ("指向{}", "等一下", "取消任务"),
        ("改到{}", "暂停", "停止"),
        ("请标记{}按钮", "稍等", "结束任务"),
        ("指针移到{}区域", "先等一下", "取消这次操作"),
        ("我要{}的", "别动", "终止任务"),
        ("选中{}控件", "请暂停一会", "全部取消"),
        ("现在改成{}", "保持现在的位置", "停止操作"),
        ("显示{}的位置", "请等我一下", "退出任务"),
        ("帮我指一下{}按钮", "暂时不动", "现在停止"),
        ("请把指针放到{}上", "停一下再说", "取消"),
    )
    for phrase in (*[template.format(c) for c in ("红色", "蓝色", "绿色", "黄色")],
                   wait, cancel)
)
LAYOUTS = list(permutations(range(4)))
# An entire cyclic orbit is held out, so each target occupies every position.
TEST_LAYOUTS = [LAYOUTS.index(tuple((i + k) % 4 for i in range(4))) for k in range(4)]
TRAIN_LAYOUTS = [i for i in range(24) if i not in TEST_LAYOUTS]
SIZE = (384, 256)
CENTERS = [(96, 64), (288, 64), (96, 192), (288, 192)]
NO_POINTER = 4


def render(layout, pointer=NO_POINTER):
    image = Image.new("RGB", SIZE, "#f5f7fc")
    draw = ImageDraw.Draw(image)
    for slot, (x, y) in enumerate(CENTERS):
        color = COLORS[LAYOUTS[layout][slot]]
        draw.rounded_rectangle((x-71, y-42, x+71, y+42), 12, fill=color)
        if slot == pointer:
            draw.ellipse((x-9, y-9, x+9, y+9), fill="white", outline="black", width=3)
    return image
