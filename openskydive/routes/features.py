"""Freeze Qwen, reuse the stage-one visual policy for all finite button states."""
import json
import torch
from safetensors.torch import load_file, save_file

from ..encode import OUT, Encoder, SPEC
from ..policy import DualPolicy, POINT
from ..train import features

DIR = OUT / "routes"
PREFIX = ("判断导航指令的功能。只答以下一项：记录主站、记录备用站、记录归还点、"
          "前往主站、前往备用站。用户指令：")
# First six rows train the input adapter. The last two rows are held out.
PHRASES = [
    ("这里是主站", "这里是备用站", "这里是归还点", "去主站", "改去备用站"),
    ("把这个位置设成主站", "把这个位置设成备用站", "把这个位置设成归还点", "走主站路线", "走备用站路线"),
    ("记录主站位置", "记录备用站位置", "记录归还点位置", "目标切换为主站", "目标切换为备用站"),
    ("主站选这里", "备用站选这里", "归还点选这里", "出发去主站", "出发去备用站"),
    ("保存为主站", "保存为备用站", "保存为归还点", "前往主站取件", "前往备用站取件"),
    ("记下这个主站", "记下这个备用站", "记下这个归还点", "改去主站", "去备用站"),
    ("主站就定在这儿", "备用站就定在这儿", "归还点就定在这儿", "还是去主站吧", "还是去备用站吧"),
    ("标记成主站", "标记成备用站", "标记成归还点", "换到主站领取", "换到备用站领取"),
]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    DIR.mkdir(exist_ok=True)
    encoder = Encoder()
    words = torch.stack([encoder.text(row, prefix=PREFIX).cpu() for row in PHRASES])
    # Precompute all slot choices with the actual trained visual head. No lookup
    # of ground truth color positions is used for the agent's predictions.
    screens, colors = features("cuda")
    policy = DualPolicy(width=SPEC["prototype"]["state_dim"]).cuda().eval()
    policy.load_state_dict(load_file(OUT / "policy.safetensors"))
    table = torch.empty(24, 5, 4, dtype=torch.long)
    for layout in range(24):
        ptr = torch.arange(5, device="cuda").repeat_interleave(4)
        obs = policy.observe(screens[layout, ptr], colors[:4].repeat(5, 1),
                             torch.ones(20, dtype=torch.bool, device="cuda"), policy.initial(20), ptr)
        op, slot = policy.fast(obs)
        table[layout] = torch.where(op.argmax(1) == POINT, slot.argmax(1), -1).view(5, 4).cpu()
    save_file({"text": words, "slots": table}, DIR / "inputs.safetensors",
              metadata={"revision": SPEC["revision"], "phrases": json.dumps(PHRASES)})
    print(words.shape, table.shape, 'abstentions', int((table < 0).sum()))


if __name__ == "__main__":
    main()
