"""Compare to a last-command register and challenge with unseen paraphrases."""
import json
import torch
from safetensors.torch import load_file
from .encode import SPEC, Encoder, OUT
from .train import features, rollout, TEST_LAYOUTS
from .policy import DualPolicy

UNSEEN = ("帮我找红色的按钮", "帮我找蓝色的按钮", "帮我找绿色的按钮", "帮我找黄色的按钮",
          "请先等等", "结束操作", "换成红色那个", "换成蓝色那个", "换成绿色那个",
          "换成黄色那个", "先别动", "不要继续了")


HOLDOUT = ("红色那一格在哪里", "蓝色那一格在哪里", "绿色那一格在哪里", "黄色那一格在哪里",
           "先缓一缓", "直接终止本轮任务", "不对，我要红的", "不对，我要蓝的",
           "不对，我要绿的", "不对，我要黄的", "等我确认后再继续", "不做了，结束吧")


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    encoder = Encoder()
    novel = encoder.text(list(UNSEEN))
    final = encoder.text(list(HOLDOUT))
    frames, words = features('cuda')
    policy = DualPolicy(width=SPEC['prototype']['state_dim']).cuda().eval()
    policy.load_state_dict(load_file(OUT/'policy.safetensors'))
    report = dict(episodes=512, seed=6789, unseen=UNSEEN, revision=SPEC['revision'])
    report['holdout_phrases'] = HOLDOUT
    for key, commands in [('known_phrases', words[:12]), ('new_phrases', novel),
                          ('holdout', final)]:
        report[key] = {}
        for mode in ('online', 'last_command', 'no_memory'):
            rng = torch.Generator(device='cuda').manual_seed(report['seed'])
            _, scores = rollout(policy, (frames, commands), TEST_LAYOUTS,
                                report['episodes'], rng, mode)
            report[key][mode] = {k: float(v.float().mean()) for k, v in scores.items()}
        print(key, report[key], flush=True)
    (OUT/'challenge.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                      encoding='utf-8')


if __name__ == '__main__':
    main()
