"""Train the new heads on frozen Qwen features. Evaluate on disjoint layouts."""
import json
import argparse
import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from .encode import SPEC, CACHE, OUT
from .policy import DualPolicy, POINT, WAIT, CANCEL
from .scene import TRAIN_LAYOUTS, TEST_LAYOUTS, LAYOUTS, COMMANDS, NO_POINTER


def features(device):
    with safe_open(CACHE, framework='pt', device='cpu') as f:
        assert f.metadata()['revision'] == SPEC['revision']
        assert json.loads(f.metadata()['commands']) == list(COMMANDS)
        frames = f.get_tensor('frames').to(device)
        words = f.get_tensor('commands').to(device)
    return frames, words


def rollout(model, data, layouts, n, rng, mode="online"):
    frames, commands = data
    dev = frames.device
    def draw(k, *shape):
        return torch.randint(k, shape, generator=rng, device=dev)
    # Two distinct targets per sequence. A wait event and a terminal cancel.
    first = draw(4, n)
    second = (first + 1 + draw(3, n)) % 4
    switch = 2 + draw(3, n)
    timeline = torch.arange(9, device=dev)[:, None]
    event = (timeline == 0) | (timeline == switch) | (timeline == 6) | (timeline == 8)
    target = torch.where(timeline < switch, first, second)
    target = torch.where(timeline >= 6, 4, target)
    target = torch.where(timeline == 8, 5, target)
    op = torch.where(target < 4, POINT, target - 3)
    utterances = target + 6 * draw(len(commands) // 6, 9, n)
    ids = torch.tensor(layouts, device=dev)[draw(len(layouts), 9, n)]
    positions = torch.tensor(LAYOUTS, device=dev).argsort(dim=-1)
    expected = positions[ids, target.clamp_max(3)]
    pointer = torch.full_like(first, NO_POINTER)
    state = model.initial(n)
    loss = 0.
    passed = []
    for t in range(9):
        text = commands[utterances[t]].masked_fill(~event[t, :, None], 0)
        # Previous predicted pointer is actually rendered in the next screen.
        image = frames[ids[t], pointer]
        action, slot, updated, intent = model(image, text, event[t], state, pointer)
        if mode == "online":
            state = updated
        elif mode == "last_command":
            state = torch.where(event[t, :, None], model.language(text), state)
        elif mode != "no_memory":
            raise ValueError(mode)
        point = op[t] == POINT
        location_loss = F.cross_entropy(slot, expected[t], reduction='none')
        loss = loss + F.cross_entropy(action, op[t]) + (location_loss * point).mean()
        loss = loss + 0.5 * F.cross_entropy(intent, target[t])
        pred = action.argmax(-1)
        pointer = torch.where(pred == POINT, slot.argmax(-1), pointer)
        passed.append((pred == op[t]) & (~point | (pointer == expected[t])))
    passed = torch.stack(passed)
    return loss / 9, dict(all_steps=passed, complete=passed.all(0),
                          correction=passed[timeline == switch],
                          after_correction=passed[timeline == switch + 1],
                          wait=passed[6:8], cancel=passed[8])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision('high')
    device = args.device
    data = features(device)
    model = DualPolicy(SPEC['vision_output_dim'], SPEC['text_hidden_dim'],
                       SPEC['prototype']['state_dim']).to(device)
    rng = torch.Generator(device=device).manual_seed(1234)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        loss, scores = rollout(model, data, TRAIN_LAYOUTS, 48, rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 30 == 0 or step == args.steps - 1:
            print(step, loss.item(), scores['all_steps'].float().mean().item(), flush=True)
    model.eval()
    stats = dict(train_steps=args.steps, episodes=512, test_layouts=TEST_LAYOUTS,
                 trainable_parameters=sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        for mode in ("online", "no_memory", "last_command"):
            rng = torch.Generator(device=device).manual_seed(6789)
            _, scores = rollout(model, data, TEST_LAYOUTS, stats['episodes'], rng, mode)
            stats[mode] = {
                k: float(v.float().mean()) for k, v in scores.items()}
    save_file(model.state_dict(), OUT/'policy.safetensors',
              metadata={'revision': SPEC['revision']})
    report = json.dumps(stats, indent=2)
    print(report)
    (OUT/'metrics.json').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
