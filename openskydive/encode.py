"""Extract frozen Qwen representations locally. Never uploads images or text."""
import json
import os
from pathlib import Path
from time import perf_counter
import torch
from safetensors.torch import save_file
from .scene import COMMANDS, LAYOUTS, NO_POINTER, render

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / 'research/backbone.json').read_text(encoding='utf-8'))
OUT = ROOT / 'artifacts'
CACHE = OUT / 'features.safetensors'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['USE_HUB_KERNELS'] = '0'


class Encoder:
    def __init__(self, device='cuda'):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        path = ROOT / 'models' / SPEC['model_id'].split('/')[-1]
        self.device = device
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
            attn_implementation='sdpa', use_kernels=False).model.eval().requires_grad_(False)

    @torch.no_grad()
    def text(self, strings, prefix="根据用户指令，判断当前目标。只回答红、蓝、绿、黄、等待或取消。指令："):
        # The last non-padding token has access to the full utterance.
        # Fixed task prefix, no label or template index is passed to the model.
        prompts = [self.proc.tokenizer.apply_chat_template(
            [{"role": "user", "content": prefix + s}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for s in strings]
        b = self.proc.tokenizer(prompts, padding=True, return_tensors='pt').to(self.device)
        h = self.model.language_model(input_ids=b.input_ids, attention_mask=b.attention_mask,
                                      use_cache=False).last_hidden_state
        idx = (b.attention_mask * torch.arange(h.size(1), device=self.device)).amax(1)
        return h[torch.arange(h.size(0), device=self.device), idx].float()

    @torch.no_grad()
    def images(self, images):
        b = self.proc.image_processor(images=images, return_tensors='pt').to(self.device)
        grid = b.image_grid_thw
        if not torch.all(grid == grid[0]):
            raise ValueError('Batch images must have identical grid sizes')
        features = self.model.get_image_features(b.pixel_values, grid).pooler_output
        _, h, w = grid[0].tolist()
        merge = self.model.visual.spatial_merge_size
        return torch.stack(features).view(len(images), h//merge, w//merge, -1)


def main():
    torch.set_num_threads(2)
    print('CUDA', torch.cuda.get_device_name(), flush=True)
    encoder = Encoder()
    words = torch.cat([encoder.text(list(COMMANDS[i:i+12])).cpu()
                       for i in range(0, len(COMMANDS), 12)])
    screens = [render(layout, p) for layout in range(len(LAYOUTS))
               for p in range(NO_POINTER + 1)]
    encoder.images(screens[:1])
    times = []
    for _ in range(24):
        torch.cuda.synchronize()
        start = perf_counter()
        encoder.images(screens[:1])
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    frames = torch.cat([encoder.images(screens[i:i+4]).cpu()
                        for i in range(0, len(screens), 4)])
    frames = frames.unflatten(0, (len(LAYOUTS), NO_POINTER + 1))
    assert frames.size(-1) == SPEC['vision_output_dim'] and torch.isfinite(frames).all()
    assert words.size(-1) == SPEC['text_hidden_dim'] and torch.isfinite(words).all()
    OUT.mkdir(exist_ok=True)
    save_file({'frames': frames.contiguous(), 'commands': words.contiguous()}, CACHE,
              metadata={'revision': SPEC['revision'], 'commands': json.dumps(COMMANDS)})
    report = dict(revision=SPEC['revision'], device=torch.cuda.get_device_name(),
                  grid=list(frames.shape), commands=list(words.shape),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  image_ms_p50=sorted(times)[11], image_ms_p95=sorted(times)[22],
                  image_samples_ms=times)
    print(report)
    (OUT/'encoder.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
