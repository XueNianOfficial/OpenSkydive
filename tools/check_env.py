"""Offline CPU check of Qwen processor, model config and both safetensors headers."""
import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"

import torch
import torchvision
import transformers
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Run a CPU-only VLM smoke test")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "research/backbone.json").read_text(encoding="utf-8"))
    folder = root / "models" / spec["model_id"].split("/")[-1]
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    assert cfg.architectures == [spec["architecture"]]
    assert cfg.vision_config.out_hidden_size == spec["vision_output_dim"]
    assert cfg.text_config.hidden_size == spec["text_hidden_dim"]
    index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == spec["weight_bytes"]
    files = index["weight_map"]
    for name in sorted(set(files.values())):
        with safe_open(folder / name, framework="pt", device="cpu") as f:
            assert set(f.keys()) == {k for k, v in files.items() if v == name}
    proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
    batch = proc.apply_chat_template(
        [{"role": "user", "content": [
            {"type": "image", "image": Image.new("RGB", (256, 192), "red")},
            {"type": "text", "text": "图片是什么颜色？只输出颜色。"}]}],
        tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
        enable_thinking=False,
    )
    assert "pixel_values" in batch and (batch.input_ids == cfg.image_token_id).any()
    assert Qwen3_5ForConditionalGeneration.__name__ == spec["architecture"]
    print("OK", torch.__version__, torchvision.__version__, transformers.__version__,
          len(files), "tensors, image grid", batch.image_grid_thw.tolist())
    if args.generate:
        torch.set_num_threads(2)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            folder, local_files_only=True, dtype=torch.bfloat16, device_map="cpu",
            attn_implementation="sdpa",
        ).eval()
        with torch.inference_mode():
            ids = model.generate(**batch, max_new_tokens=6, do_sample=False)
        reply = proc.decode(ids[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
        print("CPU response", ascii(reply))
        assert "红" in reply


if __name__ == "__main__":
    main()
