"""Two-frame direct pretrained VLM diagnostic on owned native captures, no actions.

This cannot establish generalization or train a native policy. The goal is to
test image-conditioned language and coordinate output as a distinct modality
path from the existing symbolic visual feedback route.
"""
import json,re
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from PIL import Image
from openskydive.atlas.semantic import Qwen
from openskydive.duplex import ROOT,OUT,TARGET_INDEX

def main():
    torch.set_num_threads(2)
    source=OUT/"native_targeted_incremental_20261225"
    qwen=Qwen()
    results=[]
    for split in ("train","val"):
        data=torch.load(source/(split+".pt"),map_location="cpu",weights_only=True)
        assert data["capture_backend"]=="owned_hwnd_printwindow"
        frame=data["rgb"][0].numpy()
        meta=data["meta"][0]
        query=("This is an isolated synthetic Windows test workbench screenshot, exactly 960x600 pixels. "
               "Identify the foreground workspace application (calc, notes, calendar, mail, settings, files, terminal, none), "
               "and locate the center of the calculator slider knob if visible. "
               "Return only JSON with keys app, knob_x, knob_y. Coordinates in image pixels from top left, "
               "not normalized. If knob invisible, use null for both coordinates.")
        messages=[{"role":"user","content":[{"type":"image"},{"type":"text","text":query}]}]
        prompt=qwen.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=qwen.processor(text=[prompt],images=[Image.fromarray(frame)],return_tensors="pt").to("cuda")
        t=perf_counter()
        with torch.inference_mode():
            output=qwen.net.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True)
        parsed_text=qwen.tok.decode(output[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        elapsed=1000*(perf_counter()-t)
        try:
            result=json.loads(re.search(r"\{.*?\}",parsed_text,re.S).group())
        except (AttributeError,json.JSONDecodeError):
            result={}
        target=data["target_xy"][0,TARGET_INDEX["slider_knob"]].tolist()
        try:
            error=float(np.linalg.norm(np.asarray([float(result["knob_x"]),float(result["knob_y"])])-np.asarray(target)))
        except (KeyError,TypeError,ValueError):
            error=None
        row={"split":split,"seed":meta["seed"],"oracle_app":meta["active_app"],
             "oracle_slider_xy":target,"model_output":parsed_text,"parsed":result,
             "app_match":result.get("app")==meta["active_app"],"coordinate_error_px":error,
             "elapsed_ms":round(elapsed,3)}
        results.append(row);print(row,flush=True)
    result={"scope":"2 actual owned HWND capture images, pretrained Qwen direct multimodal inference; no training, no action, no generalization claim",
            "rows":results}
    (ROOT/"research"/"duplex_native_vlm_probe.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":main()
