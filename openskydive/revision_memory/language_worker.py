"""Text-only background service. One causal first-token read, no generation loop."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns, sleep


LETTERS = "ABCDEF"
LABELS = ("first", "second", "hold", "cancel", "keep", "unsure")
SYSTEM = """你是拖放操作的中文意图分类器。只读当前情况和新到的一句话，判断用户此刻最后生效的要求。只输出一个大写字母。
A 明确选第一次亮过的那张卡片，包括重新明确选择它。
B 明确选第二次亮过的那张卡片。
C 暂停，先按住，等待下一步，不松手。
D 撤销这次拖动，放弃操作，不留下副本。
E 继续执行原先要求，目标没有改变，也没有重新指定哪一次亮的卡片。
F 新要求含糊、信息不足或互相冲突，必须先澄清。
先处理否定、转述和自我纠正。提到某个动作不代表要求执行它。只说按原计划继续选 E。不能确定是等待还是撤销时选 F。"""
PROMPT_FORMAT = "当前情况\n{context}\n新到输入\n{text}"
PROMPT_SHA = hashlib.sha256((SYSTEM + "\n" + PROMPT_FORMAT + "\n" + LETTERS).encode()).hexdigest()
GIB = 1 << 30


def _gpu_ok(start=False):
    def query(name):
        return subprocess.check_output(
            ["nvidia-smi", "--query-" + name, "--format=csv,noheader,nounits"],
            text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ).strip().splitlines()
    free, util = map(int, query("gpu=memory.free,utilization.gpu")[0].split(",")[:2])
    if free < (18 if start else 6)*1024 or (start and util > 60):
        raise RuntimeError("Insufficient free GPU capacity for this run")


class FrozenQwen:
    def __init__(self, path: str):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_HUB_KERNELS="0",
                          HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                          TORCHDYNAMO_DISABLE="1", TOKENIZERS_PARALLELISM="false")
        _gpu_ok(start=True)
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.version = transformers.__version__
        home = Path(path).resolve(strict=True)
        if not home.is_dir() or home.name != "Qwen3.5-4B":
            raise ValueError("Expected the local Qwen3.5-4B model directory")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(12 * GIB / total, 0)
        torch.cuda.reset_peak_memory_stats(0)
        self.proc = AutoProcessor.from_pretrained(str(home), local_files_only=True, trust_remote_code=False)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(home), local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", use_kernels=False, trust_remote_code=False
        ).eval()
        self.model.requires_grad_(False)
        tok = self.proc.tokenizer
        tokens = tok(list(LETTERS), add_special_tokens=False).input_ids
        if len(tokens) != len(LETTERS) or any(len(t)!=1 for t in tokens):
            raise RuntimeError("Alphabet must consist of six single tokens")
        if [tok.decode(t) for t in tokens] != list(LETTERS):
            raise RuntimeError("Unexpected alphabet round trip")
        self.letters = torch.tensor([t[0] for t in tokens], device="cuda:0", dtype=torch.long)
        torch.cuda.synchronize()

    def stats(self):
        torch = self.torch
        return dict(transformers=self.version, torch=str(torch.__version__), backend="qwen3.5-4b-bf16",
                    device=torch.cuda.get_device_name(0), peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(), prompt_sha256=PROMPT_SHA,
                    allocator_limit=12*GIB)

    def __call__(self, context, text):
        torch = self.torch
        with torch.inference_mode():
            prompt = self.proc.apply_chat_template(
                [{"role":"system", "content":SYSTEM},
                 {"role":"user", "content":PROMPT_FORMAT.format(context=context, text=text)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = self.proc.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] > 1024:
                raise ValueError("Unexpectedly long input")
            tokens = ids.to("cuda:0")
            self.model.model.rope_deltas = None
            out = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens), return_dict=True,
                             use_cache=False, logits_to_keep=1)
            scores = out.logits[0, -1]
            restricted = scores.index_select(0, self.letters)
            raw, choice = torch.stack([scores.argmax(), restricted.argmax()]).tolist()
            values = restricted.float().tolist()
            decoded = self.proc.tokenizer.decode([raw], skip_special_tokens=False)
            torch.cuda.synchronize()
            return dict(prediction=LABELS[choice], raw_token_id=raw, raw_token=decoded, logits=values,
                        input_tokens=int(ids.shape[1]))


def _serve(channel, model_path, mock_ms):
    # Only the context and newly admitted text enter the model. No row or scene identifiers.
    try:
        net = None if mock_ms is not None else FrozenQwen(model_path)
        info = dict(backend="mock", prompt_sha256=PROMPT_SHA) if net is None else net.stats()
        channel.send(("ready", info))
        while True:
            msg = channel.recv()
            if msg is None:
                channel.send(("closed", info if net is None else net.stats()))
                return
            if msg == "guard":
                if net is not None:
                    _gpu_ok()
                channel.send(("ok", None))
                continue
            serial, context, text = msg
            start = perf_counter_ns()
            if net is None:
                sleep(mock_ms/1000.0)
                answer = dict(prediction="second", raw_token_id=-1, raw_token="B", logits=[0,1,0,0,0,0],
                              input_tokens=-1)
            else:
                answer = net(context, text)
            answer.update(worker_start_ns=start, worker_done_ns=perf_counter_ns(), serial=serial)
            channel.send(("result", answer))
    except (EOFError, BrokenPipeError):
        return
    except BaseException as exc:
        channel.send(("error", type(exc).__name__))
    finally:
        channel.close()


def _read(channel, expected, timeout):
    if not channel.poll(timeout):
        raise TimeoutError("Semantic worker did not reply")
    kind, data = channel.recv()
    if kind == "error":
        raise RuntimeError(f"Semantic worker failed ({data})")
    if kind != expected:
        raise RuntimeError("Unexpected semantic worker message")
    return data


class SemanticProcess:
    """An isolated GPU process plus a host-side blocking IPC reader, off the motor path."""
    def __init__(self, model_path=None, *, mock_ms=None):
        if (model_path is None) == (mock_ms is None):
            raise ValueError("Choose exactly one of a real checkpoint or a marked CPU mock")
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, str(model_path), mock_ms), daemon=True)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.serial = 0
        self.waiting = None
        self.proc.start()
        child.close()
        try:
            self.info = _read(self.pipe, "ready", 180)
        except BaseException:
            self.close(force=True)
            raise

    def guard(self):
        self.pipe.send("guard")
        _read(self.pipe, "ok", 30)

    def _ask(self, version, context, text):
        self.pipe.send((version, context, text))
        answer = _read(self.pipe, "result", 60)
        answer["host_ready_ns"] = perf_counter_ns()
        if answer["serial"] != version:
            raise RuntimeError("Stale language generation")
        return answer

    def request(self, context, text):
        if self.waiting is not None and not self.waiting.done():
            raise RuntimeError("One in-flight language request per measured trial")
        self.serial += 1
        self.waiting = self.pool.submit(self._ask, self.serial, context, text)
        return self.waiting

    def close(self, force=False):
        try:
            if not force and self.proc.is_alive():
                self.pipe.send(None)
                self.info = _read(self.pipe, "closed", 60)
        finally:
            self.pipe.close()
            self.proc.join(5)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(10)
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        self.close(force=kind is not None)
