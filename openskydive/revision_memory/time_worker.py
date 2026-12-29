"""T1 closed-set, text-only intent service. No timestamps, frames, answer keys or IDs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import multiprocessing as mp
from time import perf_counter_ns, sleep

from .language_worker import (FrozenQwen, SemanticProcess, LETTERS, PROMPT_FORMAT, _read, _gpu_ok)


LABELS=("first","second","hold","cancel","time","unsure")
SYSTEM="""你是拖放操作的中文意图分类器。根据当前情况和刚送达的完整句子，判断用户此刻最后生效的要求。只输出一个大写字母。
A 用户明确指定第一次、最早或先亮起的卡片，按顺序选。
B 用户明确指定第二次、较晚或后亮起的卡片，按顺序选。
C 暂停，仍按住鼠标，等待，不要松手。
D 撤销或放弃本次拖动，不要留下副本。
E 以用户说出这句话的时刻为起点往前约一秒，在两次亮起中选择与那个时刻最接近的一次。只需识别这个按相对时间选卡的意图，无需猜是哪次，也无需看到画面。
F 指代不清、信息不足、要求互相冲突或不在以上范围，需要澄清。
区分“第一次亮”和“一秒前亮”，区分按过去时间选择目标和要求等待。注意否定、纠正和转述，提到一个动作不等于要求执行。"""
PROMPT_SHA=hashlib.sha256((SYSTEM+"\n"+PROMPT_FORMAT+"\n"+LETTERS).encode()).hexdigest()


class TemporalQwen(FrozenQwen):
    """Reuses offline loading and memory limits. The prompt and six output meanings are T1 only."""
    def stats(self):
        return dict(super().stats(),prompt_sha256=PROMPT_SHA)

    def __call__(self,context,text):
        torch=self.torch
        with torch.inference_mode():
            prompt=self.proc.apply_chat_template(
                [{"role":"system","content":SYSTEM},
                 {"role":"user","content":PROMPT_FORMAT.format(context=context,text=text)}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=self.proc.tokenizer(prompt,return_tensors="pt",add_special_tokens=False).input_ids
            if ids.shape[1]>1024:
                raise ValueError("Unexpectedly long input")
            tokens=ids.to("cuda:0")
            self.model.model.rope_deltas=None
            out=self.model(input_ids=tokens,attention_mask=torch.ones_like(tokens),return_dict=True,
                           use_cache=False,logits_to_keep=1)
            logits=out.logits[0,-1]
            selected=logits.index_select(0,self.letters)
            raw,choice=torch.stack([logits.argmax(),selected.argmax()]).tolist()
            values=selected.float().tolist()
            decoded=self.proc.tokenizer.decode([raw],skip_special_tokens=False)
            torch.cuda.synchronize()
            return dict(prediction=LABELS[choice],raw_token_id=raw,raw_token=decoded,logits=values,
                        input_tokens=int(ids.shape[1]))


def serve(channel,model_path,mock_ms):
    try:
        net=None if mock_ms is not None else TemporalQwen(model_path)
        info=dict(backend="mock",prompt_sha256=PROMPT_SHA) if net is None else net.stats()
        channel.send(("ready",info))
        while True:
            msg=channel.recv()
            if msg is None:
                channel.send(("closed",info if net is None else net.stats()))
                return
            if msg=="guard":
                if net is not None:
                    _gpu_ok()
                channel.send(("ok",None))
                continue
            serial,context,text=msg
            start=perf_counter_ns()
            if net is None:
                sleep(mock_ms/1000)
                answer=dict(prediction="time",raw_token_id=-1,raw_token="E",logits=[0,0,0,0,1,0],input_tokens=-1)
            else:
                answer=net(context,text)
            answer.update(worker_start_ns=start,worker_done_ns=perf_counter_ns(),serial=serial)
            channel.send(("result",answer))
    except (EOFError,BrokenPipeError):
        return
    except BaseException as exc:
        channel.send(("error",type(exc).__name__))
    finally:
        channel.close()


class TemporalProcess(SemanticProcess):
    def __init__(self,model_path=None,*,mock_ms=None):
        if (model_path is None)==(mock_ms is None):
            raise ValueError("Choose one offline checkpoint or CPU mock")
        ctx=mp.get_context("spawn")
        self.pipe,child=ctx.Pipe()
        self.proc=ctx.Process(target=serve,args=(child,str(model_path),mock_ms),daemon=True)
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.serial=0
        self.waiting=None
        self.proc.start()
        child.close()
        try:
            self.info=_read(self.pipe,"ready",180)
        except BaseException:
            self.close(force=True)
            raise
